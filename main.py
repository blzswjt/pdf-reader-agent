"""
FastAPI 主入口 - PDF读书智能体
上传PDF -> 章节检测 -> 章节总结 -> 全书概览 -> 智能答疑
"""
import os
import json
from pathlib import Path

from fastapi import FastAPI, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from pydantic import BaseModel

from pdf_processor import parse_pdf
from embeddings import VectorIndex
from summarizer import summarize_chapter, summarize_chapter_stream, generate_overview_stream
from qa import answer_stream

app = FastAPI(title="PDF读书智能体", version="1.0.0")

# 静态文件
static_dir = Path(__file__).parent / "static"
static_dir.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

# 文档存储路径
UPLOAD_DIR = Path(__file__).parent / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

# ============================================================
# 全局状态
# ============================================================
_doc_data = {
    "filename": "",
    "total_pages": 0,
    "metadata": {},
    "chapters": [],
    "full_text": "",
}
_vector_index = VectorIndex()
_chapter_summaries = {}  # {chapter_id: summary_dict}
_qa_history = []         # Q&A对话历史


def _get_chapter(chapter_id: int) -> dict:
    """根据ID获取章节"""
    for ch in _doc_data["chapters"]:
        if ch["id"] == chapter_id:
            return ch
    return None


# ============================================================
# 页面路由
# ============================================================
@app.get("/", response_class=HTMLResponse)
async def index():
    html_path = static_dir / "index.html"
    if html_path.exists():
        return HTMLResponse(html_path.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>页面未找到</h1>")


# ============================================================
# 文档上传与解析
# ============================================================
@app.post("/api/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """上传PDF文件，解析章节并构建向量索引"""
    global _doc_data, _chapter_summaries, _qa_history

    if not file.filename.endswith(".pdf"):
        return JSONResponse({"error": "请上传 .pdf 格式文件"}, status_code=400)

    save_path = UPLOAD_DIR / file.filename
    with open(save_path, "wb") as f:
        content = await file.read()
        f.write(content)

    # 解析PDF
    try:
        parsed = parse_pdf(str(save_path))
    except Exception as e:
        return JSONResponse({"error": f"PDF解析失败: {str(e)}"}, status_code=500)

    if not parsed["chapters"]:
        return JSONResponse({"error": "未能从PDF中提取任何内容，请检查文件"}, status_code=400)

    _doc_data = {
        "filename": file.filename,
        "total_pages": parsed["total_pages"],
        "metadata": parsed["metadata"],
        "chapters": parsed["chapters"],
        "full_text": parsed["full_text"],
    }

    # 重置状态
    _chapter_summaries = {}
    _qa_history = []

    # 构建向量索引（同步执行，大文档可能需要一些时间）
    vector_error = None
    chunk_count = 0
    try:
        chunk_count = _vector_index.build(parsed["chapters"])
    except Exception as e:
        vector_error = str(e)

    return {
        "status": "ok",
        "filename": file.filename,
        "total_pages": parsed["total_pages"],
        "chapters": len(parsed["chapters"]),
        "chunks": chunk_count,
        "vector_built": _vector_index.is_built,
        "vector_error": vector_error,
        "metadata": parsed["metadata"],
        "chapter_list": [
            {
                "id": ch["id"],
                "title": ch["title"],
                "start_page": ch["start_page"],
                "end_page": ch["end_page"],
                "char_count": len(ch["content"]),
            }
            for ch in parsed["chapters"]
        ],
    }


# ============================================================
# 状态与章节查询
# ============================================================
@app.get("/api/status")
async def status():
    """获取当前文档状态"""
    return {
        "loaded": bool(_doc_data["chapters"]),
        "filename": _doc_data["filename"],
        "total_pages": _doc_data["total_pages"],
        "chapters": len(_doc_data["chapters"]),
        "metadata": _doc_data["metadata"],
        "vector_built": _vector_index.is_built,
        "chunk_count": _vector_index.chunk_count,
        "summarized": len(_chapter_summaries),
        "chapter_list": [
            {
                "id": ch["id"],
                "title": ch["title"],
                "start_page": ch["start_page"],
                "end_page": ch["end_page"],
                "summarized": ch["id"] in _chapter_summaries,
            }
            for ch in _doc_data["chapters"]
        ],
    }


@app.get("/api/chapters")
async def get_chapters():
    """获取章节列表"""
    if not _doc_data["chapters"]:
        return JSONResponse({"error": "请先上传PDF文档"}, status_code=400)

    return {
        "chapters": [
            {
                "id": ch["id"],
                "title": ch["title"],
                "start_page": ch["start_page"],
                "end_page": ch["end_page"],
                "char_count": len(ch["content"]),
                "summarized": ch["id"] in _chapter_summaries,
            }
            for ch in _doc_data["chapters"]
        ]
    }


@app.get("/api/chapter/{chapter_id}")
async def get_chapter(chapter_id: int):
    """获取指定章节的原文内容"""
    ch = _get_chapter(chapter_id)
    if not ch:
        return JSONResponse({"error": "章节不存在"}, status_code=404)

    return {
        "id": ch["id"],
        "title": ch["title"],
        "start_page": ch["start_page"],
        "end_page": ch["end_page"],
        "content": ch["content"],
        "summary": _chapter_summaries.get(chapter_id),
    }


# ============================================================
# 章节总结
# ============================================================
@app.post("/api/summarize/chapter/{chapter_id}")
async def summarize_chapter_api(chapter_id: int):
    """生成指定章节的总结"""
    ch = _get_chapter(chapter_id)
    if not ch:
        return JSONResponse({"error": "章节不存在"}, status_code=404)

    # 如果已有缓存的总结，直接返回
    if chapter_id in _chapter_summaries:
        return {
            "status": "ok",
            "chapter_id": chapter_id,
            "summary": _chapter_summaries[chapter_id],
            "cached": True,
        }

    try:
        summary = summarize_chapter(ch)
        _chapter_summaries[chapter_id] = summary
        return {
            "status": "ok",
            "chapter_id": chapter_id,
            "summary": summary,
            "cached": False,
        }
    except Exception as e:
        return JSONResponse({"error": f"总结生成失败: {str(e)}"}, status_code=500)


@app.post("/api/summarize/chapter/{chapter_id}/stream")
async def summarize_chapter_stream_api(chapter_id: int):
    """流式生成指定章节的总结"""
    ch = _get_chapter(chapter_id)
    if not ch:
        return JSONResponse({"error": "章节不存在"}, status_code=404)

    def generate():
        for chunk in summarize_chapter_stream(ch):
            yield f"data: {json.dumps({'content': chunk}, ensure_ascii=False)}\n\n"
        yield f"data: {json.dumps({'done': True})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.post("/api/summarize/all")
async def summarize_all():
    """批量生成所有章节总结（SSE流式，逐章返回进度和结果）"""
    if not _doc_data["chapters"]:
        return JSONResponse({"error": "请先上传PDF文档"}, status_code=400)

    chapters = _doc_data["chapters"]

    def generate():
        total = len(chapters)
        for i, ch in enumerate(chapters):
            yield f"data: {json.dumps({'progress': {'current': i, 'total': total, 'title': ch['title']}}, ensure_ascii=False)}\n\n"

            if ch["id"] not in _chapter_summaries:
                try:
                    summary = summarize_chapter(ch)
                    _chapter_summaries[ch["id"]] = summary
                except Exception as e:
                    summary = {
                        "title": ch["title"],
                        "one_line": "",
                        "key_points": [],
                        "summary": f"总结生成失败: {str(e)}",
                        "page_range": f"第{ch['start_page']}-{ch['end_page']}页",
                    }
            else:
                summary = _chapter_summaries[ch["id"]]

            yield f"data: {json.dumps({'summary': summary, 'chapter_id': ch['id']}, ensure_ascii=False)}\n\n"

        yield f"data: {json.dumps({'done': True, 'total': total})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


# ============================================================
# 全书概览
# ============================================================
@app.post("/api/overview/stream")
async def overview_stream():
    """流式生成全书概览"""
    if not _doc_data["chapters"]:
        return JSONResponse({"error": "请先上传PDF文档"}, status_code=400)

    # 检查是否所有章节都已总结
    unsolved = [ch for ch in _doc_data["chapters"] if ch["id"] not in _chapter_summaries]
    if unsolved:
        return JSONResponse({
            "error": f"还有 {len(unsolved)} 个章节未生成总结，请先生成所有章节总结"
        }, status_code=400)

    # 收集所有章节总结
    chapter_summaries = [
        _chapter_summaries[ch["id"]]
        for ch in _doc_data["chapters"]
        if ch["id"] in _chapter_summaries
    ]

    def generate():
        for chunk in generate_overview_stream(chapter_summaries):
            yield f"data: {json.dumps({'content': chunk}, ensure_ascii=False)}\n\n"
        yield f"data: {json.dumps({'done': True})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


# ============================================================
# 智能答疑
# ============================================================
class QARequest(BaseModel):
    question: str


@app.post("/api/qa/stream")
async def qa_stream(req: QARequest):
    """流式Q&A答疑"""
    if not _doc_data["chapters"]:
        return JSONResponse({"error": "请先上传PDF文档"}, status_code=400)

    if not _vector_index.is_built:
        return JSONResponse({"error": "向量索引尚未构建完成"}, status_code=400)

    question = req.question
    _qa_history.append({"role": "user", "content": question})

    def generate():
        full_text = ""
        for chunk in answer_stream(question, _vector_index, _qa_history):
            full_text += chunk
            yield f"data: {json.dumps({'content': chunk}, ensure_ascii=False)}\n\n"

        # 保存AI回复到历史
        _qa_history.append({"role": "assistant", "content": full_text})

        # 限制历史长度
        if len(_qa_history) > 20:
            _qa_history[:] = _qa_history[-20:]

        yield f"data: {json.dumps({'done': True})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.post("/api/qa/clear")
async def clear_qa():
    """清空Q&A对话历史"""
    global _qa_history
    _qa_history = []
    return {"status": "ok"}


# ============================================================
# 启动
# ============================================================
if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8003))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)
