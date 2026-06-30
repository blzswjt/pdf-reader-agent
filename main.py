"""
FastAPI 主入口 - PDF读书智能体 v2
多书管理 | AI章节检测 | 知识思维导图 | 概念词典 | 智能阅读路径 | 智能答疑
"""
import os
import json
from pathlib import Path

from fastapi import FastAPI, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from pydantic import BaseModel

import db
from pdf_processor import parse_pdf
from embeddings import VectorIndex
from summarizer import summarize_chapter, summarize_chapter_stream, generate_overview_stream
from mindmap import generate_mindmap_stream, generate_chapter_mindmap_stream
from glossary import extract_glossary_stream, merge_glossaries
from reading_path import suggest_reading_path_stream
from ai_detector import detect_ai_content_stream, analyze_text_features
from qa import answer_stream

app = FastAPI(title="PDF读书智能体", version="2.0.0")

# 静态文件
static_dir = Path(__file__).parent / "static"
static_dir.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

# 文档存储路径
UPLOAD_DIR = Path(__file__).parent / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

# ============================================================
# 全局状态（当前选中的书）
# ============================================================
_current_book_id: str | None = None
_doc_data = {
    "filename": "",
    "total_pages": 0,
    "metadata": {},
    "chapters": [],
    "full_text": "",
}
_vector_index = VectorIndex()
_chapter_summaries: dict = {}  # {chapter_id: summary_dict}
_qa_history: list = []         # Q&A对话历史
_glossaries: dict = {}         # {chapter_id: [terms]}


def _get_chapter(chapter_id: int) -> dict | None:
    for ch in _doc_data["chapters"]:
        if ch["id"] == chapter_id:
            return ch
    return None


def _load_book_into_memory(book_id: str) -> bool:
    """从 SQLite 加载一本书到内存"""
    global _current_book_id, _doc_data, _chapter_summaries, _qa_history, _glossaries

    book = db.get_book(book_id)
    if not book:
        return False

    _current_book_id = book_id
    _doc_data = {
        "filename": book["filename"],
        "total_pages": book["total_pages"],
        "metadata": book["metadata"],
        "chapters": book["chapters"],
        "full_text": book["full_text"],
    }

    # 加载总结
    _chapter_summaries = db.get_summaries(book_id)

    # 加载 Q&A 历史
    _qa_history = db.get_qa_history(book_id, limit=20)

    # 加载术语表
    _glossaries = db.get_glossaries(book_id)

    # 重建向量索引
    if book["vector_chunks"]:
        _vector_index.chunks = book["vector_chunks"]
        # 需要从数据库恢复向量（如果有的话）
        _rebuild_vector_from_chunks(book["chapters"])
    elif book["chapters"]:
        _rebuild_vector_from_chapters(book["chapters"])

    return True


def _rebuild_vector_from_chapters(chapters: list):
    """从章节重建向量索引"""
    global _vector_index
    _vector_index = VectorIndex()
    try:
        _vector_index.build(chapters)
    except Exception:
        pass


def _rebuild_vector_from_chunks(chapters: list):
    """尝试重建向量索引"""
    _rebuild_vector_from_chapters(chapters)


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
# 书架管理
# ============================================================
@app.get("/api/books")
async def get_books():
    """获取书架列表"""
    books = db.list_books()
    return {
        "books": books,
        "current_book_id": _current_book_id,
    }


@app.post("/api/books/{book_id}/select")
async def select_book(book_id: str):
    """切换到指定书籍"""
    if not _load_book_into_memory(book_id):
        return JSONResponse({"error": "书籍不存在"}, status_code=404)

    return {
        "status": "ok",
        "book_id": book_id,
        "filename": _doc_data["filename"],
        "total_pages": _doc_data["total_pages"],
        "chapters": len(_doc_data["chapters"]),
        "vector_built": _vector_index.is_built,
        "summarized": len(_chapter_summaries),
        "metadata": _doc_data["metadata"],
        "chapter_list": _build_chapter_list(),
    }


@app.delete("/api/books/{book_id}")
async def delete_book_api(book_id: str):
    """删除书籍"""
    global _current_book_id
    if not db.delete_book(book_id):
        return JSONResponse({"error": "书籍不存在"}, status_code=404)

    # 如果删除的是当前书，清空内存
    if _current_book_id == book_id:
        _current_book_id = None
        _doc_data["chapters"] = []
        _doc_data["filename"] = ""
        _chapter_summaries.clear()
        _qa_history.clear()
        _glossaries.clear()

    return {"status": "ok"}


def _build_chapter_list() -> list:
    """构建章节列表（带总结状态）"""
    return [
        {
            "id": ch["id"],
            "title": ch["title"],
            "start_page": ch["start_page"],
            "end_page": ch["end_page"],
            "char_count": len(ch["content"]),
            "summarized": ch["id"] in _chapter_summaries,
            "has_glossary": ch["id"] in _glossaries,
        }
        for ch in _doc_data["chapters"]
    ]


# ============================================================
# 文档上传与解析
# ============================================================
@app.post("/api/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """上传PDF文件，解析章节并构建向量索引"""
    global _current_book_id, _doc_data, _chapter_summaries, _qa_history, _glossaries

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

    metadata = parsed.get("metadata", {})

    # 保存到 SQLite
    book_id = db.save_book(
        filename=file.filename,
        title=metadata.get("title", "") or file.filename.replace(".pdf", ""),
        author=metadata.get("author", ""),
        total_pages=parsed["total_pages"],
        metadata=metadata,
        chapters=parsed["chapters"],
        full_text=parsed["full_text"],
    )

    # 加载到内存
    _current_book_id = book_id
    _doc_data = {
        "filename": file.filename,
        "total_pages": parsed["total_pages"],
        "metadata": metadata,
        "chapters": parsed["chapters"],
        "full_text": parsed["full_text"],
    }
    _chapter_summaries = {}
    _qa_history = []
    _glossaries = {}

    # 构建向量索引
    vector_error = None
    chunk_count = 0
    try:
        chunk_count = _vector_index.build(parsed["chapters"])
    except Exception as e:
        vector_error = str(e)

    return {
        "status": "ok",
        "book_id": book_id,
        "filename": file.filename,
        "total_pages": parsed["total_pages"],
        "chapters": len(parsed["chapters"]),
        "chunks": chunk_count,
        "vector_built": _vector_index.is_built,
        "vector_error": vector_error,
        "metadata": metadata,
        "chapter_list": _build_chapter_list(),
    }


# ============================================================
# 状态与章节查询
# ============================================================
@app.get("/api/status")
async def status():
    return {
        "loaded": bool(_doc_data["chapters"]),
        "book_id": _current_book_id,
        "filename": _doc_data["filename"],
        "total_pages": _doc_data["total_pages"],
        "chapters": len(_doc_data["chapters"]),
        "metadata": _doc_data["metadata"],
        "vector_built": _vector_index.is_built,
        "chunk_count": _vector_index.chunk_count,
        "summarized": len(_chapter_summaries),
        "glossary_count": sum(len(v) for v in _glossaries.values()),
        "chapter_list": _build_chapter_list(),
    }


@app.get("/api/chapters")
async def get_chapters():
    if not _doc_data["chapters"]:
        return JSONResponse({"error": "请先上传PDF文档"}, status_code=400)
    return {"chapters": _build_chapter_list()}


@app.get("/api/chapter/{chapter_id}")
async def get_chapter(chapter_id: int):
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
        "glossary": _glossaries.get(chapter_id, []),
    }


# ============================================================
# 章节总结
# ============================================================
@app.post("/api/summarize/chapter/{chapter_id}")
async def summarize_chapter_api(chapter_id: int):
    ch = _get_chapter(chapter_id)
    if not ch:
        return JSONResponse({"error": "章节不存在"}, status_code=404)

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
        # 持久化到 SQLite
        if _current_book_id:
            db.save_summary(_current_book_id, chapter_id, summary)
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
    ch = _get_chapter(chapter_id)
    if not ch:
        return JSONResponse({"error": "章节不存在"}, status_code=404)

    def generate():
        full_text = ""
        for chunk in summarize_chapter_stream(ch):
            full_text += chunk
            yield f"data: {json.dumps({'content': chunk}, ensure_ascii=False)}\n\n"
        yield f"data: {json.dumps({'done': True})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.post("/api/summarize/all")
async def summarize_all():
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
                    if _current_book_id:
                        db.save_summary(_current_book_id, ch["id"], summary)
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
    if not _doc_data["chapters"]:
        return JSONResponse({"error": "请先上传PDF文档"}, status_code=400)

    unsolved = [ch for ch in _doc_data["chapters"] if ch["id"] not in _chapter_summaries]
    if unsolved:
        return JSONResponse({
            "error": f"还有 {len(unsolved)} 个章节未生成总结，请先生成所有章节总结"
        }, status_code=400)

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
# 知识思维导图
# ============================================================
@app.post("/api/mindmap/stream")
async def mindmap_stream():
    """全书思维导图"""
    if not _doc_data["chapters"]:
        return JSONResponse({"error": "请先上传PDF文档"}, status_code=400)

    if not _chapter_summaries:
        return JSONResponse({"error": "请先生成章节总结"}, status_code=400)

    chapter_summaries = [
        _chapter_summaries[ch["id"]]
        for ch in _doc_data["chapters"]
        if ch["id"] in _chapter_summaries
    ]
    book_title = _doc_data.get("metadata", {}).get("title", "") or _doc_data["filename"]

    def generate():
        for chunk in generate_mindmap_stream(book_title, chapter_summaries):
            yield f"data: {json.dumps({'content': chunk}, ensure_ascii=False)}\n\n"
        yield f"data: {json.dumps({'done': True})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.post("/api/mindmap/chapter/{chapter_id}/stream")
async def mindmap_chapter_stream(chapter_id: int):
    """单章思维导图"""
    ch = _get_chapter(chapter_id)
    if not ch:
        return JSONResponse({"error": "章节不存在"}, status_code=404)

    summary = _chapter_summaries.get(chapter_id)

    def generate():
        for chunk in generate_chapter_mindmap_stream(ch, summary):
            yield f"data: {json.dumps({'content': chunk}, ensure_ascii=False)}\n\n"
        yield f"data: {json.dumps({'done': True})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


# ============================================================
# 关键概念词典
# ============================================================
@app.post("/api/glossary/chapter/{chapter_id}/stream")
async def glossary_chapter_stream(chapter_id: int):
    """提取单章关键概念"""
    ch = _get_chapter(chapter_id)
    if not ch:
        return JSONResponse({"error": "章节不存在"}, status_code=404)

    if chapter_id in _glossaries:
        return JSONResponse({
            "status": "ok",
            "chapter_id": chapter_id,
            "glossary": _glossaries[chapter_id],
            "cached": True,
        })

    def generate():
        full_text = ""
        for chunk in extract_glossary_stream(ch):
            full_text += chunk
            yield f"data: {json.dumps({'content': chunk}, ensure_ascii=False)}\n\n"

        # 尝试解析结果
        try:
            import re
            text = full_text.strip()
            text = re.sub(r'^```json\s*', '', text)
            text = re.sub(r'^```\s*', '', text)
            text = re.sub(r'\s*```$', '', text)
            start = text.find('[')
            end = text.rfind(']')
            if start != -1 and end != -1:
                terms = json.loads(text[start:end + 1])
                _glossaries[chapter_id] = terms
                if _current_book_id:
                    db.save_glossary(_current_book_id, chapter_id, terms)
                yield f"data: {json.dumps({'parsed': True, 'terms': terms}, ensure_ascii=False)}\n\n"
        except Exception:
            pass

        yield f"data: {json.dumps({'done': True})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.post("/api/glossary/all")
async def glossary_all():
    """全书术语表"""
    if not _doc_data["chapters"]:
        return JSONResponse({"error": "请先上传PDF文档"}, status_code=400)

    # 检查是否所有章节都已提取术语
    missing = [ch for ch in _doc_data["chapters"] if ch["id"] not in _glossaries]
    if missing:
        return JSONResponse({
            "error": f"还有 {len(missing)} 个章节未提取术语，请先提取所有章节术语"
        }, status_code=400)

    merged = merge_glossaries(_glossaries, _doc_data["chapters"])
    return {"status": "ok", "glossary": merged}


@app.post("/api/glossary/extract-all")
async def extract_all_glossaries():
    """批量提取所有章节术语（SSE流式）"""
    if not _doc_data["chapters"]:
        return JSONResponse({"error": "请先上传PDF文档"}, status_code=400)

    chapters = _doc_data["chapters"]

    def generate():
        total = len(chapters)
        for i, ch in enumerate(chapters):
            yield f"data: {json.dumps({'progress': {'current': i, 'total': total, 'title': ch['title']}}, ensure_ascii=False)}\n\n"

            if ch["id"] not in _glossaries:
                try:
                    full_text = ""
                    for chunk in extract_glossary_stream(ch):
                        full_text += chunk
                    # 解析
                    import re
                    text = full_text.strip()
                    text = re.sub(r'^```json\s*', '', text)
                    text = re.sub(r'^```\s*', '', text)
                    text = re.sub(r'\s*```$', '', text)
                    start = text.find('[')
                    end = text.rfind(']')
                    if start != -1 and end != -1:
                        terms = json.loads(text[start:end + 1])
                        _glossaries[ch["id"]] = terms
                        if _current_book_id:
                            db.save_glossary(_current_book_id, ch["id"], terms)
                except Exception as e:
                    pass

            yield f"data: {json.dumps({'glossary': _glossaries.get(ch['id'], []), 'chapter_id': ch['id']}, ensure_ascii=False)}\n\n"

        yield f"data: {json.dumps({'done': True, 'total': total})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


# ============================================================
# 智能阅读路径
# ============================================================
class ReadingPathRequest(BaseModel):
    topic: str


@app.post("/api/reading-path/stream")
async def reading_path_stream(req: ReadingPathRequest):
    """智能阅读路径推荐"""
    if not _doc_data["chapters"]:
        return JSONResponse({"error": "请先上传PDF文档"}, status_code=400)

    if not _chapter_summaries:
        return JSONResponse({"error": "请先生成章节总结"}, status_code=400)

    chapter_summaries = [
        _chapter_summaries[ch["id"]]
        for ch in _doc_data["chapters"]
        if ch["id"] in _chapter_summaries
    ]
    book_title = _doc_data.get("metadata", {}).get("title", "") or _doc_data["filename"]

    def generate():
        for chunk in suggest_reading_path_stream(req.topic, chapter_summaries, book_title):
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
    if not _doc_data["chapters"]:
        return JSONResponse({"error": "请先上传PDF文档"}, status_code=400)

    if not _vector_index.is_built:
        return JSONResponse({"error": "向量索引尚未构建完成"}, status_code=400)

    question = req.question
    _qa_history.append({"role": "user", "content": question})
    if _current_book_id:
        db.save_qa_message(_current_book_id, "user", question)

    def generate():
        full_text = ""
        for chunk in answer_stream(question, _vector_index, _qa_history):
            full_text += chunk
            yield f"data: {json.dumps({'content': chunk}, ensure_ascii=False)}\n\n"

        _qa_history.append({"role": "assistant", "content": full_text})
        if _current_book_id:
            db.save_qa_message(_current_book_id, "assistant", full_text)

        if len(_qa_history) > 20:
            _qa_history[:] = _qa_history[-20:]

        yield f"data: {json.dumps({'done': True})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.post("/api/qa/clear")
async def clear_qa():
    global _qa_history
    _qa_history = []
    if _current_book_id:
        db.clear_qa_history(_current_book_id)
    return {"status": "ok"}


# ============================================================
# 导出
# ============================================================
@app.get("/api/export/overview")
async def export_overview():
    """导出全书概览为 Markdown"""
    if not _chapter_summaries:
        return JSONResponse({"error": "请先生成章节总结"}, status_code=400)

    book_title = _doc_data.get("metadata", {}).get("title", "") or _doc_data["filename"]
    md = f"# {book_title}\n\n"

    for ch in _doc_data["chapters"]:
        if ch["id"] in _chapter_summaries:
            s = _chapter_summaries[ch["id"]]
            md += f"## {s.get('title', ch['title'])}\n\n"
            if s.get("one_line"):
                md += f"> {s['one_line']}\n\n"
            if s.get("key_points"):
                md += "### 核心要点\n\n"
                for p in s["key_points"]:
                    md += f"- {p}\n"
                md += "\n"
            if s.get("summary"):
                md += f"{s['summary']}\n\n"
            md += "---\n\n"

    from fastapi.responses import Response
    return Response(
        content=md,
        media_type="text/markdown",
        headers={"Content-Disposition": f"attachment; filename={book_title}_summary.md"}
    )


# ============================================================
# AI内容检测
# ============================================================
@app.post("/api/ai-detect/chapter/{chapter_id}/stream")
async def ai_detect_chapter_stream(chapter_id: int):
    """检测指定章节的AI内容率"""
    ch = _get_chapter(chapter_id)
    if not ch:
        return JSONResponse({"error": "章节不存在"}, status_code=404)

    def generate():
        for chunk in detect_ai_content_stream(ch["content"], ch["title"]):
            yield f"data: {json.dumps({'content': chunk}, ensure_ascii=False)}\n\n"
        yield f"data: {json.dumps({'done': True})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.get("/api/ai-detect/chapter/{chapter_id}/features")
async def ai_detect_chapter_features(chapter_id: int):
    """获取指定章节的统计特征分析"""
    ch = _get_chapter(chapter_id)
    if not ch:
        return JSONResponse({"error": "章节不存在"}, status_code=404)

    features = analyze_text_features(ch["content"])
    return {"chapter_id": chapter_id, "features": features}


# ============================================================
# 启动
# ============================================================
if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8003))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)
