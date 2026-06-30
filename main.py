"""
FastAPI 主入口 - PDF读书智能体 v2.1
多用户Session隔离 | 多书管理 | AI章节检测 | 思维导图 | 概念词典 | 阅读路径 | AI检测 | 答疑
"""
import os
import json
import uuid
import time
import threading
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Request, Response
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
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

app = FastAPI(title="PDF读书智能体", version="2.1.0")

# CORS 配置，支持 Railway 多用户访问
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

static_dir = Path(__file__).parent / "static"
static_dir.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

# 上传目录，支持 Railway 卷挂载
_upload_volume = os.getenv("RAILWAY_VOLUME_MOUNT_PATH")
if _upload_volume:
    UPLOAD_DIR = Path(_upload_volume) / "uploads"
else:
    UPLOAD_DIR = Path(__file__).parent / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Session 管理 - 每个用户独立状态
# ============================================================
class UserSession:
    """单个用户会话的状态"""
    def __init__(self):
        self.book_id: str | None = None
        self.doc_data = {"filename": "", "total_pages": 0, "metadata": {}, "chapters": [], "full_text": ""}
        self.vector_index = VectorIndex()
        self.summaries: dict = {}       # {chapter_id: summary}
        self.qa_history: list = []
        self.glossaries: dict = {}      # {chapter_id: [terms]}
        self.last_active: float = time.time()

    def touch(self):
        self.last_active = time.time()


class SessionManager:
    """管理所有用户会话"""
    def __init__(self, ttl: int = 7200):
        self._sessions: dict[str, UserSession] = {}
        self._lock = threading.Lock()
        self._ttl = ttl  # 2小时过期

    def get_or_create(self, session_id: str | None) -> tuple[str, UserSession]:
        with self._lock:
            if session_id and session_id in self._sessions:
                s = self._sessions[session_id]
                s.touch()
                return session_id, s
            # 创建新 session
            new_id = uuid.uuid4().hex[:16]
            self._sessions[new_id] = UserSession()
            self._cleanup_expired()
            return new_id, self._sessions[new_id]

    def get(self, session_id: str) -> UserSession | None:
        with self._lock:
            s = self._sessions.get(session_id)
            if s:
                s.touch()
            return s

    def _cleanup_expired(self):
        now = time.time()
        expired = [k for k, v in self._sessions.items() if now - v.last_active > self._ttl]
        for k in expired:
            del self._sessions[k]


sessions = SessionManager(ttl=14400)  # 4小时过期


def _get_session(request: Request) -> tuple[str, UserSession]:
    """从 cookie 或 header 获取或创建 session"""
    sid = request.cookies.get("sid")
    # 兆底：从 header 或 query 参数获取
    if not sid:
        sid = request.headers.get("x-session-id")
    if not sid:
        sid = request.query_params.get("sid")
    return sessions.get_or_create(sid)


def _set_session_cookie(response: Response, sid: str):
    """设置 session cookie，兼容 Railway HTTPS 部署"""
    # Railway 部署时为 HTTPS，需要 SameSite=None + Secure
    # 本地开发时为 HTTP，使用 Lax
    is_https = os.getenv("RAILWAY_STATIC_URL") or os.getenv("RENDER_EXTERNAL_URL")
    if is_https:
        response.set_cookie(
            "sid", sid, max_age=86400 * 7,
            httponly=True, samesite="none", secure=True
        )
    else:
        response.set_cookie(
            "sid", sid, max_age=86400 * 7,
            httponly=True, samesite="lax"
        )
    # 同时在 header 中返回 session id 作为兜底
    response.headers["X-Session-ID"] = sid


def _get_chapter(session: UserSession, chapter_id: int) -> dict | None:
    for ch in session.doc_data["chapters"]:
        if ch["id"] == chapter_id:
            return ch
    return None


def _load_book_into_session(session: UserSession, book_id: str) -> bool:
    book = db.get_book(book_id)
    if not book:
        return False

    session.book_id = book_id
    session.doc_data = {
        "filename": book["filename"],
        "total_pages": book["total_pages"],
        "metadata": book["metadata"],
        "chapters": book["chapters"],
        "full_text": book["full_text"],
    }
    session.summaries = db.get_summaries(book_id)
    session.qa_history = db.get_qa_history(book_id, limit=20)
    session.glossaries = db.get_glossaries(book_id)

    # 重建向量索引
    session.vector_index = VectorIndex()
    try:
        session.vector_index.build(book["chapters"])
    except Exception:
        pass

    return True


def _build_chapter_list(session: UserSession) -> list:
    return [
        {
            "id": ch["id"],
            "title": ch["title"],
            "start_page": ch["start_page"],
            "end_page": ch["end_page"],
            "char_count": len(ch["content"]),
            "summarized": ch["id"] in session.summaries,
            "has_glossary": ch["id"] in session.glossaries,
        }
        for ch in session.doc_data["chapters"]
    ]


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
async def get_books(request: Request, response: Response):
    sid, session = _get_session(request)
    _set_session_cookie(response, sid)
    return {"books": db.list_books(), "current_book_id": session.book_id}


@app.post("/api/books/{book_id}/select")
async def select_book(book_id: str, request: Request, response: Response):
    sid, session = _get_session(request)
    _set_session_cookie(response, sid)
    if not _load_book_into_session(session, book_id):
        return JSONResponse({"error": "书籍不存在"}, status_code=404)

    return {
        "status": "ok", "book_id": book_id,
        "filename": session.doc_data["filename"],
        "total_pages": session.doc_data["total_pages"],
        "chapters": len(session.doc_data["chapters"]),
        "vector_built": session.vector_index.is_built,
        "summarized": len(session.summaries),
        "metadata": session.doc_data["metadata"],
        "chapter_list": _build_chapter_list(session),
    }


@app.delete("/api/books/{book_id}")
async def delete_book_api(book_id: str, request: Request):
    sid, session = _get_session(request)
    if not db.delete_book(book_id):
        return JSONResponse({"error": "书籍不存在"}, status_code=404)
    if session.book_id == book_id:
        session.book_id = None
        session.doc_data["chapters"] = []
        session.summaries.clear()
        session.qa_history.clear()
        session.glossaries.clear()
    return {"status": "ok"}


# ============================================================
# 文档上传
# ============================================================
@app.post("/api/upload")
async def upload_pdf(request: Request, response: Response, file: UploadFile = File(...)):
    sid, session = _get_session(request)
    _set_session_cookie(response, sid)

    if not file.filename.endswith(".pdf"):
        return JSONResponse({"error": "请上传 .pdf 格式文件"}, status_code=400)

    save_path = UPLOAD_DIR / file.filename
    with open(save_path, "wb") as f:
        content = await file.read()
        f.write(content)

    try:
        parsed = parse_pdf(str(save_path))
    except Exception as e:
        return JSONResponse({"error": f"PDF解析失败: {str(e)}"}, status_code=500)

    if not parsed["chapters"]:
        return JSONResponse({"error": "未能从PDF中提取任何内容，请检查文件"}, status_code=400)

    metadata = parsed.get("metadata", {})

    book_id = db.save_book(
        filename=file.filename,
        title=metadata.get("title", "") or file.filename.replace(".pdf", ""),
        author=metadata.get("author", ""),
        total_pages=parsed["total_pages"],
        metadata=metadata, chapters=parsed["chapters"], full_text=parsed["full_text"],
    )

    # 加载到当前 session
    session.book_id = book_id
    session.doc_data = {
        "filename": file.filename, "total_pages": parsed["total_pages"],
        "metadata": metadata, "chapters": parsed["chapters"], "full_text": parsed["full_text"],
    }
    session.summaries = {}
    session.qa_history = []
    session.glossaries = {}

    vector_error = None
    chunk_count = 0
    session.vector_index = VectorIndex()
    try:
        chunk_count = session.vector_index.build(parsed["chapters"])
    except Exception as e:
        vector_error = str(e)

    return {
        "status": "ok", "book_id": book_id, "filename": file.filename,
        "total_pages": parsed["total_pages"], "chapters": len(parsed["chapters"]),
        "chunks": chunk_count, "vector_built": session.vector_index.is_built,
        "vector_error": vector_error, "metadata": metadata,
        "chapter_list": _build_chapter_list(session),
    }


# ============================================================
# 状态与章节查询
# ============================================================
@app.get("/api/status")
async def status(request: Request, response: Response):
    sid, session = _get_session(request)
    _set_session_cookie(response, sid)
    return {
        "loaded": bool(session.doc_data["chapters"]),
        "book_id": session.book_id,
        "filename": session.doc_data["filename"],
        "total_pages": session.doc_data["total_pages"],
        "chapters": len(session.doc_data["chapters"]),
        "metadata": session.doc_data["metadata"],
        "vector_built": session.vector_index.is_built,
        "chunk_count": session.vector_index.chunk_count,
        "summarized": len(session.summaries),
        "glossary_count": sum(len(v) for v in session.glossaries.values()),
        "chapter_list": _build_chapter_list(session),
    }


@app.get("/api/chapters")
async def get_chapters(request: Request):
    sid, session = _get_session(request)
    if not session.doc_data["chapters"]:
        return JSONResponse({"error": "请先上传PDF文档"}, status_code=400)
    return {"chapters": _build_chapter_list(session)}


@app.get("/api/chapter/{chapter_id}")
async def get_chapter(chapter_id: int, request: Request):
    sid, session = _get_session(request)
    ch = _get_chapter(session, chapter_id)
    if not ch:
        return JSONResponse({"error": "章节不存在"}, status_code=404)
    return {
        "id": ch["id"], "title": ch["title"],
        "start_page": ch["start_page"], "end_page": ch["end_page"],
        "content": ch["content"],
        "summary": session.summaries.get(chapter_id),
        "glossary": session.glossaries.get(chapter_id, []),
    }


# ============================================================
# 章节总结
# ============================================================
@app.post("/api/summarize/chapter/{chapter_id}")
async def summarize_chapter_api(chapter_id: int, request: Request):
    sid, session = _get_session(request)
    ch = _get_chapter(session, chapter_id)
    if not ch:
        return JSONResponse({"error": "章节不存在"}, status_code=404)

    if chapter_id in session.summaries:
        return {"status": "ok", "chapter_id": chapter_id, "summary": session.summaries[chapter_id], "cached": True}

    try:
        summary = summarize_chapter(ch)
        session.summaries[chapter_id] = summary
        if session.book_id:
            db.save_summary(session.book_id, chapter_id, summary)
        return {"status": "ok", "chapter_id": chapter_id, "summary": summary, "cached": False}
    except Exception as e:
        return JSONResponse({"error": f"总结生成失败: {str(e)}"}, status_code=500)


@app.post("/api/summarize/all")
async def summarize_all(request: Request):
    sid, session = _get_session(request)
    if not session.doc_data["chapters"]:
        return JSONResponse({"error": "请先上传PDF文档"}, status_code=400)

    chapters = session.doc_data["chapters"]

    def generate():
        total = len(chapters)
        for i, ch in enumerate(chapters):
            yield f"data: {json.dumps({'progress': {'current': i, 'total': total, 'title': ch['title']}}, ensure_ascii=False)}\n\n"

            if ch["id"] not in session.summaries:
                try:
                    summary = summarize_chapter(ch)
                    session.summaries[ch["id"]] = summary
                    if session.book_id:
                        db.save_summary(session.book_id, ch["id"], summary)
                except Exception as e:
                    summary = {"title": ch["title"], "one_line": "", "key_points": [],
                               "summary": f"总结生成失败: {str(e)}",
                               "page_range": f"第{ch['start_page']}-{ch['end_page']}页"}
            else:
                summary = session.summaries[ch["id"]]

            yield f"data: {json.dumps({'summary': summary, 'chapter_id': ch['id']}, ensure_ascii=False)}\n\n"

        yield f"data: {json.dumps({'done': True, 'total': total})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


# ============================================================
# 全书概览
# ============================================================
@app.post("/api/overview/stream")
async def overview_stream(request: Request):
    sid, session = _get_session(request)
    if not session.doc_data["chapters"]:
        return JSONResponse({"error": "请先上传PDF文档"}, status_code=400)

    unsolved = [ch for ch in session.doc_data["chapters"] if ch["id"] not in session.summaries]
    if unsolved:
        return JSONResponse({"error": f"还有 {len(unsolved)} 个章节未总结"}, status_code=400)

    chapter_summaries = [session.summaries[ch["id"]] for ch in session.doc_data["chapters"] if ch["id"] in session.summaries]

    def generate():
        for chunk in generate_overview_stream(chapter_summaries):
            yield f"data: {json.dumps({'content': chunk}, ensure_ascii=False)}\n\n"
        yield f"data: {json.dumps({'done': True})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


# ============================================================
# 知识思维导图
# ============================================================
@app.post("/api/mindmap/stream")
async def mindmap_stream(request: Request):
    sid, session = _get_session(request)
    if not session.doc_data["chapters"]:
        return JSONResponse({"error": "请先上传PDF文档"}, status_code=400)
    if not session.summaries:
        return JSONResponse({"error": "请先生成章节总结"}, status_code=400)

    cs = [session.summaries[ch["id"]] for ch in session.doc_data["chapters"] if ch["id"] in session.summaries]
    book_title = session.doc_data.get("metadata", {}).get("title", "") or session.doc_data["filename"]

    def generate():
        for chunk in generate_mindmap_stream(book_title, cs):
            yield f"data: {json.dumps({'content': chunk}, ensure_ascii=False)}\n\n"
        yield f"data: {json.dumps({'done': True})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.post("/api/mindmap/chapter/{chapter_id}/stream")
async def mindmap_chapter_stream(chapter_id: int, request: Request):
    sid, session = _get_session(request)
    ch = _get_chapter(session, chapter_id)
    if not ch:
        return JSONResponse({"error": "章节不存在"}, status_code=404)

    def generate():
        for chunk in generate_chapter_mindmap_stream(ch, session.summaries.get(chapter_id)):
            yield f"data: {json.dumps({'content': chunk}, ensure_ascii=False)}\n\n"
        yield f"data: {json.dumps({'done': True})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


# ============================================================
# 关键概念词典
# ============================================================
@app.post("/api/glossary/extract-all")
async def extract_all_glossaries(request: Request):
    sid, session = _get_session(request)
    if not session.doc_data["chapters"]:
        return JSONResponse({"error": "请先上传PDF文档"}, status_code=400)

    chapters = session.doc_data["chapters"]

    def generate():
        import re as _re
        total = len(chapters)
        for i, ch in enumerate(chapters):
            yield f"data: {json.dumps({'progress': {'current': i, 'total': total, 'title': ch['title']}}, ensure_ascii=False)}\n\n"
            if ch["id"] not in session.glossaries:
                try:
                    full_text = ""
                    for chunk in extract_glossary_stream(ch):
                        full_text += chunk
                    text = full_text.strip()
                    text = _re.sub(r'^```json\s*', '', text)
                    text = _re.sub(r'^```\s*', '', text)
                    text = _re.sub(r'\s*```$', '', text)
                    start = text.find('[')
                    end = text.rfind(']')
                    if start != -1 and end != -1:
                        terms = json.loads(text[start:end + 1])
                        session.glossaries[ch["id"]] = terms
                        if session.book_id:
                            db.save_glossary(session.book_id, ch["id"], terms)
                except Exception:
                    pass
            yield f"data: {json.dumps({'glossary': session.glossaries.get(ch['id'], []), 'chapter_id': ch['id']}, ensure_ascii=False)}\n\n"
        yield f"data: {json.dumps({'done': True, 'total': total})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.post("/api/glossary/all")
async def glossary_all(request: Request):
    sid, session = _get_session(request)
    if not session.doc_data["chapters"]:
        return JSONResponse({"error": "请先上传PDF文档"}, status_code=400)
    missing = [ch for ch in session.doc_data["chapters"] if ch["id"] not in session.glossaries]
    if missing:
        return JSONResponse({"error": f"还有 {len(missing)} 个章节未提取术语"}, status_code=400)
    merged = merge_glossaries(session.glossaries, session.doc_data["chapters"])
    return {"status": "ok", "glossary": merged}


# ============================================================
# 智能阅读路径
# ============================================================
class ReadingPathRequest(BaseModel):
    topic: str


@app.post("/api/reading-path/stream")
async def reading_path_stream(req: ReadingPathRequest, request: Request):
    sid, session = _get_session(request)
    if not session.doc_data["chapters"]:
        return JSONResponse({"error": "请先上传PDF文档"}, status_code=400)
    if not session.summaries:
        return JSONResponse({"error": "请先生成章节总结"}, status_code=400)

    cs = [session.summaries[ch["id"]] for ch in session.doc_data["chapters"] if ch["id"] in session.summaries]
    book_title = session.doc_data.get("metadata", {}).get("title", "") or session.doc_data["filename"]

    def generate():
        for chunk in suggest_reading_path_stream(req.topic, cs, book_title):
            yield f"data: {json.dumps({'content': chunk}, ensure_ascii=False)}\n\n"
        yield f"data: {json.dumps({'done': True})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


# ============================================================
# AI内容检测
# ============================================================
@app.post("/api/ai-detect/chapter/{chapter_id}/stream")
async def ai_detect_chapter_stream(chapter_id: int, request: Request):
    sid, session = _get_session(request)
    ch = _get_chapter(session, chapter_id)
    if not ch:
        return JSONResponse({"error": "章节不存在"}, status_code=404)

    def generate():
        for chunk in detect_ai_content_stream(ch["content"], ch["title"]):
            yield f"data: {json.dumps({'content': chunk}, ensure_ascii=False)}\n\n"
        yield f"data: {json.dumps({'done': True})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.get("/api/ai-detect/chapter/{chapter_id}/features")
async def ai_detect_chapter_features(chapter_id: int, request: Request):
    sid, session = _get_session(request)
    ch = _get_chapter(session, chapter_id)
    if not ch:
        return JSONResponse({"error": "章节不存在"}, status_code=404)
    return {"chapter_id": chapter_id, "features": analyze_text_features(ch["content"])}


# ============================================================
# 智能答疑
# ============================================================
class QARequest(BaseModel):
    question: str


@app.post("/api/qa/stream")
async def qa_stream(req: QARequest, request: Request):
    sid, session = _get_session(request)
    if not session.doc_data["chapters"]:
        return JSONResponse({"error": "请先上传PDF文档"}, status_code=400)
    if not session.vector_index.is_built:
        return JSONResponse({"error": "向量索引尚未构建完成"}, status_code=400)

    question = req.question
    session.qa_history.append({"role": "user", "content": question})
    if session.book_id:
        db.save_qa_message(session.book_id, "user", question)

    def generate():
        full_text = ""
        for chunk in answer_stream(question, session.vector_index, session.qa_history):
            full_text += chunk
            yield f"data: {json.dumps({'content': chunk}, ensure_ascii=False)}\n\n"

        session.qa_history.append({"role": "assistant", "content": full_text})
        if session.book_id:
            db.save_qa_message(session.book_id, "assistant", full_text)
        if len(session.qa_history) > 20:
            session.qa_history[:] = session.qa_history[-20:]

        yield f"data: {json.dumps({'done': True})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.post("/api/qa/clear")
async def clear_qa(request: Request):
    sid, session = _get_session(request)
    session.qa_history = []
    if session.book_id:
        db.clear_qa_history(session.book_id)
    return {"status": "ok"}


# ============================================================
# 导出
# ============================================================
@app.get("/api/export/overview")
async def export_overview(request: Request):
    sid, session = _get_session(request)
    if not session.summaries:
        return JSONResponse({"error": "请先生成章节总结"}, status_code=400)

    book_title = session.doc_data.get("metadata", {}).get("title", "") or session.doc_data["filename"]
    md = f"# {book_title}\n\n"
    for ch in session.doc_data["chapters"]:
        if ch["id"] in session.summaries:
            s = session.summaries[ch["id"]]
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

    from fastapi.responses import Response as Resp
    return Resp(content=md, media_type="text/markdown",
                headers={"Content-Disposition": f"attachment; filename={book_title}_summary.md"})


# ============================================================
# 启动
# ============================================================
if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8003))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)
