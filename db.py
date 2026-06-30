"""
SQLite 数据库模块 - 多书管理与历史持久化
"""
import sqlite3
import json
import os
import uuid
from datetime import datetime
from pathlib import Path

# 支持 Railway 持久化卷挂载（环境变量 RAILWAY_VOLUME_MOUNT_PATH）
_volume_path = os.getenv("RAILWAY_VOLUME_MOUNT_PATH")
if _volume_path:
    DATA_DIR = Path(_volume_path) / "reader_data"
else:
    DATA_DIR = Path(__file__).parent / "data"
DB_PATH = DATA_DIR / "reader.db"


def _get_conn() -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db():
    """初始化数据库表"""
    conn = _get_conn()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS books (
            id TEXT PRIMARY KEY,
            filename TEXT NOT NULL,
            title TEXT DEFAULT '',
            author TEXT DEFAULT '',
            total_pages INTEGER DEFAULT 0,
            metadata_json TEXT DEFAULT '{}',
            chapters_json TEXT DEFAULT '[]',
            full_text TEXT DEFAULT '',
            vector_chunks_json TEXT DEFAULT '[]',
            created_at TEXT DEFAULT ''
        );
        CREATE TABLE IF NOT EXISTS summaries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            book_id TEXT NOT NULL,
            chapter_id INTEGER NOT NULL,
            summary_json TEXT DEFAULT '{}',
            created_at TEXT DEFAULT '',
            FOREIGN KEY (book_id) REFERENCES books(id) ON DELETE CASCADE,
            UNIQUE(book_id, chapter_id)
        );
        CREATE TABLE IF NOT EXISTS qa_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            book_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT DEFAULT '',
            created_at TEXT DEFAULT '',
            FOREIGN KEY (book_id) REFERENCES books(id) ON DELETE CASCADE
        );
        CREATE TABLE IF NOT EXISTS glossaries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            book_id TEXT NOT NULL,
            chapter_id INTEGER NOT NULL,
            glossary_json TEXT DEFAULT '[]',
            created_at TEXT DEFAULT '',
            FOREIGN KEY (book_id) REFERENCES books(id) ON DELETE CASCADE,
            UNIQUE(book_id, chapter_id)
        );
    """)
    conn.commit()
    conn.close()


# ============================================================
# Books CRUD
# ============================================================
def save_book(filename: str, title: str, author: str, total_pages: int,
              metadata: dict, chapters: list, full_text: str,
              vector_chunks: list = None) -> str:
    """保存一本书到数据库，返回 book_id"""
    conn = _get_conn()
    book_id = uuid.uuid4().hex[:12]
    now = datetime.now().isoformat()
    conn.execute("""
        INSERT INTO books (id, filename, title, author, total_pages,
                           metadata_json, chapters_json, full_text,
                           vector_chunks_json, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (book_id, filename, title, author, total_pages,
          json.dumps(metadata, ensure_ascii=False),
          json.dumps(chapters, ensure_ascii=False),
          full_text,
          json.dumps(vector_chunks or [], ensure_ascii=False),
          now))
    conn.commit()
    conn.close()
    return book_id


def list_books() -> list:
    """列出所有书籍"""
    conn = _get_conn()
    rows = conn.execute("""
        SELECT id, filename, title, author, total_pages, created_at
        FROM books ORDER BY created_at DESC
    """).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_book(book_id: str) -> dict | None:
    """获取一本书的完整数据"""
    conn = _get_conn()
    row = conn.execute("SELECT * FROM books WHERE id = ?", (book_id,)).fetchone()
    conn.close()
    if not row:
        return None
    d = dict(row)
    d["metadata"] = json.loads(d.pop("metadata_json", "{}"))
    d["chapters"] = json.loads(d.pop("chapters_json", "[]"))
    d["vector_chunks"] = json.loads(d.pop("vector_chunks_json", "[]"))
    return d


def delete_book(book_id: str) -> bool:
    """删除一本书及其所有关联数据"""
    conn = _get_conn()
    conn.execute("DELETE FROM qa_history WHERE book_id = ?", (book_id,))
    conn.execute("DELETE FROM summaries WHERE book_id = ?", (book_id,))
    conn.execute("DELETE FROM glossaries WHERE book_id = ?", (book_id,))
    cursor = conn.execute("DELETE FROM books WHERE id = ?", (book_id,))
    conn.commit()
    deleted = cursor.rowcount > 0
    conn.close()
    return deleted


def update_book_vectors(book_id: str, vector_chunks: list):
    """更新书籍的向量数据"""
    conn = _get_conn()
    conn.execute("""
        UPDATE books SET vector_chunks_json = ? WHERE id = ?
    """, (json.dumps(vector_chunks, ensure_ascii=False), book_id))
    conn.commit()
    conn.close()


# ============================================================
# Summaries CRUD
# ============================================================
def save_summary(book_id: str, chapter_id: int, summary: dict):
    """保存章节总结"""
    conn = _get_conn()
    now = datetime.now().isoformat()
    conn.execute("""
        INSERT OR REPLACE INTO summaries (book_id, chapter_id, summary_json, created_at)
        VALUES (?, ?, ?, ?)
    """, (book_id, chapter_id, json.dumps(summary, ensure_ascii=False), now))
    conn.commit()
    conn.close()


def get_summaries(book_id: str) -> dict:
    """获取一本书所有章节总结，返回 {chapter_id: summary_dict}"""
    conn = _get_conn()
    rows = conn.execute("""
        SELECT chapter_id, summary_json FROM summaries WHERE book_id = ?
    """, (book_id,)).fetchall()
    conn.close()
    result = {}
    for r in rows:
        result[r["chapter_id"]] = json.loads(r["summary_json"])
    return result


def get_summary(book_id: str, chapter_id: int) -> dict | None:
    """获取单个章节总结"""
    conn = _get_conn()
    row = conn.execute("""
        SELECT summary_json FROM summaries WHERE book_id = ? AND chapter_id = ?
    """, (book_id, chapter_id)).fetchone()
    conn.close()
    if row:
        return json.loads(row["summary_json"])
    return None


# ============================================================
# Q&A History
# ============================================================
def save_qa_message(book_id: str, role: str, content: str):
    """保存一条 Q&A 消息"""
    conn = _get_conn()
    now = datetime.now().isoformat()
    conn.execute("""
        INSERT INTO qa_history (book_id, role, content, created_at)
        VALUES (?, ?, ?, ?)
    """, (book_id, role, content, now))
    conn.commit()
    conn.close()


def get_qa_history(book_id: str, limit: int = 20) -> list:
    """获取 Q&A 历史"""
    conn = _get_conn()
    rows = conn.execute("""
        SELECT role, content FROM qa_history
        WHERE book_id = ? ORDER BY id DESC LIMIT ?
    """, (book_id, limit)).fetchall()
    conn.close()
    return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]


def clear_qa_history(book_id: str):
    """清空 Q&A 历史"""
    conn = _get_conn()
    conn.execute("DELETE FROM qa_history WHERE book_id = ?", (book_id,))
    conn.commit()
    conn.close()


# ============================================================
# Glossary CRUD
# ============================================================
def save_glossary(book_id: str, chapter_id: int, glossary: list):
    """保存章节术语表"""
    conn = _get_conn()
    now = datetime.now().isoformat()
    conn.execute("""
        INSERT OR REPLACE INTO glossaries (book_id, chapter_id, glossary_json, created_at)
        VALUES (?, ?, ?, ?)
    """, (book_id, chapter_id, json.dumps(glossary, ensure_ascii=False), now))
    conn.commit()
    conn.close()


def get_glossaries(book_id: str) -> dict:
    """获取所有章节术语表 {chapter_id: [terms]}"""
    conn = _get_conn()
    rows = conn.execute("""
        SELECT chapter_id, glossary_json FROM glossaries WHERE book_id = ?
    """, (book_id,)).fetchall()
    conn.close()
    result = {}
    for r in rows:
        result[r["chapter_id"]] = json.loads(r["glossary_json"])
    return result


# ============================================================
# 初始化
# ============================================================
init_db()
