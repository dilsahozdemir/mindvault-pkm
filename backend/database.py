import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from .config import settings


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def get_conn():
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(settings.db_path), timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                full_name TEXT NOT NULL DEFAULT '',
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'user' CHECK(role IN ('admin', 'user')),
                preferred_provider TEXT NOT NULL DEFAULT '',
                gemini_api_key TEXT NOT NULL DEFAULT '',
                openai_api_key TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                last_login_at TEXT
            );

            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                filename TEXT NOT NULL,
                extension TEXT NOT NULL,
                size_bytes INTEGER NOT NULL DEFAULT 0,
                chunk_count INTEGER NOT NULL DEFAULT 0,
                indexed INTEGER NOT NULL DEFAULT 0,
                uploaded_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(user_id, filename),
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS activity_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                username TEXT NOT NULL DEFAULT '',
                action TEXT NOT NULL,
                detail TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE SET NULL
            );
            """
        )


def count_users() -> int:
    with get_conn() as conn:
        row = conn.execute("SELECT COUNT(*) AS c FROM users").fetchone()
        return int(row["c"]) if row else 0


def has_admin() -> bool:
    with get_conn() as conn:
        row = conn.execute("SELECT 1 FROM users WHERE role = 'admin' LIMIT 1").fetchone()
        return row is not None


def get_user_by_username(username: str) -> Optional[Dict[str, Any]]:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM users WHERE username = ? COLLATE NOCASE", (username.strip(),)).fetchone()
        return dict(row) if row else None


def get_user_by_id(user_id: int) -> Optional[Dict[str, Any]]:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        return dict(row) if row else None


def create_user(username: str, full_name: str, password_hash: str, role: str = "user") -> Dict[str, Any]:
    now = _utc_now()
    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO users (username, full_name, password_hash, role, created_at, last_login_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (username.strip(), full_name.strip() or username.strip(), password_hash, role, now, now),
        )
        user_id = cur.lastrowid
    user = get_user_by_id(int(user_id))
    assert user is not None
    return user


def touch_last_login(user_id: int) -> None:
    with get_conn() as conn:
        conn.execute("UPDATE users SET last_login_at = ? WHERE id = ?", (_utc_now(), user_id))


def update_user_ai_prefs(
    user_id: int,
    preferred_provider: Optional[str] = None,
    gemini_api_key: Optional[str] = None,
    openai_api_key: Optional[str] = None,
) -> None:
    user = get_user_by_id(user_id)
    if not user:
        return
    prov = preferred_provider if preferred_provider is not None else user["preferred_provider"]
    g_key = gemini_api_key if gemini_api_key is not None else user["gemini_api_key"]
    o_key = openai_api_key if openai_api_key is not None else user["openai_api_key"]
    with get_conn() as conn:
        conn.execute(
            """
            UPDATE users
            SET preferred_provider = ?, gemini_api_key = ?, openai_api_key = ?
            WHERE id = ?
            """,
            (prov, g_key, o_key, user_id),
        )


def upsert_document_record(
    user_id: int,
    filename: str,
    extension: str,
    size_bytes: int,
    chunk_count: int = 0,
    indexed: bool = False,
) -> None:
    now = _utc_now()
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO documents (user_id, filename, extension, size_bytes, chunk_count, indexed, uploaded_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id, filename) DO UPDATE SET
                extension = excluded.extension,
                size_bytes = excluded.size_bytes,
                chunk_count = excluded.chunk_count,
                indexed = excluded.indexed,
                updated_at = excluded.updated_at
            """,
            (user_id, filename, extension, size_bytes, chunk_count, 1 if indexed else 0, now, now),
        )


def update_document_index_status(user_id: int, filename: str, chunk_count: int) -> None:
    with get_conn() as conn:
        conn.execute(
            """
            UPDATE documents
            SET chunk_count = ?, indexed = ?, updated_at = ?
            WHERE user_id = ? AND filename = ?
            """,
            (chunk_count, 1 if chunk_count > 0 else 0, _utc_now(), user_id, filename),
        )


def delete_document_record(user_id: int, filename: str) -> None:
    with get_conn() as conn:
        conn.execute("DELETE FROM documents WHERE user_id = ? AND filename = ?", (user_id, filename))


def log_activity(user_id: Optional[int], username: str, action: str, detail: str = "") -> None:
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO activity_logs (user_id, username, action, detail, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (user_id, username, action, detail[:500], _utc_now()),
        )


def list_all_users_with_stats() -> List[Dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT
                u.id, u.username, u.full_name, u.role, u.preferred_provider,
                u.created_at, u.last_login_at,
                COUNT(d.id) AS doc_count,
                COALESCE(SUM(d.chunk_count), 0) AS total_chunks,
                COALESCE(SUM(d.size_bytes), 0) AS total_bytes
            FROM users u
            LEFT JOIN documents d ON d.user_id = u.id
            GROUP BY u.id
            ORDER BY u.id ASC
            """
        ).fetchall()
        return [dict(r) for r in rows]


def list_all_documents_admin() -> List[Dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT
                d.id, d.user_id, u.username, u.full_name,
                d.filename, d.extension, d.size_bytes, d.chunk_count, d.indexed,
                d.uploaded_at, d.updated_at
            FROM documents d
            JOIN users u ON u.id = d.user_id
            ORDER BY d.updated_at DESC
            """
        ).fetchall()
        return [dict(r) for r in rows]


def list_recent_logs(limit: int = 80) -> List[Dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT id, user_id, username, action, detail, created_at
            FROM activity_logs
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]


def delete_user_by_id(user_id: int) -> None:
    with get_conn() as conn:
        conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
