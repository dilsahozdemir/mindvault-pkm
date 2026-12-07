import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from .config import settings

try:
    import psycopg
    from psycopg.rows import dict_row
except ImportError:  # pragma: no cover
    psycopg = None
    dict_row = None


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def is_postgres() -> bool:
    url = settings.database_url.strip().lower()
    return url.startswith("postgres://") or url.startswith("postgresql://")


def _normalize_pg_url(url: str) -> str:
    if url.startswith("postgres://"):
        return "postgresql://" + url[len("postgres://") :]
    return url


def _adapt_sql(sql: str) -> str:
    return sql.replace("?", "%s") if is_postgres() else sql


@contextmanager
def get_conn():
    if is_postgres():
        if psycopg is None:
            raise RuntimeError("PostgreSQL bağlantısı için 'psycopg' paketi kurulu değil.")
        conn = psycopg.connect(_normalize_pg_url(settings.database_url), row_factory=dict_row)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
    else:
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
    if is_postgres():
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS system_kv (
                        k TEXT PRIMARY KEY,
                        v TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS users (
                        id SERIAL PRIMARY KEY,
                        username TEXT NOT NULL UNIQUE,
                        full_name TEXT NOT NULL DEFAULT '',
                        password_hash TEXT NOT NULL,
                        role TEXT NOT NULL DEFAULT 'user' CHECK(role IN ('admin', 'user')),
                        preferred_provider TEXT NOT NULL DEFAULT '',
                        gemini_api_key TEXT NOT NULL DEFAULT '',
                        openai_api_key TEXT NOT NULL DEFAULT '',
                        created_at TEXT NOT NULL,
                        last_login_at TEXT
                    );

                    CREATE UNIQUE INDEX IF NOT EXISTS idx_users_username_lower ON users (LOWER(username));

                    CREATE TABLE IF NOT EXISTS documents (
                        id SERIAL PRIMARY KEY,
                        user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                        filename TEXT NOT NULL,
                        extension TEXT NOT NULL,
                        size_bytes INTEGER NOT NULL DEFAULT 0,
                        chunk_count INTEGER NOT NULL DEFAULT 0,
                        indexed INTEGER NOT NULL DEFAULT 0,
                        file_data BYTEA,
                        uploaded_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        UNIQUE(user_id, filename)
                    );

                    CREATE TABLE IF NOT EXISTS activity_logs (
                        id SERIAL PRIMARY KEY,
                        user_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
                        username TEXT NOT NULL DEFAULT '',
                        action TEXT NOT NULL,
                        detail TEXT NOT NULL DEFAULT '',
                        created_at TEXT NOT NULL
                    );
                    """
                )
        return

    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS system_kv (
                k TEXT PRIMARY KEY,
                v TEXT NOT NULL
            );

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
                file_data BLOB,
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
        cols = [r["name"] for r in conn.execute("PRAGMA table_info(documents)").fetchall()]
        if "file_data" not in cols:
            conn.execute("ALTER TABLE documents ADD COLUMN file_data BLOB")


def get_system_kv(key: str) -> Optional[str]:
    with get_conn() as conn:
        row = conn.execute(_adapt_sql("SELECT v FROM system_kv WHERE k = ?"), (key,)).fetchone()
        return str(row["v"]) if row else None


def set_system_kv(key: str, value: str) -> None:
    with get_conn() as conn:
        conn.execute(
            _adapt_sql(
                """
                INSERT INTO system_kv (k, v) VALUES (?, ?)
                ON CONFLICT(k) DO UPDATE SET v = excluded.v
                """
            ),
            (key, value),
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
    clean = username.strip()
    with get_conn() as conn:
        row = conn.execute(
            _adapt_sql("SELECT * FROM users WHERE LOWER(username) = LOWER(?)"),
            (clean,),
        ).fetchone()
        return dict(row) if row else None


def get_user_by_id(user_id: int) -> Optional[Dict[str, Any]]:
    with get_conn() as conn:
        row = conn.execute(_adapt_sql("SELECT * FROM users WHERE id = ?"), (user_id,)).fetchone()
        return dict(row) if row else None


def create_user(username: str, full_name: str, password_hash: str, role: str = "user") -> Dict[str, Any]:
    now = _utc_now()
    clean = username.strip()
    display = full_name.strip() or clean
    with get_conn() as conn:
        if is_postgres():
            row = conn.execute(
                """
                INSERT INTO users (username, full_name, password_hash, role, created_at, last_login_at)
                VALUES (%s, %s, %s, %s, %s, %s)
                RETURNING id
                """,
                (clean, display, password_hash, role, now, now),
            ).fetchone()
            user_id = int(row["id"])
        else:
            cur = conn.execute(
                """
                INSERT INTO users (username, full_name, password_hash, role, created_at, last_login_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (clean, display, password_hash, role, now, now),
            )
            user_id = int(cur.lastrowid)
    user = get_user_by_id(user_id)
    assert user is not None
    return user


def update_user_admin_credentials(user_id: int, password_hash: str) -> None:
    with get_conn() as conn:
        conn.execute(
            _adapt_sql("UPDATE users SET password_hash = ?, role = 'admin' WHERE id = ?"),
            (password_hash, user_id),
        )


def touch_last_login(user_id: int) -> None:
    with get_conn() as conn:
        conn.execute(_adapt_sql("UPDATE users SET last_login_at = ? WHERE id = ?"), (_utc_now(), user_id))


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
            _adapt_sql(
                """
                UPDATE users
                SET preferred_provider = ?, gemini_api_key = ?, openai_api_key = ?
                WHERE id = ?
                """
            ),
            (prov, g_key, o_key, user_id),
        )


def upsert_document_record(
    user_id: int,
    filename: str,
    extension: str,
    size_bytes: int,
    chunk_count: int = 0,
    indexed: bool = False,
    file_data: Optional[bytes] = None,
) -> None:
    now = _utc_now()
    with get_conn() as conn:
        if file_data is not None:
            conn.execute(
                _adapt_sql(
                    """
                    INSERT INTO documents (user_id, filename, extension, size_bytes, chunk_count, indexed, file_data, uploaded_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(user_id, filename) DO UPDATE SET
                        extension = excluded.extension,
                        size_bytes = excluded.size_bytes,
                        chunk_count = excluded.chunk_count,
                        indexed = excluded.indexed,
                        file_data = excluded.file_data,
                        updated_at = excluded.updated_at
                    """
                ),
                (user_id, filename, extension, size_bytes, chunk_count, 1 if indexed else 0, file_data, now, now),
            )
        else:
            conn.execute(
                _adapt_sql(
                    """
                    INSERT INTO documents (user_id, filename, extension, size_bytes, chunk_count, indexed, uploaded_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(user_id, filename) DO UPDATE SET
                        extension = excluded.extension,
                        size_bytes = excluded.size_bytes,
                        chunk_count = excluded.chunk_count,
                        indexed = excluded.indexed,
                        updated_at = excluded.updated_at
                    """
                ),
                (user_id, filename, extension, size_bytes, chunk_count, 1 if indexed else 0, now, now),
            )


def list_user_documents_with_blobs(user_id: int) -> List[Dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            _adapt_sql("SELECT filename, file_data FROM documents WHERE user_id = ?"),
            (user_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def update_document_index_status(user_id: int, filename: str, chunk_count: int) -> None:
    with get_conn() as conn:
        conn.execute(
            _adapt_sql(
                """
                UPDATE documents
                SET chunk_count = ?, indexed = ?, updated_at = ?
                WHERE user_id = ? AND filename = ?
                """
            ),
            (chunk_count, 1 if chunk_count > 0 else 0, _utc_now(), user_id, filename),
        )


def delete_document_record(user_id: int, filename: str) -> None:
    with get_conn() as conn:
        conn.execute(
            _adapt_sql("DELETE FROM documents WHERE user_id = ? AND filename = ?"),
            (user_id, filename),
        )


def log_activity(user_id: Optional[int], username: str, action: str, detail: str = "") -> None:
    with get_conn() as conn:
        conn.execute(
            _adapt_sql(
                """
                INSERT INTO activity_logs (user_id, username, action, detail, created_at)
                VALUES (?, ?, ?, ?, ?)
                """
            ),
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
            GROUP BY u.id, u.username, u.full_name, u.role, u.preferred_provider, u.created_at, u.last_login_at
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
            _adapt_sql(
                """
                SELECT id, user_id, username, action, detail, created_at
                FROM activity_logs
                ORDER BY id DESC
                LIMIT ?
                """
            ),
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]


def delete_user_by_id(user_id: int) -> None:
    with get_conn() as conn:
        conn.execute(_adapt_sql("DELETE FROM users WHERE id = ?"), (user_id,))
