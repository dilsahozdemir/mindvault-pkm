import os
from pathlib import Path
from typing import Literal
from dotenv import load_dotenv, set_key

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"

if ENV_PATH.exists():
    load_dotenv(dotenv_path=ENV_PATH, override=True)

DEFAULT_GEMINI_CHAT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_GEMINI_EMBEDDING_MODEL = "gemini-embedding-001"
LEGACY_GEMINI_CHAT_MODELS = {"gemini-2.5-flash", "models/gemini-2.5-flash"}
LEGACY_GEMINI_EMBED_MODELS = {"text-embedding-004", "models/text-embedding-004"}


def _resolve_dir(env_var: str, default_name: str) -> Path:
    raw = os.getenv(env_var, default_name).strip() or default_name
    p = Path(raw)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    p.mkdir(parents=True, exist_ok=True)
    return p


class AppConfig:
    def __init__(self) -> None:
        raw_provider = os.getenv("AI_PROVIDER", "gemini").strip().lower()
        if raw_provider in {"gemini", "openai", "local"}:
            self.provider: Literal["gemini", "openai", "local"] = raw_provider  # type: ignore[assignment]
        else:
            self.provider = "gemini"

        self.gemini_api_key: str = os.getenv("GEMINI_API_KEY", "").strip()
        raw_g_chat = os.getenv("GEMINI_CHAT_MODEL", DEFAULT_GEMINI_CHAT_MODEL).strip() or DEFAULT_GEMINI_CHAT_MODEL
        self.gemini_chat_model: str = (
            DEFAULT_GEMINI_CHAT_MODEL if raw_g_chat in LEGACY_GEMINI_CHAT_MODELS else raw_g_chat
        )
        raw_g_embed = (
            os.getenv("GEMINI_EMBEDDING_MODEL", DEFAULT_GEMINI_EMBEDDING_MODEL).strip()
            or DEFAULT_GEMINI_EMBEDDING_MODEL
        )
        self.gemini_embedding_model: str = (
            DEFAULT_GEMINI_EMBEDDING_MODEL if raw_g_embed in LEGACY_GEMINI_EMBED_MODELS else raw_g_embed
        )

        self.openai_api_key: str = os.getenv("OPENAI_API_KEY", "").strip()
        self.openai_chat_model: str = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
        self.openai_embedding_model: str = (
            os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small").strip() or "text-embedding-3-small"
        )

        self.notes_dir: Path = _resolve_dir("NOTES_DIR", "notes")
        self.users_notes_dir: Path = self.notes_dir / "users"
        self.users_notes_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_dir: Path = _resolve_dir("CHROMA_DIR", "chroma_db")
        self.data_dir: Path = _resolve_dir("DATA_DIR", "data")
        self.db_path: Path = self.data_dir / "mindvault.db"

        self.admin_username: str = os.getenv("ADMIN_USERNAME", "").strip()
        self.admin_password: str = os.getenv("ADMIN_PASSWORD", "").strip()
        self.app_secret_key: str = os.getenv("APP_SECRET_KEY", "").strip()
        self.database_url: str = os.getenv("DATABASE_URL", "").strip()
        self.is_render: bool = bool(os.getenv("RENDER", "").strip() or os.getenv("RENDER_SERVICE_ID", "").strip())

    @property
    def active_api_key(self) -> str:
        if self.provider == "local":
            return "local-offline"
        return self.gemini_api_key if self.provider == "gemini" else self.openai_api_key

    @property
    def is_configured(self) -> bool:
        if self.provider == "local":
            return True
        return bool(self.active_api_key)

    @property
    def active_embedding_model(self) -> str:
        if self.provider == "local":
            return "local-ngram-512"
        return self.gemini_embedding_model if self.provider == "gemini" else self.openai_embedding_model

    @property
    def active_chat_model(self) -> str:
        if self.provider == "local":
            return "offline-extractive"
        return self.gemini_chat_model if self.provider == "gemini" else self.openai_chat_model

    def get_user_notes_dir(self, user_id: int) -> Path:
        p = self.users_notes_dir / f"user_{user_id}"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def mask_key(self, key: str) -> str:
        if not key:
            return ""
        if len(key) <= 8:
            return "*" * len(key)
        return f"{key[:4]}...{key[-4:]}"

    def persist_env(self) -> None:
        if not ENV_PATH.exists():
            ENV_PATH.write_text("", encoding="utf-8")
        env_file = str(ENV_PATH)
        set_key(env_file, "AI_PROVIDER", self.provider)
        set_key(env_file, "GEMINI_API_KEY", self.gemini_api_key)
        set_key(env_file, "GEMINI_CHAT_MODEL", self.gemini_chat_model)
        set_key(env_file, "GEMINI_EMBEDDING_MODEL", self.gemini_embedding_model)
        set_key(env_file, "OPENAI_API_KEY", self.openai_api_key)
        set_key(env_file, "OPENAI_CHAT_MODEL", self.openai_chat_model)
        set_key(env_file, "OPENAI_EMBEDDING_MODEL", self.openai_embedding_model)


settings = AppConfig()
