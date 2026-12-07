import base64
import hashlib
import hmac
import json
import secrets
import shutil
import time
from typing import Any, Dict, Optional

from fastapi import Depends, HTTPException, Request, status

from .config import settings
from .database import (
    count_users,
    create_user,
    get_system_kv,
    get_user_by_id,
    get_user_by_username,
    has_admin,
    init_db,
    list_user_documents_with_blobs,
    log_activity,
    set_system_kv,
    touch_last_login,
    update_user_admin_credentials,
    upsert_document_record,
)

TOKEN_TTL_SECONDS = 60 * 60 * 24 * 14  # 14 days
TEMPLATE_SAMPLE_FILES = ("yapay_zeka_temelleri.md", "isletim_sistemleri.txt")


def _get_signing_secret() -> bytes:
    if settings.app_secret_key:
        return settings.app_secret_key.encode("utf-8")
    stored = get_system_kv("signing_secret")
    if stored:
        return stored.encode("utf-8")
    new_secret = secrets.token_hex(32)
    set_system_kv("signing_secret", new_secret)
    return new_secret.encode("utf-8")


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)
    return f"{base64.b64encode(salt).decode()}${base64.b64encode(dk).decode()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt_b64, dk_b64 = stored_hash.split("$", 1)
        salt = base64.b64decode(salt_b64)
        expected = base64.b64decode(dk_b64)
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def create_access_token(user: Dict[str, Any]) -> str:
    payload = {
        "uid": int(user["id"]),
        "username": str(user["username"]),
        "role": str(user["role"]),
        "exp": int(time.time()) + TOKEN_TTL_SECONDS,
    }
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    b64 = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    sig = hmac.new(_get_signing_secret(), b64.encode("ascii"), hashlib.sha256).digest()
    sig_b64 = base64.urlsafe_b64encode(sig).decode("ascii").rstrip("=")
    return f"{b64}.{sig_b64}"


def decode_access_token(token: str) -> Optional[Dict[str, Any]]:
    try:
        b64, sig_b64 = token.split(".", 1)
        expected_sig = hmac.new(_get_signing_secret(), b64.encode("ascii"), hashlib.sha256).digest()
        expected_b64 = base64.urlsafe_b64encode(expected_sig).decode("ascii").rstrip("=")
        if not hmac.compare_digest(sig_b64, expected_b64):
            return None
        padded = b64 + "=" * (-len(b64) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded).decode("utf-8"))
        if int(payload.get("exp", 0)) < int(time.time()):
            return None
        return payload
    except Exception:
        return None


def seed_sample_notes_for_user(user_id: int) -> None:
    """Copy starter sample notes into a new user's isolated folder and register in DB."""
    user_dir = settings.get_user_notes_dir(user_id)
    for fname in TEMPLATE_SAMPLE_FILES:
        src = settings.notes_dir / fname
        dst = user_dir / fname
        if src.is_file() and not dst.exists():
            shutil.copy2(src, dst)
            raw_bytes = dst.read_bytes()
            upsert_document_record(
                user_id=user_id,
                filename=dst.name,
                extension=dst.suffix.lower(),
                size_bytes=len(raw_bytes),
                chunk_count=0,
                indexed=False,
                file_data=raw_bytes,
            )


def restore_user_documents_from_db(user_id: int) -> None:
    """Materialize any user documents persisted in DB back to local disk after container restarts."""
    user_dir = settings.get_user_notes_dir(user_id)
    rows = list_user_documents_with_blobs(user_id)
    for row in rows:
        fname = str(row["filename"])
        blob = row.get("file_data")
        target = user_dir / fname
        if blob and not target.exists():
            target.write_bytes(bytes(blob))


def bootstrap_admin_from_env() -> None:
    init_db()
    if settings.admin_username and settings.admin_password:
        existing = get_user_by_username(settings.admin_username)
        if not existing:
            admin = create_user(
                username=settings.admin_username,
                full_name="Sistem Yöneticisi",
                password_hash=hash_password(settings.admin_password),
                role="admin",
            )
            seed_sample_notes_for_user(int(admin["id"]))
            log_activity(int(admin["id"]), admin["username"], "bootstrap", "Yönetici hesabı ortam değişkenlerinden oluşturuldu.")
        else:
            update_user_admin_credentials(int(existing["id"]), hash_password(settings.admin_password))


def can_first_user_claim_admin() -> bool:
    """Never auto-promote random public visitors to Admin on Render or when ADMIN_USERNAME is configured."""
    if settings.admin_username:
        return False
    if settings.is_render:
        return False
    return count_users() == 0 or not has_admin()


def register_new_user(username: str, password: str, full_name: str = "") -> Dict[str, Any]:
    clean_username = username.strip()
    if len(clean_username) < 3 or len(clean_username) > 32:
        raise ValueError("Kullanıcı adı 3 ile 32 karakter arasında olmalıdır.")
    if not all(c.isalnum() or c in {"_", "-", "."} for c in clean_username):
        raise ValueError("Kullanıcı adı yalnızca harf, rakam, '.', '_' ve '-' içerebilir.")
    if len(password) < 4:
        raise ValueError("Şifre en az 4 karakter olmalıdır.")
    if get_user_by_username(clean_username):
        raise ValueError("Bu kullanıcı adı zaten kayıtlı.")

    role = "admin" if can_first_user_claim_admin() else "user"
    user = create_user(
        username=clean_username,
        full_name=full_name.strip() or clean_username,
        password_hash=hash_password(password),
        role=role,
    )
    seed_sample_notes_for_user(int(user["id"]))
    log_activity(int(user["id"]), user["username"], "register", f"Yeni {role} hesabı oluşturuldu.")
    return user


def authenticate_user(username: str, password: str) -> Dict[str, Any]:
    user = get_user_by_username(username)
    if not user or not verify_password(password, user["password_hash"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Kullanıcı adı veya şifre hatalı.",
        )
    touch_last_login(int(user["id"]))
    restore_user_documents_from_db(int(user["id"]))
    log_activity(int(user["id"]), user["username"], "login", "Kullanıcı giriş yaptı.")
    return get_user_by_id(int(user["id"])) or user


def _extract_token_from_request(request: Request) -> Optional[str]:
    auth_header = request.headers.get("Authorization", "")
    if auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    cookie_token = request.cookies.get("mindvault_token")
    if cookie_token:
        return cookie_token.strip()
    return None


def get_current_user(request: Request) -> Dict[str, Any]:
    token = _extract_token_from_request(request)
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Devam etmek için lütfen giriş yapın.",
        )
    payload = decode_access_token(token)
    if not payload:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Oturumunuz geçersiz veya süresi dolmuş. Lütfen tekrar giriş yapın.",
        )
    user = get_user_by_id(int(payload["uid"]))
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Kullanıcı hesabı bulunamadı.",
        )
    restore_user_documents_from_db(int(user["id"]))
    return user


def require_admin(user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
    if user.get("role") != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Bu işlem yalnızca sistem yöneticisi (Admin) tarafından yapılabilir.",
        )
    return user
