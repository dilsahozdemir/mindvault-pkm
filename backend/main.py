import shutil
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .auth import (
    _extract_token_from_request,
    authenticate_user,
    bootstrap_admin_from_env,
    can_first_user_claim_admin,
    create_access_token,
    decode_access_token,
    get_current_user,
    register_new_user,
    require_admin,
    restore_user_documents_from_db,
)
from .config import PROJECT_ROOT, settings
from .database import (
    count_users,
    delete_document_record,
    delete_user_by_id,
    get_user_by_id,
    has_admin,
    list_all_documents_admin,
    list_all_users_with_stats,
    list_recent_logs,
    log_activity,
    update_user_ai_prefs,
    upsert_document_record,
)
from .document_processor import (
    get_safe_note_path,
    list_note_files,
    read_note_full_text,
    sanitize_filename,
)
from .models import (
    AuthResponse,
    AuthStatusResponse,
    ChatRequest,
    ChatResponse,
    FlashcardRequest,
    FlashcardResponse,
    IndexResponse,
    LoginRequest,
    NoteFileInfo,
    NotePreviewResponse,
    QuizRequest,
    QuizResponse,
    RegisterRequest,
    SettingsResponse,
    SettingsUpdateRequest,
    SummaryRequest,
    SummaryResponse,
    UserPublicInfo,
)
from .rag_engine import (
    ApiKeyMissingError,
    answer_question,
    delete_file_from_index,
    delete_user_collections,
    generate_flashcards,
    generate_quiz,
    generate_summary,
    get_indexed_file_counts,
    index_single_file,
    reindex_all_notes,
    resolve_user_ai_config,
)

FRONTEND_DIR = PROJECT_ROOT / "frontend"


@asynccontextmanager
async def lifespan(_: FastAPI):
    bootstrap_admin_from_env()
    yield


app = FastAPI(
    title="MindVault PKM — Yapay Zeka Destekli Kişisel Not Asistanı",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(ApiKeyMissingError)
async def api_key_missing_handler(_, exc: ApiKeyMissingError):
    return JSONResponse(
        status_code=400,
        content={"error": "API_KEY_MISSING", "detail": str(exc)},
    )


def _handle_ai_error(exc: Exception) -> HTTPException:
    if isinstance(exc, ApiKeyMissingError):
        raise exc
    if isinstance(exc, FileNotFoundError):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, ValueError):
        return HTTPException(status_code=400, detail=str(exc))
    return HTTPException(status_code=500, detail=f"İşlem sırasında hata oluştu: {exc}")


def _to_public_user(user: Dict[str, Any]) -> UserPublicInfo:
    return UserPublicInfo(
        id=int(user["id"]),
        username=str(user["username"]),
        full_name=str(user.get("full_name") or user["username"]),
        role="admin" if user.get("role") == "admin" else "user",
        created_at=str(user["created_at"]),
        last_login_at=user.get("last_login_at"),
    )


def _set_auth_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key="mindvault_token",
        value=token,
        httponly=True,
        samesite="lax",
        max_age=60 * 60 * 24 * 14,
    )


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "provider": settings.provider,
        "configured": settings.is_configured,
        "users_count": count_users(),
    }


# ---------------- Authentication Endpoints ----------------

@app.get("/api/auth/status", response_model=AuthStatusResponse)
def auth_status(request: Request):
    bootstrap_admin_from_env()
    token = _extract_token_from_request(request)
    current_user = None
    if token:
        payload = decode_access_token(token)
        if payload:
            u = get_user_by_id(int(payload["uid"]))
            if u:
                current_user = _to_public_user(u)

    return AuthStatusResponse(
        has_users=count_users() > 0,
        has_admin=has_admin(),
        allow_first_admin=can_first_user_claim_admin(),
        authenticated=current_user is not None,
        user=current_user,
    )


@app.post("/api/auth/register", response_model=AuthResponse)
def register(payload: RegisterRequest, response: Response):
    try:
        user = register_new_user(
            username=payload.username,
            password=payload.password,
            full_name=payload.full_name or "",
        )
        token = create_access_token(user)
        _set_auth_cookie(response, token)
        return AuthResponse(access_token=token, user=_to_public_user(user))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/auth/login", response_model=AuthResponse)
def login(payload: LoginRequest, response: Response):
    user = authenticate_user(payload.username, payload.password)
    token = create_access_token(user)
    _set_auth_cookie(response, token)
    return AuthResponse(access_token=token, user=_to_public_user(user))


@app.post("/api/auth/logout")
def logout(response: Response):
    response.delete_cookie("mindvault_token")
    return {"status": "ok"}


# ---------------- User Settings ----------------

@app.get("/api/settings", response_model=SettingsResponse)
def get_settings(user: Dict[str, Any] = Depends(get_current_user)):
    cfg = resolve_user_ai_config(user)
    return SettingsResponse(
        provider=cfg["provider"],  # type: ignore[arg-type]
        gemini_api_key_set=bool(cfg["gemini_api_key"]),
        gemini_api_key_masked=settings.mask_key(cfg["gemini_api_key"]),
        gemini_chat_model=settings.gemini_chat_model,
        gemini_embedding_model=settings.gemini_embedding_model,
        openai_api_key_set=bool(cfg["openai_api_key"]),
        openai_api_key_masked=settings.mask_key(cfg["openai_api_key"]),
        openai_chat_model=settings.openai_chat_model,
        openai_embedding_model=settings.openai_embedding_model,
        active_key_configured=bool(cfg["active_key"]),
    )


@app.post("/api/settings", response_model=SettingsResponse)
def update_settings(payload: SettingsUpdateRequest, user: Dict[str, Any] = Depends(get_current_user)):
    user_id = int(user["id"])
    is_admin = user.get("role") == "admin"

    g_key = payload.gemini_api_key.strip() if payload.gemini_api_key is not None else None
    o_key = payload.openai_api_key.strip() if payload.openai_api_key is not None else None

    update_user_ai_prefs(
        user_id=user_id,
        preferred_provider=payload.provider,
        gemini_api_key=g_key,
        openai_api_key=o_key,
    )

    if is_admin:
        settings.provider = payload.provider
        if g_key is not None:
            settings.gemini_api_key = g_key
        if payload.gemini_chat_model:
            settings.gemini_chat_model = payload.gemini_chat_model.strip()
        if payload.gemini_embedding_model:
            settings.gemini_embedding_model = payload.gemini_embedding_model.strip()
        if o_key is not None:
            settings.openai_api_key = o_key
        if payload.openai_chat_model:
            settings.openai_chat_model = payload.openai_chat_model.strip()
        if payload.openai_embedding_model:
            settings.openai_embedding_model = payload.openai_embedding_model.strip()
        if payload.persist_to_env:
            settings.persist_env()

    refreshed = get_user_by_id(user_id) or user
    return get_settings(refreshed)


# ---------------- User-Isolated File Management & Indexing ----------------

@app.get("/api/files", response_model=List[NoteFileInfo])
def get_files(user: Dict[str, Any] = Depends(get_current_user)):
    user_id = int(user["id"])
    raw_files = list_note_files(user_id)
    counts = get_indexed_file_counts(user_id, user)
    result: List[NoteFileInfo] = []
    for f in raw_files:
        fname = f["filename"]
        c_count = counts.get(fname, 0)
        upsert_document_record(
            user_id=user_id,
            filename=fname,
            extension=f["extension"],
            size_bytes=f["size_bytes"],
            chunk_count=c_count,
            indexed=c_count > 0,
        )
        result.append(
            NoteFileInfo(
                filename=fname,
                extension=f["extension"],
                size_bytes=f["size_bytes"],
                modified_at=f["modified_at"],
                indexed=c_count > 0,
                chunk_count=c_count,
            )
        )
    return result


@app.get("/api/files/{filename}/content", response_model=NotePreviewResponse)
def get_file_content(filename: str, user: Dict[str, Any] = Depends(get_current_user)):
    user_id = int(user["id"])
    try:
        file_path = get_safe_note_path(filename, user_id)
        if not file_path.exists():
            raise HTTPException(status_code=404, detail=f"Dosya bulunamadı: {filename}")
        content = read_note_full_text(filename, user_id)
        counts = get_indexed_file_counts(user_id, user)
        c_count = counts.get(file_path.name, 0)
        return NotePreviewResponse(
            filename=file_path.name,
            extension=file_path.suffix.lower(),
            content=content,
            size_bytes=file_path.stat().st_size,
            char_count=len(content),
            indexed=c_count > 0,
            chunk_count=c_count,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise _handle_ai_error(exc)


@app.post("/api/files/upload")
async def upload_files(
    files: List[UploadFile] = File(...),
    user: Dict[str, Any] = Depends(get_current_user),
):
    user_id = int(user["id"])
    cfg = resolve_user_ai_config(user)
    saved_files: List[str] = []
    indexed_chunks = 0
    indexing_warnings: List[str] = []

    for upload in files:
        if not upload.filename:
            continue
        try:
            safe_name = sanitize_filename(upload.filename)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        target_path = get_safe_note_path(safe_name, user_id)
        data = await upload.read()
        target_path.write_bytes(data)
        saved_files.append(safe_name)
        upsert_document_record(
            user_id=user_id,
            filename=safe_name,
            extension=target_path.suffix.lower(),
            size_bytes=len(data),
            chunk_count=0,
            indexed=False,
            file_data=data,
        )

    if not saved_files:
        raise HTTPException(status_code=400, detail="Yüklenecek geçerli bir dosya bulunamadı.")

    log_activity(user_id, user["username"], "upload", f"Yüklenen dosyalar: {', '.join(saved_files)}")

    if cfg["provider"] == "local" or bool(cfg["active_key"]):
        for fname in saved_files:
            try:
                res = index_single_file(fname, user_id, user)
                indexed_chunks += res.total_chunks
                if res.skipped_files:
                    indexing_warnings.append(res.message)
            except Exception as exc:
                indexing_warnings.append(f"{fname}: {exc}")
        return {
            "status": "ok",
            "saved_files": saved_files,
            "indexed": True,
            "total_chunks": indexed_chunks,
            "warnings": indexing_warnings,
            "message": f"{len(saved_files)} dosya yüklendi ve {indexed_chunks} parça olarak indekslendi.",
        }

    return {
        "status": "saved_unindexed",
        "saved_files": saved_files,
        "indexed": False,
        "total_chunks": 0,
        "warnings": ["API anahtarı henüz girilmediği için dosyalar kaydedildi ancak vektör indeksleme yapılmadı."],
        "message": f"{len(saved_files)} dosya hesabınıza kaydedildi. İndekslemek için Ayarlar'dan anahtar girin veya Anahtarsız modu seçin.",
    }


@app.delete("/api/files/{filename}")
def delete_file(filename: str, user: Dict[str, Any] = Depends(get_current_user)):
    user_id = int(user["id"])
    try:
        target_path = get_safe_note_path(filename, user_id)
        if not target_path.exists():
            raise HTTPException(status_code=404, detail=f"Dosya bulunamadı: {filename}")
        target_path.unlink()
        delete_file_from_index(target_path.name, user_id)
        delete_document_record(user_id, target_path.name)
        log_activity(user_id, user["username"], "delete", f"Dosya silindi: {target_path.name}")
        return {"status": "ok", "message": f"'{target_path.name}' silindi ve vektör indeksinizden kaldırıldı."}
    except HTTPException:
        raise
    except Exception as exc:
        raise _handle_ai_error(exc)


@app.post("/api/index", response_model=IndexResponse)
def run_index(
    filename: Optional[str] = Query(default=None),
    user: Dict[str, Any] = Depends(get_current_user),
):
    user_id = int(user["id"])
    try:
        if filename:
            res = index_single_file(filename, user_id, user)
            log_activity(user_id, user["username"], "index", f"{filename} ({res.total_chunks} parça)")
            return res
        res = reindex_all_notes(user_id, user, clear_existing=True)
        log_activity(user_id, user["username"], "index", f"Tüm notlar ({res.total_chunks} parça)")
        return res
    except ApiKeyMissingError:
        raise
    except Exception as exc:
        raise _handle_ai_error(exc)


# ---------------- User-Isolated Generative AI Study Endpoints ----------------

@app.post("/api/chat", response_model=ChatResponse)
def rag_chat(payload: ChatRequest, user: Dict[str, Any] = Depends(get_current_user)):
    user_id = int(user["id"])
    try:
        res = answer_question(
            question=payload.question,
            user_id=user_id,
            user=user,
            filename=payload.filename,
            history=payload.history,
        )
        log_activity(user_id, user["username"], "chat", payload.question[:120])
        return res
    except ApiKeyMissingError:
        raise
    except Exception as exc:
        raise _handle_ai_error(exc)


@app.post("/api/summary", response_model=SummaryResponse)
def create_summary(payload: SummaryRequest, user: Dict[str, Any] = Depends(get_current_user)):
    user_id = int(user["id"])
    try:
        res = generate_summary(user_id=user_id, user=user, filename=payload.filename)
        log_activity(user_id, user["username"], "summary", f"Kapsam: {res.scope}")
        return res
    except ApiKeyMissingError:
        raise
    except Exception as exc:
        raise _handle_ai_error(exc)


@app.post("/api/flashcards", response_model=FlashcardResponse)
def create_flashcards(payload: FlashcardRequest, user: Dict[str, Any] = Depends(get_current_user)):
    user_id = int(user["id"])
    try:
        res = generate_flashcards(user_id=user_id, user=user, filename=payload.filename, count=payload.count)
        log_activity(user_id, user["username"], "flashcards", f"{len(res.cards)} kart ({res.scope})")
        return res
    except ApiKeyMissingError:
        raise
    except Exception as exc:
        raise _handle_ai_error(exc)


@app.post("/api/quiz", response_model=QuizResponse)
def create_quiz(payload: QuizRequest, user: Dict[str, Any] = Depends(get_current_user)):
    user_id = int(user["id"])
    try:
        res = generate_quiz(user_id=user_id, user=user, filename=payload.filename, count=payload.count)
        log_activity(user_id, user["username"], "quiz", f"{len(res.questions)} soru ({res.scope})")
        return res
    except ApiKeyMissingError:
        raise
    except Exception as exc:
        raise _handle_ai_error(exc)


# ---------------- Admin Data Structure & Audit Endpoints ----------------

@app.get("/api/admin/overview")
def admin_overview(admin: Dict[str, Any] = Depends(require_admin)):
    users = list_all_users_with_stats()
    documents = list_all_documents_admin()
    logs = list_recent_logs(100)
    return {
        "admin_username": admin["username"],
        "stats": {
            "total_users": len(users),
            "total_documents": len(documents),
            "total_chunks": sum(int(d.get("chunk_count") or 0) for d in documents),
            "total_bytes": sum(int(d.get("size_bytes") or 0) for d in documents),
        },
        "users": users,
        "documents": documents,
        "logs": logs,
    }


@app.get("/api/admin/users/{target_user_id}/files/{filename}/content", response_model=NotePreviewResponse)
def admin_preview_user_file(
    target_user_id: int,
    filename: str,
    _: Dict[str, Any] = Depends(require_admin),
):
    target_user = get_user_by_id(target_user_id)
    if not target_user:
        raise HTTPException(status_code=404, detail="Kullanıcı bulunamadı.")
    restore_user_documents_from_db(target_user_id)
    try:
        file_path = get_safe_note_path(filename, target_user_id)
        if not file_path.exists():
            raise HTTPException(status_code=404, detail=f"Dosya bulunamadı: {filename}")
        content = read_note_full_text(filename, target_user_id)
        counts = get_indexed_file_counts(target_user_id, target_user)
        c_count = counts.get(file_path.name, 0)
        return NotePreviewResponse(
            filename=file_path.name,
            extension=file_path.suffix.lower(),
            content=content,
            size_bytes=file_path.stat().st_size,
            char_count=len(content),
            indexed=c_count > 0,
            chunk_count=c_count,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise _handle_ai_error(exc)


@app.delete("/api/admin/users/{target_user_id}/files/{filename}")
def admin_delete_user_file(
    target_user_id: int,
    filename: str,
    admin: Dict[str, Any] = Depends(require_admin),
):
    target_user = get_user_by_id(target_user_id)
    if not target_user:
        raise HTTPException(status_code=404, detail="Kullanıcı bulunamadı.")
    restore_user_documents_from_db(target_user_id)
    target_path = get_safe_note_path(filename, target_user_id)
    if target_path.exists():
        target_path.unlink()
    delete_file_from_index(target_path.name, target_user_id)
    delete_document_record(target_user_id, target_path.name)
    log_activity(
        int(admin["id"]),
        admin["username"],
        "admin_delete_file",
        f"{target_user['username']} kullanıcısının '{target_path.name}' dosyasını sildi.",
    )
    return {"status": "ok", "message": "Dosya yönetici tarafından silindi."}


@app.delete("/api/admin/users/{target_user_id}")
def admin_delete_user(target_user_id: int, admin: Dict[str, Any] = Depends(require_admin)):
    if int(admin["id"]) == target_user_id:
        raise HTTPException(status_code=400, detail="Kendi yönetici hesabınızı silemezsiniz.")
    target_user = get_user_by_id(target_user_id)
    if not target_user:
        raise HTTPException(status_code=404, detail="Kullanıcı bulunamadı.")
    restore_user_documents_from_db(target_user_id)
    user_dir = settings.get_user_notes_dir(target_user_id)
    if user_dir.exists():
        shutil.rmtree(user_dir, ignore_errors=True)
    delete_user_collections(target_user_id)
    delete_user_by_id(target_user_id)
    log_activity(
        int(admin["id"]),
        admin["username"],
        "admin_delete_user",
        f"'{target_user['username']}' kullanıcısı ve tüm verileri silindi.",
    )
    return {"status": "ok", "message": f"'{target_user['username']}' hesabı ve tüm verileri silindi."}


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_index():
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        return JSONResponse(status_code=404, content={"detail": "Frontend dosyaları bulunamadı."})
    return FileResponse(str(index_file))
