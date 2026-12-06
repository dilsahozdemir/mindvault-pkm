from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import PROJECT_ROOT, settings
from .document_processor import (
    get_safe_note_path,
    list_note_files,
    read_note_full_text,
    sanitize_filename,
)
from .models import (
    ChatRequest,
    ChatResponse,
    FlashcardRequest,
    FlashcardResponse,
    IndexResponse,
    NoteFileInfo,
    NotePreviewResponse,
    QuizRequest,
    QuizResponse,
    SettingsResponse,
    SettingsUpdateRequest,
    SummaryRequest,
    SummaryResponse,
)
from .rag_engine import (
    ApiKeyMissingError,
    answer_question,
    delete_file_from_index,
    generate_flashcards,
    generate_quiz,
    generate_summary,
    get_indexed_file_counts,
    index_single_file,
    reindex_all_notes,
)

FRONTEND_DIR = PROJECT_ROOT / "frontend"

app = FastAPI(
    title="MindVault PKM — Yapay Zeka Destekli Kişisel Not Asistanı",
    version="1.0.0",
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


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "provider": settings.provider,
        "configured": settings.is_configured,
        "notes_dir": str(settings.notes_dir),
        "chroma_dir": str(settings.chroma_dir),
    }


@app.get("/api/settings", response_model=SettingsResponse)
def get_settings():
    return SettingsResponse(
        provider=settings.provider,
        gemini_api_key_set=bool(settings.gemini_api_key),
        gemini_api_key_masked=settings.mask_key(settings.gemini_api_key),
        gemini_chat_model=settings.gemini_chat_model,
        gemini_embedding_model=settings.gemini_embedding_model,
        openai_api_key_set=bool(settings.openai_api_key),
        openai_api_key_masked=settings.mask_key(settings.openai_api_key),
        openai_chat_model=settings.openai_chat_model,
        openai_embedding_model=settings.openai_embedding_model,
        active_key_configured=settings.is_configured,
    )


@app.post("/api/settings", response_model=SettingsResponse)
def update_settings(payload: SettingsUpdateRequest):
    settings.provider = payload.provider

    if payload.gemini_api_key is not None:
        settings.gemini_api_key = payload.gemini_api_key.strip()
    if payload.gemini_chat_model:
        settings.gemini_chat_model = payload.gemini_chat_model.strip()
    if payload.gemini_embedding_model:
        settings.gemini_embedding_model = payload.gemini_embedding_model.strip()

    if payload.openai_api_key is not None:
        settings.openai_api_key = payload.openai_api_key.strip()
    if payload.openai_chat_model:
        settings.openai_chat_model = payload.openai_chat_model.strip()
    if payload.openai_embedding_model:
        settings.openai_embedding_model = payload.openai_embedding_model.strip()

    if payload.persist_to_env:
        settings.persist_env()

    return get_settings()


@app.get("/api/files", response_model=List[NoteFileInfo])
def get_files():
    raw_files = list_note_files()
    counts = get_indexed_file_counts()
    result: List[NoteFileInfo] = []
    for f in raw_files:
        fname = f["filename"]
        c_count = counts.get(fname, 0)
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
def get_file_content(filename: str):
    try:
        file_path = get_safe_note_path(filename)
        if not file_path.exists():
            raise HTTPException(status_code=404, detail=f"Dosya bulunamadı: {filename}")
        content = read_note_full_text(filename)
        counts = get_indexed_file_counts()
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
async def upload_files(files: List[UploadFile] = File(...)):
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

        target_path = get_safe_note_path(safe_name)
        data = await upload.read()
        target_path.write_bytes(data)
        saved_files.append(safe_name)

    if not saved_files:
        raise HTTPException(status_code=400, detail="Yüklenecek geçerli bir dosya bulunamadı.")

    if settings.is_configured:
        for fname in saved_files:
            try:
                res = index_single_file(fname)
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
        "message": f"{len(saved_files)} dosya kaydedildi. İndekslemek için Ayarlar'dan API anahtarı girin.",
    }


@app.delete("/api/files/{filename}")
def delete_file(filename: str):
    try:
        target_path = get_safe_note_path(filename)
        if not target_path.exists():
            raise HTTPException(status_code=404, detail=f"Dosya bulunamadı: {filename}")
        target_path.unlink()
        delete_file_from_index(target_path.name)
        return {"status": "ok", "message": f"'{target_path.name}' silindi ve vektör indeksinden kaldırıldı."}
    except HTTPException:
        raise
    except Exception as exc:
        raise _handle_ai_error(exc)


@app.post("/api/index", response_model=IndexResponse)
def run_index(filename: Optional[str] = Query(default=None)):
    try:
        if filename:
            return index_single_file(filename)
        return reindex_all_notes(clear_existing=True)
    except ApiKeyMissingError:
        raise
    except Exception as exc:
        raise _handle_ai_error(exc)


@app.post("/api/chat", response_model=ChatResponse)
def rag_chat(payload: ChatRequest):
    try:
        return answer_question(
            question=payload.question,
            filename=payload.filename,
            history=payload.history,
        )
    except ApiKeyMissingError:
        raise
    except Exception as exc:
        raise _handle_ai_error(exc)


@app.post("/api/summary", response_model=SummaryResponse)
def create_summary(payload: SummaryRequest):
    try:
        return generate_summary(filename=payload.filename)
    except ApiKeyMissingError:
        raise
    except Exception as exc:
        raise _handle_ai_error(exc)


@app.post("/api/flashcards", response_model=FlashcardResponse)
def create_flashcards(payload: FlashcardRequest):
    try:
        return generate_flashcards(filename=payload.filename, count=payload.count)
    except ApiKeyMissingError:
        raise
    except Exception as exc:
        raise _handle_ai_error(exc)


@app.post("/api/quiz", response_model=QuizResponse)
def create_quiz(payload: QuizRequest):
    try:
        return generate_quiz(filename=payload.filename, count=payload.count)
    except ApiKeyMissingError:
        raise
    except Exception as exc:
        raise _handle_ai_error(exc)


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_index():
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        return JSONResponse(status_code=404, content={"detail": "Frontend dosyaları bulunamadı."})
    return FileResponse(str(index_file))
