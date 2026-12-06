import re
from pathlib import Path
from typing import Dict, List, Tuple
from datetime import datetime, timezone

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from .config import settings

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}

_text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n\n", "\n", ". ", " ", ""],
)


def sanitize_filename(filename: str) -> str:
    """Return safe base filename and reject traversal attempts."""
    name = Path(filename).name
    if not name or name in {".", ".."} or name != filename.replace("\\", "/").split("/")[-1]:
        raise ValueError("Geçersiz dosya adı.")
    ext = Path(name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Desteklenmeyen dosya türü: {ext}. Yalnızca .txt, .md, .pdf desteklenir.")
    return name


def get_safe_note_path(filename: str) -> Path:
    safe_name = sanitize_filename(filename)
    target = (settings.notes_dir / safe_name).resolve()
    notes_root = settings.notes_dir.resolve()
    if target.parent != notes_root:
        raise ValueError("Geçersiz dosya yolu.")
    return target


def list_note_files() -> List[Dict]:
    notes_dir = settings.notes_dir
    files: List[Dict] = []
    if not notes_dir.exists():
        return files

    for item in sorted(notes_dir.iterdir(), key=lambda p: p.name.lower()):
        if item.is_file() and item.suffix.lower() in SUPPORTED_EXTENSIONS:
            stat = item.stat()
            modified_iso = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()
            files.append(
                {
                    "filename": item.name,
                    "extension": item.suffix.lower(),
                    "size_bytes": stat.st_size,
                    "modified_at": modified_iso,
                    "path": item,
                }
            )
    return files


def extract_pdf_pages(file_path: Path) -> List[Tuple[str, str]]:
    """Return list of (section_label, text) per PDF page."""
    reader = PdfReader(str(file_path))
    pages: List[Tuple[str, str]] = []
    for idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append((f"Sayfa {idx}", text))
    return pages


def _split_text_by_headings(raw_text: str) -> List[Tuple[str, str]]:
    """Group markdown or plain-text notes into sections by headings / BÖLÜM markers."""
    lines = raw_text.splitlines()
    sections: List[Tuple[str, List[str]]] = []
    current_heading = "Genel Bakış"
    current_lines: List[str] = []

    heading_pattern = re.compile(r"^(#{1,4}\s+.+|BÖLÜM\s+\d+[:\s-].*|CHAPTER\s+\d+[:\s-].*)$", re.IGNORECASE)

    for line in lines:
        stripped = line.strip()
        if heading_pattern.match(stripped):
            if current_lines and "\n".join(current_lines).strip():
                sections.append((current_heading, current_lines))
            clean_heading = re.sub(r"^#{1,4}\s+", "", stripped).strip()
            current_heading = clean_heading[:100]
            current_lines = [line]
        else:
            current_lines.append(line)

    if current_lines and "\n".join(current_lines).strip():
        sections.append((current_heading, current_lines))

    if not sections and raw_text.strip():
        return [("Genel Bakış", raw_text.strip())]

    return [(heading, "\n".join(body).strip()) for heading, body in sections if "\n".join(body).strip()]


def read_note_full_text(filename: str) -> str:
    file_path = get_safe_note_path(filename)
    if not file_path.exists():
        raise FileNotFoundError(f"Dosya bulunamadı: {filename}")

    ext = file_path.suffix.lower()
    if ext == ".pdf":
        pages = extract_pdf_pages(file_path)
        return "\n\n".join(f"--- {label} ---\n{txt}" for label, txt in pages)

    return file_path.read_text(encoding="utf-8", errors="replace")


def load_and_chunk_file(filename: str) -> List[Document]:
    """Load a single note file and split into LangChain Documents with rich metadata."""
    file_path = get_safe_note_path(filename)
    if not file_path.exists():
        raise FileNotFoundError(f"Dosya bulunamadı: {filename}")

    ext = file_path.suffix.lower()
    if ext == ".pdf":
        raw_sections = extract_pdf_pages(file_path)
    else:
        raw_text = file_path.read_text(encoding="utf-8", errors="replace").strip()
        raw_sections = _split_text_by_headings(raw_text) if raw_text else []

    chunks: List[Document] = []
    chunk_counter = 0

    for section_label, section_text in raw_sections:
        split_texts = _text_splitter.split_text(section_text)
        for text in split_texts:
            cleaned = text.strip()
            if not cleaned:
                continue
            chunk_counter += 1
            chunks.append(
                Document(
                    page_content=cleaned,
                    metadata={
                        "source": file_path.name,
                        "extension": ext,
                        "section": section_label,
                        "chunk_index": chunk_counter,
                    },
                )
            )

    return chunks
