import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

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

_BULLET_GLYPH_RE = re.compile(r"[\uf06e\uf034\uf0a7\uf0d8\uf0fc\uf0b7\u2022\u25aa\u25cf•▪]+")


def sanitize_filename(filename: str) -> str:
    """Return safe base filename and reject traversal attempts."""
    name = Path(filename).name
    if not name or name in {".", ".."} or name != filename.replace("\\", "/").split("/")[-1]:
        raise ValueError("Geçersiz dosya adı.")
    ext = Path(name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Desteklenmeyen dosya türü: {ext}. Yalnızca .txt, .md, .pdf desteklenir.")
    return name


def get_safe_note_path(filename: str, user_id: int) -> Path:
    safe_name = sanitize_filename(filename)
    user_dir = settings.get_user_notes_dir(user_id).resolve()
    target = (user_dir / safe_name).resolve()
    if target.parent != user_dir:
        raise ValueError("Geçersiz dosya yolu.")
    return target


def list_note_files(user_id: int) -> List[Dict]:
    notes_dir = settings.get_user_notes_dir(user_id)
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


def _normalize_line_for_boilerplate(line: str) -> str:
    # Strip slide numbers like "4.12 " or page numbers so repeating headers/footers match across pages
    cleaned = re.sub(r"^\d+(\.\d+)?\s+", "", line.strip())
    return re.sub(r"\s+", " ", cleaned).strip()


def _clean_pdf_line(line: str) -> str:
    cleaned = _BULLET_GLYPH_RE.sub("- ", line)
    cleaned = re.sub(r"^\s*-\s*-\s*", "- ", cleaned)
    return re.sub(r"[ \t]+", " ", cleaned).strip()


def extract_pdf_pages(file_path: Path) -> List[Tuple[str, str]]:
    """Return list of (section_label, cleaned_text) per PDF page, stripping repeating header/footer noise."""
    reader = PdfReader(str(file_path))
    raw_pages: List[Tuple[int, List[str]]] = []
    line_freq: Counter = Counter()

    for idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        lines = [_clean_pdf_line(ln) for ln in text.splitlines() if _clean_pdf_line(ln)]
        if not lines:
            continue
        raw_pages.append((idx, lines))
        seen_on_page = set()
        for ln in lines[:2] + lines[-2:]:
            norm = _normalize_line_for_boilerplate(ln)
            if len(norm) >= 12:
                seen_on_page.add(norm)
        for norm in seen_on_page:
            line_freq[norm] += 1

    page_count = len(raw_pages)
    boilerplate = {
        norm for norm, cnt in line_freq.items()
        if page_count >= 4 and cnt >= max(3, int(page_count * 0.4))
    }

    pages: List[Tuple[str, str]] = []
    for page_num, lines in raw_pages:
        filtered = [ln for ln in lines if _normalize_line_for_boilerplate(ln) not in boilerplate]
        if not filtered:
            filtered = lines

        # Merge wrapped continuation lines onto bullet items for cleaner comprehension
        merged: List[str] = []
        for ln in filtered:
            if (
                merged
                and not ln.startswith("- ")
                and merged[-1].startswith("- ")
                and not re.match(r"^(Bölüm|Chapter|\d+\.)", ln, re.IGNORECASE)
                and len(merged[-1]) < 220
            ):
                merged[-1] = f"{merged[-1]} {ln}"
            else:
                merged.append(ln)

        # First non-bullet, non-code short line is typically the slide title
        title_hint = ""
        for ln in merged[:2]:
            if (
                not ln.startswith("- ")
                and "=" not in ln
                and "(" not in ln[:15]
                and 3 <= len(ln) <= 75
            ):
                title_hint = ln
                break

        section_label = f"Sayfa {page_num} • {title_hint}" if title_hint else f"Sayfa {page_num}"
        pages.append((section_label[:90], "\n".join(merged)))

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


def read_note_full_text(filename: str, user_id: int) -> str:
    file_path = get_safe_note_path(filename, user_id)
    if not file_path.exists():
        raise FileNotFoundError(f"Dosya bulunamadı: {filename}")

    ext = file_path.suffix.lower()
    if ext == ".pdf":
        pages = extract_pdf_pages(file_path)
        if not pages:
            raise ValueError(
                f"'{filename}' PDF dosyasından metin çıkarılamadı (taranmış resim/görsel PDF olabilir)."
            )
        return "\n\n".join(f"--- {label} ---\n{txt}" for label, txt in pages)

    return file_path.read_text(encoding="utf-8", errors="replace")


def load_and_chunk_file(filename: str, user_id: int) -> List[Document]:
    """Load a single note file for a user and split into LangChain Documents with rich metadata."""
    file_path = get_safe_note_path(filename, user_id)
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
                        "user_id": int(user_id),
                        "source": file_path.name,
                        "extension": ext,
                        "section": section_label,
                        "chunk_index": chunk_counter,
                    },
                )
            )

    return chunks
