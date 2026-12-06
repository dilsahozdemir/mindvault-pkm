import hashlib
import json
import random
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import chromadb
import numpy as np
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from .config import (
    DEFAULT_GEMINI_CHAT_MODEL,
    DEFAULT_GEMINI_EMBEDDING_MODEL,
    settings,
)
from .database import update_document_index_status
from .document_processor import list_note_files, load_and_chunk_file, read_note_full_text
from .models import (
    ChatMessage,
    ChatResponse,
    Citation,
    FlashcardItem,
    FlashcardResponse,
    IndexResponse,
    QuizQuestion,
    QuizResponse,
    SummaryResponse,
)


class ApiKeyMissingError(Exception):
    """Raised when the active AI provider lacks an API key."""


class LocalNgramEmbeddings(Embeddings):
    """Offline deterministic 512-dim feature-hashed word + char n-gram embeddings."""

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def _embed_text(self, text: str) -> List[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        normalized = re.sub(r"\s+", " ", (text or "").lower()).strip()
        if not normalized:
            return vec.tolist()

        tokens = re.findall(r"[a-zçğıöşü0-9]+", normalized)
        features: List[Tuple[str, float]] = []
        for tok in tokens:
            features.append((f"w:{tok}", 2.0))
            if len(tok) >= 3:
                padded = f"<{tok}>"
                for n in (3, 4):
                    for i in range(len(padded) - n + 1):
                        features.append((f"c:{padded[i:i+n]}", 1.0))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            idx = val % self.dim
            sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
            vec[idx] += sign * weight

        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec.tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed_text(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed_text(text)


def resolve_user_ai_config(user: Optional[Dict[str, Any]] = None) -> Dict[str, str]:
    """Resolve effective provider and keys for a specific user (with server .env fallback)."""
    provider = settings.provider
    gemini_key = settings.gemini_api_key
    openai_key = settings.openai_api_key

    if user:
        pref = (user.get("preferred_provider") or "").strip().lower()
        if pref in {"gemini", "openai", "local"}:
            provider = pref  # type: ignore[assignment]
        if (user.get("gemini_api_key") or "").strip():
            gemini_key = str(user["gemini_api_key"]).strip()
        if (user.get("openai_api_key") or "").strip():
            openai_key = str(user["openai_api_key"]).strip()

    if provider == "local":
        embed_model = "local-ngram-512"
        chat_model = "offline-extractive"
        active_key = "local-offline"
    elif provider == "openai":
        embed_model = settings.openai_embedding_model
        chat_model = settings.openai_chat_model
        active_key = openai_key
    else:
        embed_model = settings.gemini_embedding_model
        chat_model = settings.gemini_chat_model
        active_key = gemini_key

    return {
        "provider": provider,
        "gemini_api_key": gemini_key,
        "openai_api_key": openai_key,
        "embed_model": embed_model,
        "chat_model": chat_model,
        "active_key": active_key,
    }


def _sanitize_collection_name(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "_", raw).strip("_-")
    if len(cleaned) < 3:
        cleaned = f"pkm_{cleaned}_db"
    return cleaned[:60].strip("_-") or "pkm_notes_default"


def get_user_collection_name(user_id: int, user: Optional[Dict[str, Any]] = None) -> str:
    cfg = resolve_user_ai_config(user)
    raw = f"pkm_u{user_id}_{cfg['provider']}_{cfg['embed_model']}"
    return _sanitize_collection_name(raw)


def _get_chroma_client() -> chromadb.PersistentClient:
    return chromadb.PersistentClient(path=str(settings.chroma_dir))


def _ensure_api_key(user: Optional[Dict[str, Any]] = None) -> Dict[str, str]:
    cfg = resolve_user_ai_config(user)
    if cfg["provider"] != "local" and not cfg["active_key"]:
        provider_label = "Google Gemini" if cfg["provider"] == "gemini" else "OpenAI"
        raise ApiKeyMissingError(
            f"{provider_label} API anahtarı tanımlı değil. Ayarlar'dan API anahtarı girebilir veya 'Anahtarsız' moda geçebilirsiniz."
        )
    return cfg


def _get_embeddings(user: Optional[Dict[str, Any]] = None):
    cfg = _ensure_api_key(user)
    if cfg["provider"] == "local":
        return LocalNgramEmbeddings()
    if cfg["provider"] == "gemini":
        model_name = cfg["embed_model"]
        if not model_name.startswith("models/"):
            model_name = f"models/{model_name}"
        return GoogleGenerativeAIEmbeddings(
            model=model_name,
            google_api_key=cfg["gemini_api_key"],
        )
    return OpenAIEmbeddings(
        model=cfg["embed_model"],
        api_key=cfg["openai_api_key"],
    )


def _get_llm(user: Optional[Dict[str, Any]] = None, temperature: float = 0.3):
    cfg = _ensure_api_key(user)
    if cfg["provider"] == "gemini":
        return ChatGoogleGenerativeAI(
            model=cfg["chat_model"],
            google_api_key=cfg["gemini_api_key"],
            temperature=temperature,
        )
    return ChatOpenAI(
        model=cfg["chat_model"],
        api_key=cfg["openai_api_key"],
        temperature=temperature,
    )


def _get_vectorstore(user_id: int, user: Optional[Dict[str, Any]] = None) -> Chroma:
    client = _get_chroma_client()
    return Chroma(
        client=client,
        collection_name=get_user_collection_name(user_id, user),
        embedding_function=_get_embeddings(user),
    )


def _invoke_llm_with_fallback(messages, user: Optional[Dict[str, Any]] = None, temperature: float = 0.3):
    cfg = _ensure_api_key(user)
    try:
        llm = _get_llm(user, temperature=temperature)
        return llm.invoke(messages)
    except Exception as exc:
        err_str = str(exc)
        if (
            cfg["provider"] == "gemini"
            and ("NOT_FOUND" in err_str or "404" in err_str)
            and settings.gemini_chat_model != DEFAULT_GEMINI_CHAT_MODEL
        ):
            settings.gemini_chat_model = DEFAULT_GEMINI_CHAT_MODEL
            llm = _get_llm(user, temperature=temperature)
            return llm.invoke(messages)
        raise


def get_indexed_file_counts(user_id: int, user: Optional[Dict[str, Any]] = None) -> Dict[str, int]:
    """Read chunk counts per source filename for a specific user without calling embedding APIs."""
    try:
        client = _get_chroma_client()
        col_name = get_user_collection_name(user_id, user)
        existing_names = [c.name for c in client.list_collections()]
        if col_name not in existing_names:
            return {}
        collection = client.get_collection(name=col_name)
        data = collection.get(include=["metadatas"])
        counts: Counter = Counter()
        for meta in data.get("metadatas") or []:
            if isinstance(meta, dict) and meta.get("source"):
                counts[str(meta["source"])] += 1
        return dict(counts)
    except Exception:
        return {}


def delete_file_from_index(filename: str, user_id: int) -> None:
    """Remove all chunks for a user's filename from that user's ChromaDB collections."""
    client = _get_chroma_client()
    prefix = f"pkm_u{user_id}_"
    for col in client.list_collections():
        if col.name.startswith(prefix):
            try:
                collection = client.get_collection(name=col.name)
                collection.delete(where={"source": filename})
            except Exception:
                pass


def delete_user_collections(user_id: int) -> None:
    client = _get_chroma_client()
    prefix = f"pkm_u{user_id}_"
    for col in client.list_collections():
        if col.name.startswith(prefix):
            try:
                client.delete_collection(name=col.name)
            except Exception:
                pass


def index_single_file(filename: str, user_id: int, user: Optional[Dict[str, Any]] = None) -> IndexResponse:
    cfg = _ensure_api_key(user)
    delete_file_from_index(filename, user_id)
    chunks = load_and_chunk_file(filename, user_id)
    if not chunks:
        update_document_index_status(user_id, filename, 0)
        return IndexResponse(
            status="warning",
            indexed_files=0,
            total_chunks=0,
            skipped_files=[filename],
            message=f"'{filename}' dosyasında indekslenebilir metin bulunamadı.",
        )

    try:
        vs = _get_vectorstore(user_id, user)
        vs.add_documents(chunks)
    except Exception as exc:
        err_str = str(exc)
        if (
            cfg["provider"] == "gemini"
            and ("NOT_FOUND" in err_str or "404" in err_str)
            and settings.gemini_embedding_model != DEFAULT_GEMINI_EMBEDDING_MODEL
        ):
            settings.gemini_embedding_model = DEFAULT_GEMINI_EMBEDDING_MODEL
            vs = _get_vectorstore(user_id, user)
            vs.add_documents(chunks)
        else:
            raise

    update_document_index_status(user_id, filename, len(chunks))
    return IndexResponse(
        status="ok",
        indexed_files=1,
        total_chunks=len(chunks),
        message=f"'{filename}' başarıyla indekslendi ({len(chunks)} parça).",
    )


def reindex_all_notes(
    user_id: int,
    user: Optional[Dict[str, Any]] = None,
    clear_existing: bool = True,
) -> IndexResponse:
    _ensure_api_key(user)
    client = _get_chroma_client()
    col_name = get_user_collection_name(user_id, user)

    if clear_existing:
        existing_names = [c.name for c in client.list_collections()]
        if col_name in existing_names:
            client.delete_collection(name=col_name)

    files = list_note_files(user_id)
    if not files:
        return IndexResponse(
            status="ok",
            indexed_files=0,
            total_chunks=0,
            message="Klasörünüzde indekslenecek dosya bulunamadı.",
        )

    all_chunks = []
    indexed_files = 0
    skipped: List[str] = []

    for f in files:
        fname = f["filename"]
        try:
            chunks = load_and_chunk_file(fname, user_id)
            if chunks:
                all_chunks.extend(chunks)
                indexed_files += 1
                update_document_index_status(user_id, fname, len(chunks))
            else:
                skipped.append(fname)
                update_document_index_status(user_id, fname, 0)
        except Exception:
            skipped.append(fname)
            update_document_index_status(user_id, fname, 0)

    if all_chunks:
        vs = _get_vectorstore(user_id, user)
        batch_size = 50
        for i in range(0, len(all_chunks), batch_size):
            vs.add_documents(all_chunks[i : i + batch_size])

    return IndexResponse(
        status="ok",
        indexed_files=indexed_files,
        total_chunks=len(all_chunks),
        skipped_files=skipped,
        message=f"{indexed_files} dosya toplam {len(all_chunks)} parça olarak indekslendi.",
    )


def _ensure_indexed_if_needed(
    user_id: int,
    user: Optional[Dict[str, Any]] = None,
    target_filename: Optional[str] = None,
) -> None:
    counts = get_indexed_file_counts(user_id, user)
    if target_filename:
        if counts.get(target_filename, 0) == 0:
            index_single_file(target_filename, user_id, user)
    else:
        files = list_note_files(user_id)
        if files and not counts:
            reindex_all_notes(user_id, user, clear_existing=False)


def _extract_response_text(msg) -> str:
    content = getattr(msg, "content", msg)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "\n".join(parts)
    return str(content)


def _extract_json_block(raw_text: str):
    text = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        arr_start = text.find("[")
        obj_start = text.find("{")
        candidates = [idx for idx in (arr_start, obj_start) if idx != -1]
        if not candidates:
            raise
        start = min(candidates)
        opener = text[start]
        closer = "]" if opener == "[" else "}"
        end = text.rfind(closer)
        if end > start:
            return json.loads(text[start : end + 1])
        raise


# ---------------- Full-Document Segmentation & Offline Extractive Helpers ----------------

def _split_into_segments(corpus: str, max_chars: int = 7500, max_segments: int = 6) -> List[str]:
    """Split large documents into ordered segments covering 100% of pages/sections."""
    blocks = re.split(r"(?=(?:=== KAYNAK:|--- Sayfa \d+|#{1,3}\s+|BÖLÜM\s+\d+))", corpus)
    blocks = [b.strip() for b in blocks if b.strip()]
    if not blocks:
        return [corpus]

    segments: List[str] = []
    buf: List[str] = []
    buf_len = 0

    for blk in blocks:
        if buf and buf_len + len(blk) > max_chars:
            segments.append("\n\n".join(buf))
            buf = [blk]
            buf_len = len(blk)
        else:
            buf.append(blk)
            buf_len += len(blk) + 2

    if buf:
        segments.append("\n\n".join(buf))

    # If very many segments, merge adjacent ones evenly so total stays <= max_segments
    while len(segments) > max_segments:
        merged: List[str] = []
        for i in range(0, len(segments), 2):
            if i + 1 < len(segments):
                merged.append(segments[i] + "\n\n" + segments[i + 1])
            else:
                merged.append(segments[i])
        segments = merged

    return segments


def _sample_stratified_corpus(corpus: str, target_chars: int = 24000) -> str:
    """When generating flashcards/quiz from huge docs, sample evenly across ALL pages from start to end."""
    if len(corpus) <= target_chars:
        return corpus

    blocks = re.split(r"(?=(?:=== KAYNAK:|--- Sayfa \d+|#{1,3}\s+|BÖLÜM\s+\d+))", corpus)
    blocks = [b.strip() for b in blocks if b.strip()]
    if len(blocks) <= 3:
        return corpus[:target_chars]

    # Always keep blocks evenly spaced from index 0 to len(blocks)-1
    avg_len = max(1, sum(len(b) for b in blocks) // len(blocks))
    keep_count = max(6, min(len(blocks), target_chars // max(250, avg_len)))
    step = len(blocks) / keep_count
    selected = []
    for i in range(keep_count):
        idx = min(len(blocks) - 1, int(i * step))
        selected.append(blocks[idx])

    joined = "\n\n".join(selected)
    return joined[:target_chars]


def _extract_concept_pairs(corpus: str, fallback_source: str) -> List[Dict[str, str]]:
    """Parse structured concept-definition pairs from Markdown, TXT, prose, AND slide/code PDFs."""
    pairs: List[Dict[str, str]] = []
    page_blocks: List[Dict[str, str]] = []
    current_source = fallback_source
    current_topic = "Genel"
    pending_slide_lines: List[str] = []

    def _flush_slide_topic():
        nonlocal pending_slide_lines
        if pending_slide_lines:
            cleaned_lines = [ln for ln in pending_slide_lines if ln.lower() != current_topic.lower()]
            joined = " ".join(cleaned_lines[:5]).strip()
            if len(joined) >= 18:
                topic_label = current_topic if current_topic != "Genel" else joined[:55].rstrip(".,;:")
                entry = {
                    "term": topic_label,
                    "definition": joined[:340],
                    "topic": topic_label,
                    "source": current_source,
                }
                page_blocks.append(entry)
                if current_topic != "Genel":
                    pairs.append(entry)
        pending_slide_lines = []

    for raw_line in corpus.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        src_match = re.match(r"^===\s*KAYNAK:\s*(.+?)\s*===$", line)
        if src_match:
            _flush_slide_topic()
            current_source = src_match.group(1).strip()
            continue

        page_match = re.match(r"^---\s*(Sayfa\s+\d+)(?:\s*•\s*(.+?))?\s*---$", line)
        if page_match:
            _flush_slide_topic()
            current_topic = (page_match.group(2) or page_match.group(1)).strip()[:70]
            continue

        heading_match = re.match(r"^(?:#{1,4}\s+|BÖLÜM\s+\d+[:\s-]*)(.+)$", line, re.IGNORECASE)
        if heading_match:
            _flush_slide_topic()
            current_topic = heading_match.group(1).strip().strip(":")[:70]
            continue

        # Pattern 1: - **Kavram:** Açıklama
        bold_bullet = re.match(r"^[-*•]\s*\*\*(.+?)\*\*[:\s–-]+(.+)$", line)
        if bold_bullet and len(bold_bullet.group(2).strip()) >= 12:
            pairs.append(
                {
                    "term": bold_bullet.group(1).strip().rstrip(":"),
                    "definition": bold_bullet.group(2).strip(),
                    "topic": current_topic,
                    "source": current_source,
                }
            )
            continue

        # Pattern 2: - Terim – Açıklama  or  - Terim: Açıklama  or  w → write
        delim_bullet = re.match(r"^(?:[-*•]|\d+\.)\s*([^:–—→]{2,75}?)\s*(?::|–|—|→|\s-\s)\s+(.{8,})$", line)
        if delim_bullet:
            term = re.sub(r"\*+", "", delim_bullet.group(1)).strip()
            pairs.append(
                {
                    "term": term,
                    "definition": delim_bullet.group(2).strip(),
                    "topic": current_topic,
                    "source": current_source,
                }
            )
            continue

        arrow_line = re.match(r"^([A-Za-zÇĞİÖŞÜçğıöşü0-9_\"'()+/-]{1,35})\s*(?:→|->)\s*(.{4,})$", line)
        if arrow_line:
            pairs.append(
                {
                    "term": f"{current_topic}: {arrow_line.group(1).strip()}" if current_topic != "Genel" else arrow_line.group(1).strip(),
                    "definition": arrow_line.group(2).strip(),
                    "topic": current_topic,
                    "source": current_source,
                }
            )
            continue

        # Pattern 3: Sentence with Turkish copula definition
        def_sentence = re.match(
            r"^([A-ZÇĞİÖŞÜ][A-Za-zÇĞİÖŞÜçğıöşü0-9\s()/-]{2,55}),\s+(.{20,}(?:dır|dir|dur|dür|tır|tir|tur|tür)\.?)$",
            line,
        )
        if def_sentence:
            pairs.append(
                {
                    "term": def_sentence.group(1).strip(),
                    "definition": def_sentence.group(2).strip(),
                    "topic": current_topic,
                    "source": current_source,
                }
            )

        # Also collect page/section content lines (including code & prose) so no page is dropped
        clean_content = re.sub(r"^[-*•]\s+", "", line).strip()
        if len(clean_content) >= 6:
            pending_slide_lines.append(clean_content)

    _flush_slide_topic()

    # Merge page-level blocks if explicit term-definition pairs are sparse
    combined = pairs + [b for b in page_blocks if b not in pairs]

    seen = set()
    unique: List[Dict[str, str]] = []
    for p in combined:
        key = p["term"].lower()
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique


def _even_sample(items: List[Dict[str, str]], count: int) -> List[Dict[str, str]]:
    if len(items) <= count:
        return items
    step = len(items) / count
    return [items[min(len(items) - 1, int(i * step))] for i in range(count)]


def _local_rag_answer(question: str, results, citations: List[Citation]) -> ChatResponse:
    query_tokens = set(re.findall(r"[a-zçğıöşü0-9]{3,}", question.lower()))
    bullets: List[str] = []
    for doc, _ in results[:4]:
        source = str(doc.metadata.get("source", "Not"))
        section = str(doc.metadata.get("section", "Genel"))
        sentences = re.split(r"(?<=[.!?])\s+|\n+", doc.page_content.strip())
        scored: List[Tuple[int, str]] = []
        for s in sentences:
            s_clean = s.strip()
            if len(s_clean) < 12:
                continue
            s_tokens = set(re.findall(r"[a-zçğıöşü0-9]{3,}", s_clean.lower()))
            overlap = len(query_tokens & s_tokens)
            scored.append((overlap, s_clean))
        scored.sort(key=lambda x: x[0], reverse=True)
        top_lines = [s for _, s in scored[:3]] or [doc.page_content.strip()[:300]]
        bullets.append(f"- **[{source} • {section}]**\n  " + " ".join(top_lines))

    answer = (
        "### Çevrimdışı Yerel RAG Arama Sonucu\n"
        "*API anahtarı olmadan yerel ChromaDB vektör araması ile notlarınızdan en ilgili bölümler çıkarıldı:*\n\n"
        + "\n\n".join(bullets)
    )
    return ChatResponse(answer=answer, citations=citations)


def _local_summary(scope: str, corpus: str, sources: List[str]) -> SummaryResponse:
    pairs = _extract_concept_pairs(corpus, scope)
    section_titles: List[str] = []
    for line in corpus.splitlines():
        s = line.strip()
        pm = re.match(r"^---\s*(Sayfa\s+\d+(?:\s*•\s*.+?)?)\s*---$", s)
        if pm:
            section_titles.append(pm.group(1))
        elif re.match(r"^(?:#{1,3}\s+|BÖLÜM\s+\d+)", s, re.IGNORECASE):
            section_titles.append(re.sub(r"^#{1,3}\s+", "", s))

    lines = [
        f"## {scope} — Kapsamlı Çevrimdışı Özet",
        "> *Bu özet API anahtarı kullanılmadan tüm sayfalar taranarak yerel analizle üretilmiştir.*",
        "",
    ]

    if section_titles:
        sampled_titles = section_titles if len(section_titles) <= 20 else [
            section_titles[min(len(section_titles) - 1, int(i * (len(section_titles) / 20)))]
            for i in range(20)
        ]
        lines.append(f"### Kapsanan Bölümler / Sayfalar (Toplam {len(section_titles)})")
        for h in sampled_titles:
            lines.append(f"- {h}")
        lines.append("")

    if pairs:
        lines.append(f"### Tüm Belgeden Anahtar Kavramlar ve Noktalar ({len(pairs)} kavram bulundu)")
        for p in pairs[:30]:
            lines.append(f"- **{p['term']}:** {p['definition']} *({p['source']})*")
    else:
        lines.append("### Özet Kesitleri")
        paras = [p.strip() for p in corpus.split("\n\n") if len(p.strip()) > 35]
        for para in paras[:12]:
            lines.append(f"- {para[:280]}{'...' if len(para) > 280 else ''}")

    return SummaryResponse(scope=scope, summary="\n".join(lines), sources=sources)


def _local_flashcards(scope: str, corpus: str, count: int) -> FlashcardResponse:
    pairs = _extract_concept_pairs(corpus, scope)
    if not pairs:
        raise ValueError("Çevrimdışı modda flashcard üretmek için notlarda tanımlı kavram veya madde bulunamadı.")

    chosen = _even_sample(pairs, count)
    cards = [
        FlashcardItem(
            front=f"{p['term']} nedir / neyi ifade eder?",
            back=p["definition"],
            topic=p["topic"],
            source=p["source"],
        )
        for p in chosen
    ]
    return FlashcardResponse(scope=scope, cards=cards)


def _local_quiz(scope: str, corpus: str, count: int) -> QuizResponse:
    pairs = _extract_concept_pairs(corpus, scope)
    if len(pairs) < 4:
        raise ValueError("Çevrimdışı modda 4 şıklı quiz üretmek için notlarda en az 4 kavram bulunmalıdır.")

    selected = _even_sample(pairs, count)
    questions: List[QuizQuestion] = []
    for target in selected:
        distractors = [p["definition"] for p in pairs if p["term"] != target["term"]]
        random.shuffle(distractors)
        wrong_opts = distractors[:3]
        if len(wrong_opts) < 3:
            continue
        options = wrong_opts + [target["definition"]]
        random.shuffle(options)
        correct_idx = options.index(target["definition"])

        questions.append(
            QuizQuestion(
                question=f"Notlara göre '{target['term']}' kavramı aşağıdakilerden hangisiyle en doğru şekilde açıklanır?",
                options=options,
                correct_index=correct_idx,
                explanation=f"{target['term']}: {target['definition']}",
                source=target["source"],
            )
        )
    if not questions:
        raise ValueError("Çevrimdışı modda quiz soruları oluşturulamadı.")
    return QuizResponse(scope=scope, questions=questions)


# ---------------- Public RAG & Study APIs (User-Isolated) ----------------

def answer_question(
    question: str,
    user_id: int,
    user: Optional[Dict[str, Any]] = None,
    filename: Optional[str] = None,
    history: Optional[List[ChatMessage]] = None,
) -> ChatResponse:
    cfg = _ensure_api_key(user)
    _ensure_indexed_if_needed(user_id, user, filename)

    counts = get_indexed_file_counts(user_id, user)
    if not counts:
        return ChatResponse(
            answer="Henüz indekslenmiş bir ders notunuz bulunmuyor. Lütfen sol panelden not yükleyin veya indeksleyin.",
            citations=[],
        )

    vs = _get_vectorstore(user_id, user)
    search_kwargs: Dict[str, Any] = {"k": 6}
    if filename:
        search_kwargs["filter"] = {"source": filename}

    results = vs.similarity_search_with_score(question, k=search_kwargs["k"], filter=search_kwargs.get("filter"))

    if not results:
        return ChatResponse(
            answer="Seçili notlarınızda bu soruyla eşleşen bir bilgi parçası bulunamadı.",
            citations=[],
        )

    context_blocks: List[str] = []
    citations: List[Citation] = []
    seen_citations = set()

    for idx, (doc, score) in enumerate(results, start=1):
        source = str(doc.metadata.get("source", "Bilinmeyen Kaynak"))
        section = str(doc.metadata.get("section", "Genel"))
        text = doc.page_content.strip()
        context_blocks.append(f"[Kaynak {idx}: {source} | {section}]\n{text}")

        cite_key = (source, section, text[:80])
        if cite_key not in seen_citations:
            seen_citations.add(cite_key)
            snippet = text if len(text) <= 220 else text[:217].rstrip() + "..."
            citations.append(
                Citation(
                    source=source,
                    section=section,
                    snippet=snippet,
                    score=round(float(score), 4) if score is not None else None,
                )
            )

    if cfg["provider"] == "local":
        return _local_rag_answer(question, results, citations)

    context_str = "\n\n---\n\n".join(context_blocks)

    system_prompt = (
        "Sen bir Kişisel Not Asistanısın (RAG-based PKM). "
        "Görevin, kullanıcının sorusunu YALNIZCA aşağıda verilen ders notu parçalarına dayanarak yanıtlamaktır.\n\n"
        "Kurallar:\n"
        "1. Bağlamda yer almayan bilgileri uydurma veya dışarıdan genel bilgi ekleme. "
        "Eğer notlarda yeterli bilgi yoksa bunu açıkça belirt.\n"
        "2. Yanıtını açık, anlaşılır ve iyi biçimlendirilmiş Markdown ile yaz.\n"
        "3. Kullandığın bilgilerin sonunda parantez içinde kaynak adını ve bölümünü belirt (ör. `[dosya.pdf • Sayfa 6]`).\n"
        "4. Kullanıcının sorduğu dilde (varsayılan Türkçe) yanıt ver."
    )

    messages = [SystemMessage(content=system_prompt)]
    if history:
        for turn in history[-6:]:
            if turn.role == "user":
                messages.append(HumanMessage(content=turn.content))
            else:
                messages.append(AIMessage(content=turn.content))

    messages.append(
        HumanMessage(
            content=f"DERS NOTU BAĞLAMI:\n{context_str}\n\nKULLANICI SORUSU:\n{question}"
        )
    )

    response = _invoke_llm_with_fallback(messages, user=user, temperature=0.2)
    answer_text = _extract_response_text(response).strip()
    return ChatResponse(answer=answer_text, citations=citations)


def _gather_scope_text(user_id: int, filename: Optional[str]) -> tuple[str, str, List[str]]:
    if filename:
        text = read_note_full_text(filename, user_id)
        if not text.strip():
            raise ValueError(f"'{filename}' dosyası boş.")
        return filename, f"=== KAYNAK: {filename} ===\n{text}", [filename]

    files = list_note_files(user_id)
    if not files:
        raise ValueError("Klasörünüzde hiç not bulunamadı.")

    parts: List[str] = []
    sources: List[str] = []
    for f in files:
        fname = f["filename"]
        try:
            content = read_note_full_text(fname, user_id).strip()
            if content:
                sources.append(fname)
                parts.append(f"=== KAYNAK: {fname} ===\n{content}")
        except Exception:
            continue

    if not parts:
        raise ValueError("Notlardan okunabilir metin elde edilemedi.")

    return "Tüm Notlar", "\n\n".join(parts), sources


def generate_summary(
    user_id: int,
    user: Optional[Dict[str, Any]] = None,
    filename: Optional[str] = None,
) -> SummaryResponse:
    cfg = _ensure_api_key(user)
    scope, corpus, sources = _gather_scope_text(user_id, filename)

    if cfg["provider"] == "local":
        return _local_summary(scope, corpus, sources)

    segments = _split_into_segments(corpus, max_chars=7500, max_segments=6)

    if len(segments) == 1:
        system_prompt = (
            "Sen uzman bir akademik ders notu editörüsün. Verilen notların TAMAMINI (başından sonuna kadar hiçbir bölümü atlamadan) "
            "kapsayan yapılandırılmış bir çalışma özeti çıkar.\n"
            "Çıktı formatı (Markdown):\n"
            "1. **Genel Bakış**: 2-3 cümlelik ana çerçeve.\n"
            "2. **Anahtar Kavramlar**: En önemli terimler ve kısa tanımları (**kalın** vurgulu maddeler).\n"
            "3. **Bölüm Bölüm Detaylı Özet**: Tüm başlık/sayfaları kapsayan hiyerarşik maddeler.\n"
            "4. **Sınav / Tekrar İpuçları**: Kritik noktalar.\n"
            "Yalnızca verilen notlardaki bilgilere sadık kal ve Türkçe yaz."
        )
        msg = _invoke_llm_with_fallback(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=f"Lütfen aşağıdaki notların tamamını özetle:\n\n{segments[0]}"),
            ],
            user=user,
            temperature=0.3,
        )
        return SummaryResponse(scope=scope, summary=_extract_response_text(msg).strip(), sources=sources)

    # Map-Reduce full-document summarization so 40-50+ page PDFs never miss later pages
    part_summaries: List[str] = []
    map_prompt = (
        "Verilen ders notu bölümünün hiçbir alt konusunu atlamadan tüm önemli kavramlarını, "
        "tanımlarını, karşılaştırmalarını ve kurallarını kısa ve net Türkçe maddeler halinde özetle. "
        "Sayfa veya bölüm numaralarını koru."
    )
    for idx, seg in enumerate(segments, start=1):
        res = _invoke_llm_with_fallback(
            [
                SystemMessage(content=map_prompt),
                HumanMessage(content=f"Bölüm {idx}/{len(segments)}:\n\n{seg}"),
            ],
            user=user,
            temperature=0.25,
        )
        part_summaries.append(f"### Parça {idx}/{len(segments)}\n{_extract_response_text(res).strip()}")

    combined_parts = "\n\n".join(part_summaries)
    reduce_prompt = (
        "Aşağıda bir ders dokümanının baştan sona tüm bölümlerinin çıkarılmış özetleri verilmiştir. "
        "Bunları tekrar etmeden, hiçbir konuyu veya son bölümleri atlamadan tek bir tutarlı, kapsamlı Türkçe çalışma özetinde birleştir:\n"
        "1. **Genel Bakış**\n"
        "2. **Anahtar Kavramlar Sözlüğü**\n"
        "3. **Tüm Bölümlerin Kapsamlı Özeti**\n"
        "4. **Sınav & Tekrar İpuçları**"
    )
    final_msg = _invoke_llm_with_fallback(
        [
            SystemMessage(content=reduce_prompt),
            HumanMessage(content=combined_parts),
        ],
        user=user,
        temperature=0.3,
    )
    return SummaryResponse(scope=scope, summary=_extract_response_text(final_msg).strip(), sources=sources)


def generate_flashcards(
    user_id: int,
    user: Optional[Dict[str, Any]] = None,
    filename: Optional[str] = None,
    count: int = 8,
) -> FlashcardResponse:
    cfg = _ensure_api_key(user)
    scope, corpus, _ = _gather_scope_text(user_id, filename)

    if cfg["provider"] == "local":
        return _local_flashcards(scope, corpus, count)

    stratified_corpus = _sample_stratified_corpus(corpus, target_chars=24000)

    system_prompt = (
        "Sen bir aktif öğrenme ve flashcard (çalışma kartı) tasarımcısısın. "
        "Verilen notların başından sonuna kadar TÜM bölümlerine dengeli dağılan, TAM OLARAK istenen sayıda çalışma kartı üret.\n"
        "Asla 1 veya birkaç kartla bırakma; her zaman bir JSON DİZİSİ ([{...}, {...}, ...]) döndür.\n"
        "YALNIZCA geçerli bir JSON dizisi döndür (markdown dışında metin yazma). Her eleman:\n"
        '- "front": Ön yüz (net kavram veya soru)\n'
        '- "back": Arka yüz (özlü, öğretici cevap, 1-3 cümle)\n'
        '- "topic": Kısa konu veya sayfa etiketi\n'
        '- "source": Bilginin alındığı dosya adı\n'
        "Tüm metinleri Türkçe yaz ve sadece verilen notlardaki bilgileri kullan."
    )

    cards: List[FlashcardItem] = []
    seen_fronts = set()
    last_err = None

    for attempt in range(3):
        remaining = count - len(cards)
        if remaining <= 0:
            break
        avoid_text = (
            "\n\nŞu kartları zaten ürettin, bunları TEKRAR ETME ve farklı konulardan üret:\n- "
            + "\n- ".join(c.front for c in cards)
            if cards
            else ""
        )
        try:
            msg = _invoke_llm_with_fallback(
                [
                    SystemMessage(content=system_prompt),
                    HumanMessage(
                        content=f"Aşağıdaki notların tüm bölümlerinden dengeli şekilde TAM OLARAK {remaining} adet farklı flashcard içeren JSON dizisi üret:{avoid_text}\n\n{stratified_corpus}"
                    ),
                ],
                user=user,
                temperature=0.35 if attempt == 0 else 0.2,
            )
            parsed = _extract_json_block(_extract_response_text(msg))
            if isinstance(parsed, dict):
                raw_cards = parsed.get("cards") or ([parsed] if "front" in parsed else [])
            else:
                raw_cards = parsed

            for item in raw_cards:
                if len(cards) >= count:
                    break
                if isinstance(item, dict) and item.get("front") and item.get("back"):
                    front_txt = str(item["front"]).strip()
                    if front_txt.lower() in seen_fronts:
                        continue
                    seen_fronts.add(front_txt.lower())
                    cards.append(
                        FlashcardItem(
                            front=front_txt,
                            back=str(item["back"]).strip(),
                            topic=str(item.get("topic") or "Genel").strip(),
                            source=str(item.get("source") or scope).strip(),
                        )
                    )
        except Exception as exc:
            last_err = exc

    if cards:
        return FlashcardResponse(scope=scope, cards=cards[:count])

    raise ValueError(f"Model geçerli flashcard üretemedi: {last_err}")


def generate_quiz(
    user_id: int,
    user: Optional[Dict[str, Any]] = None,
    filename: Optional[str] = None,
    count: int = 5,
) -> QuizResponse:
    cfg = _ensure_api_key(user)
    scope, corpus, _ = _gather_scope_text(user_id, filename)

    if cfg["provider"] == "local":
        return _local_quiz(scope, corpus, count)

    stratified_corpus = _sample_stratified_corpus(corpus, target_chars=24000)

    system_prompt = (
        "Sen bir ölçme-değerlendirme uzmanısın. Verilen notların başından sonuna kadar TÜM bölümlerine dengeli dağılan "
        "TAM OLARAK istenen sayıda çoktan seçmeli soru hazırla. Asla 1 soruyla bırakma; her zaman bir JSON DİZİSİ ([{...}, ...]) döndür.\n"
        "YALNIZCA geçerli bir JSON dizisi döndür. Her eleman şu alanları içermeli:\n"
        '- "question": Soru metni\n'
        '- "options": Tam 4 adet şık içeren metin dizisi (A/B/C/D harfi ekleme)\n'
        '- "correct_index": Doğru cevabın 0 ile 3 arasındaki tam sayı indeksi\n'
        '- "explanation": Doğru cevabın neden doğru olduğunu notlara dayanarak açıklayan 1-2 cümle\n'
        '- "source": İlgili dosya adı\n'
        "Tüm soruları Türkçe yaz ve yalnızca verilen notlardaki bilgilere dayan."
    )

    questions: List[QuizQuestion] = []
    seen_q = set()
    last_err = None

    for attempt in range(3):
        remaining = count - len(questions)
        if remaining <= 0:
            break
        avoid_text = (
            "\n\nŞu soruları zaten ürettin, bunları TEKRAR ETME ve farklı sayfalardan üret:\n- "
            + "\n- ".join(q.question for q in questions)
            if questions
            else ""
        )
        try:
            msg = _invoke_llm_with_fallback(
                [
                    SystemMessage(content=system_prompt),
                    HumanMessage(
                        content=f"Aşağıdaki notların tüm bölümlerinden dengeli şekilde TAM OLARAK {remaining} adet farklı çoktan seçmeli soru JSON dizisi üret:{avoid_text}\n\n{stratified_corpus}"
                    ),
                ],
                user=user,
                temperature=0.35 if attempt == 0 else 0.2,
            )
            parsed = _extract_json_block(_extract_response_text(msg))
            if isinstance(parsed, dict):
                raw_questions = parsed.get("questions") or ([parsed] if "question" in parsed else [])
            else:
                raw_questions = parsed

            for item in raw_questions:
                if len(questions) >= count:
                    break
                if not isinstance(item, dict):
                    continue
                opts = item.get("options") or []
                if len(opts) != 4:
                    continue
                q_txt = str(item.get("question", "")).strip()
                if not q_txt or q_txt.lower() in seen_q:
                    continue
                seen_q.add(q_txt.lower())
                try:
                    correct_idx = int(item.get("correct_index", 0))
                    if not (0 <= correct_idx <= 3):
                        correct_idx = 0
                except (TypeError, ValueError):
                    correct_idx = 0

                questions.append(
                    QuizQuestion(
                        question=q_txt,
                        options=[str(o).strip() for o in opts],
                        correct_index=correct_idx,
                        explanation=str(item.get("explanation", "")).strip(),
                        source=str(item.get("source") or scope).strip(),
                    )
                )
        except Exception as exc:
            last_err = exc

    if questions:
        return QuizResponse(scope=scope, questions=questions[:count])

    raise ValueError(f"Model geçerli quiz soruları üretemedi: {last_err}")
