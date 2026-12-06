import hashlib
import json
import random
import re
from collections import Counter
from typing import Dict, List, Optional, Tuple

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


def _sanitize_collection_name(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "_", raw).strip("_-")
    if len(cleaned) < 3:
        cleaned = f"pkm_{cleaned}_db"
    return cleaned[:60].strip("_-") or "pkm_notes_default"


def get_active_collection_name() -> str:
    raw = f"pkm_{settings.provider}_{settings.active_embedding_model}"
    return _sanitize_collection_name(raw)


def _get_chroma_client() -> chromadb.PersistentClient:
    return chromadb.PersistentClient(path=str(settings.chroma_dir))


def _ensure_api_key() -> None:
    if not settings.is_configured:
        provider_label = "Google Gemini" if settings.provider == "gemini" else "OpenAI"
        raise ApiKeyMissingError(
            f"{provider_label} API anahtarı tanımlı değil. Ayarlar'dan API anahtarı girebilir veya 'Çevrimdışı (Anahtarsız)' moda geçebilirsiniz."
        )


def _get_embeddings():
    _ensure_api_key()
    if settings.provider == "local":
        return LocalNgramEmbeddings()
    if settings.provider == "gemini":
        model_name = settings.gemini_embedding_model
        if not model_name.startswith("models/"):
            model_name = f"models/{model_name}"
        return GoogleGenerativeAIEmbeddings(
            model=model_name,
            google_api_key=settings.gemini_api_key,
        )
    return OpenAIEmbeddings(
        model=settings.openai_embedding_model,
        api_key=settings.openai_api_key,
    )


def _get_llm(temperature: float = 0.3):
    _ensure_api_key()
    if settings.provider == "gemini":
        return ChatGoogleGenerativeAI(
            model=settings.gemini_chat_model,
            google_api_key=settings.gemini_api_key,
            temperature=temperature,
        )
    return ChatOpenAI(
        model=settings.openai_chat_model,
        api_key=settings.openai_api_key,
        temperature=temperature,
    )


def _get_vectorstore() -> Chroma:
    client = _get_chroma_client()
    return Chroma(
        client=client,
        collection_name=get_active_collection_name(),
        embedding_function=_get_embeddings(),
    )


def _invoke_llm_with_fallback(messages, temperature: float = 0.3):
    """Invoke LLM and auto-upgrade retired Gemini models on 404 NOT_FOUND."""
    try:
        llm = _get_llm(temperature=temperature)
        return llm.invoke(messages)
    except Exception as exc:
        err_str = str(exc)
        if (
            settings.provider == "gemini"
            and ("NOT_FOUND" in err_str or "404" in err_str)
            and settings.gemini_chat_model != DEFAULT_GEMINI_CHAT_MODEL
        ):
            settings.gemini_chat_model = DEFAULT_GEMINI_CHAT_MODEL
            llm = _get_llm(temperature=temperature)
            return llm.invoke(messages)
        raise


def get_indexed_file_counts() -> Dict[str, int]:
    """Read chunk counts per source filename from ChromaDB without calling embedding APIs."""
    try:
        client = _get_chroma_client()
        col_name = get_active_collection_name()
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


def delete_file_from_index(filename: str) -> None:
    """Remove all chunks for a given filename from ChromaDB collections."""
    client = _get_chroma_client()
    for col in client.list_collections():
        try:
            collection = client.get_collection(name=col.name)
            collection.delete(where={"source": filename})
        except Exception:
            pass


def index_single_file(filename: str) -> IndexResponse:
    _ensure_api_key()
    delete_file_from_index(filename)
    chunks = load_and_chunk_file(filename)
    if not chunks:
        return IndexResponse(
            status="warning",
            indexed_files=0,
            total_chunks=0,
            skipped_files=[filename],
            message=f"'{filename}' dosyasında indekslenebilir metin bulunamadı.",
        )

    try:
        vs = _get_vectorstore()
        vs.add_documents(chunks)
    except Exception as exc:
        err_str = str(exc)
        if (
            settings.provider == "gemini"
            and ("NOT_FOUND" in err_str or "404" in err_str)
            and settings.gemini_embedding_model != DEFAULT_GEMINI_EMBEDDING_MODEL
        ):
            settings.gemini_embedding_model = DEFAULT_GEMINI_EMBEDDING_MODEL
            vs = _get_vectorstore()
            vs.add_documents(chunks)
        else:
            raise

    return IndexResponse(
        status="ok",
        indexed_files=1,
        total_chunks=len(chunks),
        message=f"'{filename}' başarıyla indekslendi ({len(chunks)} parça).",
    )


def reindex_all_notes(clear_existing: bool = True) -> IndexResponse:
    _ensure_api_key()
    client = _get_chroma_client()
    col_name = get_active_collection_name()

    if clear_existing:
        existing_names = [c.name for c in client.list_collections()]
        if col_name in existing_names:
            client.delete_collection(name=col_name)

    files = list_note_files()
    if not files:
        return IndexResponse(
            status="ok",
            indexed_files=0,
            total_chunks=0,
            message="notes/ klasöründe indekslenecek dosya bulunamadı.",
        )

    all_chunks = []
    indexed_files = 0
    skipped: List[str] = []

    for f in files:
        fname = f["filename"]
        try:
            chunks = load_and_chunk_file(fname)
            if chunks:
                all_chunks.extend(chunks)
                indexed_files += 1
            else:
                skipped.append(fname)
        except Exception:
            skipped.append(fname)

    if all_chunks:
        vs = _get_vectorstore()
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


def _ensure_indexed_if_needed(target_filename: Optional[str] = None) -> None:
    counts = get_indexed_file_counts()
    if target_filename:
        if counts.get(target_filename, 0) == 0:
            index_single_file(target_filename)
    else:
        files = list_note_files()
        if files and not counts:
            reindex_all_notes(clear_existing=False)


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


# ---------------- Offline / Local Extractive Helpers (No API Key Required) ----------------

def _extract_concept_pairs(corpus: str, fallback_source: str) -> List[Dict[str, str]]:
    """Parse structured concept-definition pairs from markdown/text notes for offline study tools."""
    pairs: List[Dict[str, str]] = []
    current_source = fallback_source
    current_topic = "Genel"

    for raw_line in corpus.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        src_match = re.match(r"^===\s*KAYNAK:\s*(.+?)\s*===$", line)
        if src_match:
            current_source = src_match.group(1).strip()
            continue

        heading_match = re.match(r"^(?:#{1,4}\s+|BÖLÜM\s+\d+[:\s-]*)(.+)$", line, re.IGNORECASE)
        if heading_match:
            current_topic = heading_match.group(1).strip().strip(":")[:60]
            continue

        # Pattern 1: - **Kavram (Opsiyonel):** Açıklama
        bold_bullet = re.match(r"^[-*•]\s*\*\*(.+?)\*\*[:\s-]+(.+)$", line)
        if bold_bullet and len(bold_bullet.group(2).strip()) >= 15:
            pairs.append(
                {
                    "term": bold_bullet.group(1).strip().rstrip(":"),
                    "definition": bold_bullet.group(2).strip(),
                    "topic": current_topic,
                    "source": current_source,
                }
            )
            continue

        # Pattern 2: - Terim: Açıklama  or  1. Terim: Açıklama
        colon_bullet = re.match(r"^(?:[-*•]|\d+\.)\s*([^:]{3,65}):\s+(.{15,})$", line)
        if colon_bullet:
            term = re.sub(r"\*+", "", colon_bullet.group(1)).strip()
            pairs.append(
                {
                    "term": term,
                    "definition": colon_bullet.group(2).strip(),
                    "topic": current_topic,
                    "source": current_source,
                }
            )
            continue

        # Pattern 3: Sentence with "X, ...dır/dir/tur/tür"
        def_sentence = re.match(r"^([A-ZÇĞİÖŞÜ][A-Za-zÇĞİÖŞÜçğıöşü0-9\s()/-]{2,55}),\s+(.{20,}(?:dır|dir|dur|dür|tır|tir|tur|tür)\.?)$", line)
        if def_sentence:
            pairs.append(
                {
                    "term": def_sentence.group(1).strip(),
                    "definition": def_sentence.group(2).strip(),
                    "topic": current_topic,
                    "source": current_source,
                }
            )

    # Deduplicate by lowercase term
    seen = set()
    unique: List[Dict[str, str]] = []
    for p in pairs:
        key = p["term"].lower()
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique


def _local_rag_answer(question: str, results, citations: List[Citation]) -> ChatResponse:
    query_tokens = set(re.findall(r"[a-zçğıöşü0-9]{3,}", question.lower()))
    bullets: List[str] = []
    for doc, _ in results[:3]:
        source = str(doc.metadata.get("source", "Not"))
        section = str(doc.metadata.get("section", "Genel"))
        sentences = re.split(r"(?<=[.!?])\s+|\n+", doc.page_content.strip())
        scored: List[Tuple[int, str]] = []
        for s in sentences:
            s_clean = s.strip()
            if len(s_clean) < 15:
                continue
            s_tokens = set(re.findall(r"[a-zçğıöşü0-9]{3,}", s_clean.lower()))
            overlap = len(query_tokens & s_tokens)
            scored.append((overlap, s_clean))
        scored.sort(key=lambda x: x[0], reverse=True)
        top_lines = [s for _, s in scored[:2]] or [doc.page_content.strip()[:280]]
        bullets.append(f"- **[{source} • {section}]**\n  " + " ".join(top_lines))

    answer = (
        "### Çevrimdışı Yerel RAG Arama Sonucu\n"
        "*API anahtarı olmadan yerel ChromaDB vektör araması ile notlarınızdan en ilgili bölümler çıkarıldı:*\n\n"
        + "\n\n".join(bullets)
    )
    return ChatResponse(answer=answer, citations=citations)


def _local_summary(scope: str, corpus: str, sources: List[str]) -> SummaryResponse:
    pairs = _extract_concept_pairs(corpus, scope)
    headings = []
    for line in corpus.splitlines():
        s = line.strip()
        if re.match(r"^(?:#{1,3}\s+|BÖLÜM\s+\d+)", s, re.IGNORECASE):
            headings.append(re.sub(r"^#{1,3}\s+", "", s))

    lines = [
        f"## {scope} — Çevrimdışı Yapılandırılmış Özet",
        "> *Bu özet API anahtarı kullanılmadan yerel metin analiziyle üretilmiştir.*",
        "",
    ]
    if headings:
        lines.append("### Ana Bölümler")
        for h in headings[:10]:
            lines.append(f"- {h}")
        lines.append("")

    if pairs:
        lines.append("### Öne Çıkan Kavramlar ve Kurallar")
        for p in pairs[:15]:
            lines.append(f"- **{p['term']}:** {p['definition']} *({p['source']})*")
    else:
        lines.append("### Özet Kesitleri")
        for para in [p.strip() for p in corpus.split("\n\n") if len(p.strip()) > 40][:6]:
            lines.append(f"- {para[:260]}{'...' if len(para) > 260 else ''}")

    return SummaryResponse(scope=scope, summary="\n".join(lines), sources=sources)


def _local_flashcards(scope: str, corpus: str, count: int) -> FlashcardResponse:
    pairs = _extract_concept_pairs(corpus, scope)
    if not pairs:
        raise ValueError("Çevrimdışı modda flashcard üretmek için notlarda tanımlı kavram veya madde bulunamadı.")

    cards = [
        FlashcardItem(
            front=f"{p['term']} nedir / ne anlama gelir?",
            back=p["definition"],
            topic=p["topic"],
            source=p["source"],
        )
        for p in pairs[:count]
    ]
    return FlashcardResponse(scope=scope, cards=cards)


def _local_quiz(scope: str, corpus: str, count: int) -> QuizResponse:
    pairs = _extract_concept_pairs(corpus, scope)
    if len(pairs) < 4:
        raise ValueError("Çevrimdışı modda 4 şıklı quiz üretmek için notlarda en az 4 kavram bulunmalıdır.")

    selected = pairs[:count]
    questions: List[QuizQuestion] = []
    for idx, target in enumerate(selected):
        distractors = [p["definition"] for j, p in enumerate(pairs) if j != idx]
        random.shuffle(distractors)
        wrong_opts = distractors[:3]
        options = wrong_opts + [target["definition"]]
        random.shuffle(options)
        correct_idx = options.index(target["definition"])

        questions.append(
            QuizQuestion(
                question=f"Notlara göre '{target['term']}' kavramı aşağıdakilerden hangisiyle en doğru şekilde tanımlanır?",
                options=options,
                correct_index=correct_idx,
                explanation=f"{target['term']}: {target['definition']}",
                source=target["source"],
            )
        )
    return QuizResponse(scope=scope, questions=questions)


# ---------------- Public RAG & Study APIs ----------------

def answer_question(
    question: str,
    filename: Optional[str] = None,
    history: Optional[List[ChatMessage]] = None,
) -> ChatResponse:
    _ensure_api_key()
    _ensure_indexed_if_needed(filename)

    counts = get_indexed_file_counts()
    if not counts:
        return ChatResponse(
            answer="Henüz indekslenmiş bir ders notu bulunmuyor. Lütfen sol panelden not yükleyin veya örnek notları indeksleyin.",
            citations=[],
        )

    vs = _get_vectorstore()
    search_kwargs = {"k": 5}
    if filename:
        search_kwargs["filter"] = {"source": filename}

    results = vs.similarity_search_with_score(question, k=search_kwargs["k"], filter=search_kwargs.get("filter"))

    if not results:
        return ChatResponse(
            answer="Seçili notlarda bu soruyla eşleşen bir bilgi parçası bulunamadı.",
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

    if settings.provider == "local":
        return _local_rag_answer(question, results, citations)

    context_str = "\n\n---\n\n".join(context_blocks)

    system_prompt = (
        "Sen bir Kişisel Not Asistanısın (RAG-based PKM). "
        "Görevin, kullanıcının sorusunu YALNIZCA aşağıda verilen ders notu parçalarına dayanarak yanıtlamaktır.\n\n"
        "Kurallar:\n"
        "1. Bağlamda yer almayan bilgileri uydurma veya dışarıdan genel bilgi ekleme. "
        "Eğer notlarda yeterli bilgi yoksa bunu açıkça belirt ('Yüklenen notlarda bu konuya dair yeterli bilgi bulunamadı.').\n"
        "2. Yanıtını açık, anlaşılır ve iyi biçimlendirilmiş Markdown (başlıklar, madde işaretleri, kalın kavramlar) ile yaz.\n"
        "3. Kullandığın bilgilerin sonunda parantez içinde kaynak adını ve bölümünü belirt (ör. `[yapay_zeka_temelleri.md • 4. Büyük Dil Modelleri]`).\n"
        "4. Kullanıcının sorduğu dilde (varsayılan Türkçe) yanıt ver."
    )

    messages = [SystemMessage(content=system_prompt)]
    if history:
        for turn in history[-6:]:
            if turn.role == "user":
                messages.append(HumanMessage(content=turn.content))
            else:
                messages.append(AIMessage(content=turn.content))

    user_prompt = (
        f"DERS NOTU BAĞLAMI:\n{context_str}\n\n"
        f"KULLANICI SORUSU:\n{question}"
    )
    messages.append(HumanMessage(content=user_prompt))

    response = _invoke_llm_with_fallback(messages, temperature=0.2)
    answer_text = _extract_response_text(response).strip()

    return ChatResponse(answer=answer_text, citations=citations)


def _gather_scope_text(filename: Optional[str]) -> tuple[str, str, List[str]]:
    """Collect text and source names for summary/flashcard/quiz generation."""
    if filename:
        text = read_note_full_text(filename)
        if not text.strip():
            raise ValueError(f"'{filename}' dosyası boş.")
        return filename, f"=== KAYNAK: {filename} ===\n{text}", [filename]

    files = list_note_files()
    if not files:
        raise ValueError("notes/ klasöründe hiç not bulunamadı.")

    parts: List[str] = []
    sources: List[str] = []
    for f in files:
        fname = f["filename"]
        try:
            content = read_note_full_text(fname).strip()
            if content:
                sources.append(fname)
                parts.append(f"=== KAYNAK: {fname} ===\n{content}")
        except Exception:
            continue

    if not parts:
        raise ValueError("Notlardan okunabilir metin elde edilemedi.")

    combined = "\n\n".join(parts)
    if len(combined) > 55000:
        combined = combined[:55000] + "\n\n[... kalan metin bağlam sınırı nedeniyle kısaltıldı ...]"
    return "Tüm Notlar", combined, sources


def generate_summary(filename: Optional[str] = None) -> SummaryResponse:
    _ensure_api_key()
    scope, corpus, sources = _gather_scope_text(filename)

    if settings.provider == "local":
        return _local_summary(scope, corpus, sources)

    system_prompt = (
        "Sen uzman bir akademik ders notu editörüsün. Verilen notlardan net, akılda kalıcı, "
        "yapılandırılmış bir çalışma özeti çıkar.\n"
        "Çıktı formatı (Markdown):\n"
        "1. **Genel Bakış**: 2-3 cümlelik ana çerçeve.\n"
        "2. **Anahtar Kavramlar**: En önemli terimler ve kısa tanımları (**kalın** vurgulu maddeler).\n"
        "3. **Bölüm Özetleri / Kritik Noktalar**: Hiyerarşik madde işaretleriyle önemli kurallar, karşılaştırmalar ve formüller/koşullar.\n"
        "4. **Sınav / Tekrar İpuçları**: Dikkat edilmesi gereken 2-3 önemli nokta.\n"
        "Yalnızca verilen notlardaki bilgilere sadık kal ve Türkçe yaz."
    )

    msg = _invoke_llm_with_fallback(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"Lütfen aşağıdaki notları özetle:\n\n{corpus}"),
        ],
        temperature=0.3,
    )
    summary_text = _extract_response_text(msg).strip()
    return SummaryResponse(scope=scope, summary=summary_text, sources=sources)


def generate_flashcards(filename: Optional[str] = None, count: int = 8) -> FlashcardResponse:
    _ensure_api_key()
    scope, corpus, _ = _gather_scope_text(filename)

    if settings.provider == "local":
        return _local_flashcards(scope, corpus, count)

    system_prompt = (
        "Sen bir aktif öğrenme ve flashcard (çalışma kartı) tasarımcısısın. "
        "Verilen ders notlarına dayanarak tam olarak istenen sayıda yüksek kaliteli çalışma kartı üret.\n"
        "YALNIZCA geçerli bir JSON dizisi döndür (ekstra açıklama veya markdown dışında metin yazma). "
        "Her eleman şu alanlara sahip olmalı:\n"
        '- "front": Ön yüz (kısa, net bir kavram veya soru)\n'
        '- "back": Arka yüz (özlü, öğretici cevap veya tanım, 1-3 cümle)\n'
        '- "topic": Kısa konu etiketi (ör. "CPU Zamanlama")\n'
        '- "source": Bilginin alındığı dosya adı\n'
        "Tüm metinleri Türkçe yaz ve sadece verilen notlardaki bilgileri kullan."
    )

    msg = _invoke_llm_with_fallback(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"Aşağıdaki notlardan {count} adet flashcard JSON dizisi üret:\n\n{corpus}"),
        ],
        temperature=0.4,
    )
    parsed = _extract_json_block(_extract_response_text(msg))
    raw_cards = parsed.get("cards", parsed) if isinstance(parsed, dict) else parsed

    cards: List[FlashcardItem] = []
    for item in raw_cards[:count]:
        if isinstance(item, dict) and item.get("front") and item.get("back"):
            cards.append(
                FlashcardItem(
                    front=str(item["front"]).strip(),
                    back=str(item["back"]).strip(),
                    topic=str(item.get("topic") or "Genel").strip(),
                    source=str(item.get("source") or scope).strip(),
                )
            )

    if not cards:
        raise ValueError("Model geçerli flashcard üretemedi. Lütfen tekrar deneyin.")

    return FlashcardResponse(scope=scope, cards=cards)


def generate_quiz(filename: Optional[str] = None, count: int = 5) -> QuizResponse:
    _ensure_api_key()
    scope, corpus, _ = _gather_scope_text(filename)

    if settings.provider == "local":
        return _local_quiz(scope, corpus, count)

    system_prompt = (
        "Sen bir ölçme-değerlendirme uzmanısın. Verilen ders notlarına dayanarak "
        "öğrencinin bilgisini test eden çoktan seçmeli sorular hazırla.\n"
        "YALNIZCA geçerli bir JSON dizisi döndür. Her eleman şu alanları içermeli:\n"
        '- "question": Soru metni\n'
        '- "options": Tam 4 adet şık içeren metin dizisi (A/B/C/D harfi ekleme, sadece şık metni)\n'
        '- "correct_index": Doğru cevabın 0 ile 3 arasındaki tam sayı indeksi\n'
        '- "explanation": Doğru cevabın neden doğru olduğunu notlara dayanarak açıklayan 1-2 cümle\n'
        '- "source": İlgili dosya adı\n'
        "Tüm soruları Türkçe yaz ve yalnızca verilen notlardaki bilgilere dayan."
    )

    msg = _invoke_llm_with_fallback(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"Aşağıdaki notlardan {count} adet çoktan seçmeli soru JSON dizisi üret:\n\n{corpus}"),
        ],
        temperature=0.4,
    )
    parsed = _extract_json_block(_extract_response_text(msg))
    raw_questions = parsed.get("questions", parsed) if isinstance(parsed, dict) else parsed

    questions: List[QuizQuestion] = []
    for item in raw_questions[:count]:
        if not isinstance(item, dict):
            continue
        opts = item.get("options") or []
        if len(opts) != 4:
            continue
        try:
            correct_idx = int(item.get("correct_index", 0))
            if not (0 <= correct_idx <= 3):
                correct_idx = 0
        except (TypeError, ValueError):
            correct_idx = 0

        questions.append(
            QuizQuestion(
                question=str(item.get("question", "")).strip(),
                options=[str(o).strip() for o in opts],
                correct_index=correct_idx,
                explanation=str(item.get("explanation", "")).strip(),
                source=str(item.get("source") or scope).strip(),
            )
        )

    if not questions:
        raise ValueError("Model geçerli quiz soruları üretemedi. Lütfen tekrar deneyin.")

    return QuizResponse(scope=scope, questions=questions)
