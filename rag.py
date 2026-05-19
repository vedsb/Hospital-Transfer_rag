"""
rag.py — Retrieval-Augmented Generation core
Handles semantic retrieval, time-decay reranking, and caching.
NO LLM calls during compression — only 1 Gemini call per question.
"""

import os
import time
import logging
import warnings
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

warnings.filterwarnings("ignore")
load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────
CHROMA_DIR = Path(__file__).parent / "chroma_db"
COLLECTION_NAME = "hospital_records"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GEMINI_MODEL = "gemini-2.5-flash-lite"  # non-thinking, full output
RETRIEVE_K = 15          # larger pool for broad questions
TOP_K_AFTER_RERANK = 8   # keep more chunks for summaries

# Short-answer prompt (specific factual questions)
PROMPT_SHORT = """You are a medical assistant helping doctors review patient records.

Patient Records:
{context}

Doctor Question: {question}

Instructions:
- Answer concisely in 2-4 sentences
- Include dates and values when available
- Flag records older than 5 years as [Historical]
- Only use the provided records
- If not found say: "Not found in available records"

Answer:"""

# Summary prompt (broad history / overview questions)
PROMPT_SUMMARY = """You are a medical assistant helping doctors review a transferred patient's full history.

Patient Records:
{context}

Doctor Question: {question}

Instructions:
- Provide a thorough structured summary
- Use sections: Admissions, Diagnoses, Medications, Lab Results, Transfers (only include sections with data)
- Include all relevant dates and values
- Flag records older than 5 years as [Historical]
- Only use the provided records
- If information is missing say so briefly

Answer:"""

SUMMARY_KEYWORDS = {
    "summary", "history", "overview", "overall", "everything",
    "all", "tell me about", "describe", "condition", "background"
}

def _pick_prompt(question: str) -> str:
    q_lower = question.lower()
    if any(kw in q_lower for kw in SUMMARY_KEYWORDS):
        return PROMPT_SUMMARY
    return PROMPT_SHORT


# ─────────────────────────────────────────────
# Lazy singletons
# ─────────────────────────────────────────────
_embeddings = None
_chroma_client = None
_chroma_collection = None
_llm = None


def _get_embeddings():
    global _embeddings
    if _embeddings is None:
        from langchain_huggingface import HuggingFaceEmbeddings
        _embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL)
    return _embeddings


def _get_collection():
    global _chroma_client, _chroma_collection
    if _chroma_collection is None:
        import chromadb
        _chroma_client = chromadb.PersistentClient(
            path=str(CHROMA_DIR))
        _chroma_collection = _chroma_client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
    return _chroma_collection


def _get_llm():
    """Returns a native google.generativeai GenerativeModel (avoids langchain token cap)."""
    global _llm
    if _llm is None:
        import google.generativeai as genai
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key or api_key == "your_gemini_key_here":
            raise ValueError(
                "GOOGLE_API_KEY not set. Add it to .env"
            )
        genai.configure(api_key=api_key)
        _llm = genai.GenerativeModel(GEMINI_MODEL)
    return _llm


# ─────────────────────────────────────────────
# Context builder — NO LLM call, completely free
# ─────────────────────────────────────────────
def build_context(chunks: list[str]) -> str:
    """
    Simple concatenation with truncation.
    No Gemini call — saves tokens.
    """
    if not chunks:
        return ""
    raw = "\n---\n".join(chunks)
    return raw[:4000]  # higher limit for summary questions


# ─────────────────────────────────────────────
# Core answer function
# ─────────────────────────────────────────────
@lru_cache(maxsize=100)
def _cached_answer(patient_id: int, question: str) -> dict:
    """Cached retrieval + generation."""
    return _answer_uncached(patient_id, question)


def _answer_uncached(patient_id: int, question: str) -> dict:
    """Full RAG pipeline — only 1 Gemini call per question."""
    collection = _get_collection()
    embed_model = _get_embeddings()

    # ── Step 1: Embed question (local, free) ──
    q_vec = embed_model.embed_query(question)

    # ── Step 2: ChromaDB retrieval filtered by patient ──
    try:
        results = collection.query(
            query_embeddings=[q_vec],
            n_results=RETRIEVE_K,
            where={"patient_id": patient_id},
            include=["documents", "metadatas", "distances"],
        )
    except Exception as e:
        logger.error(f"ChromaDB query failed: {e}")
        return {
            "answer": "Not found in available records",
            "sources": [],
            "cached": False,
        }

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    if not docs:
        return {
            "answer": "Not found in available records — no records indexed for this patient.",
            "sources": [],
            "cached": False,
        }

    # ── Step 3: Time-decay reranking (free) ──
    scored = []
    for doc, meta, dist in zip(docs, metas, distances):
        semantic_score = max(0.0, 1.0 - float(dist))
        time_weight = float(meta.get("time_weight", 0.1))
        final_score = (0.7 * semantic_score) + (0.3 * time_weight)
        scored.append((final_score, doc, meta))

    scored.sort(key=lambda x: x[0], reverse=True)
    top = scored[:TOP_K_AFTER_RERANK]

    top_docs = [t[1] for t in top]
    top_metas = [t[2] for t in top]

    # ── Step 4: Build context (free, no LLM) ──
    context = build_context(top_docs)

    # ── Step 5: Single Gemini call for final answer ──
    template = _pick_prompt(question)
    prompt = template.format(
        context=context,
        question=question)
    try:
        import google.generativeai as genai
        llm = _get_llm()
        time.sleep(1)   # gentle rate limit guard
        response = llm.generate_content(
            prompt,
            generation_config=genai.GenerationConfig(
                temperature=0.1,
            )
        )
        answer = response.text.strip()
        logger.info(f"Answer generated for patient {patient_id}")
    except Exception as e:
        logger.error(f"Gemini call failed: {e}")
        try:
            time.sleep(5)
            import google.generativeai as genai
            response = _get_llm().generate_content(
                prompt,
                generation_config=genai.GenerationConfig(
                    temperature=0.1
                )
            )
            answer = response.text.strip()
        except Exception as e2:
            logger.error(f"Gemini retry failed: {e2}")
            answer = "Error generating answer. Please try again."

    # ── Step 6: Build sources for UI ──
    sources = []
    for meta in top_metas:
        sources.append({
            "date": meta.get("date", "unknown"),
            "source": meta.get("source", "unknown"),
            "time_weight": float(meta.get("time_weight", 0.1)),
        })

    return {
        "answer": answer,
        "sources": sources,
        "cached": False,
    }


# ─────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────
def ask(patient_id: int, question: str) -> dict:
    """
    Main entry point.
    Returns {"answer": str, "sources": list, "cached": bool}
    1 Gemini call per unique question.
    Cached questions = 0 Gemini calls.
    """
    if not question or not question.strip():
        return {
            "answer": "Please provide a valid question.",
            "sources": [],
            "cached": False,
        }

    cache_info_before = _cached_answer.cache_info()
    result = _cached_answer(patient_id, question.strip().lower())
    cache_info_after = _cached_answer.cache_info()

    was_cached = cache_info_after.hits > cache_info_before.hits
    result = dict(result)
    result["cached"] = was_cached

    logger.info(
        f"Patient {patient_id} | "
        f"Cached: {was_cached} | "
        f"Cache stats: {cache_info_after}"
    )
    return result