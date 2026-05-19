"""
main.py — FastAPI server exposing the Hospital Transfer RAG System.
"""

import logging
import warnings
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from ingest import ingest_patient, get_all_patient_ids
from rag import ask

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# App lifecycle
# ─────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Hospital Transfer RAG API starting up...")
    yield
    logger.info("API shutting down.")


app = FastAPI(
    title="Hospital Transfer RAG System",
    description="RAG-powered patient record retrieval using MIMIC-IV Demo data and Gemini",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────
# Request / Response models
# ─────────────────────────────────────────────
class AskRequest(BaseModel):
    patient_id: int
    question: str


class SourceItem(BaseModel):
    date: str
    source: str
    time_weight: float


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceItem]
    cached: bool


class IndexResponse(BaseModel):
    status: str
    patient_id: int
    chunks: int


# ─────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────

@app.get("/health")
async def health():
    """Health check."""
    return {"status": "ok", "service": "Hospital Transfer RAG System"}


@app.get("/patients")
async def list_patients():
    """Return list of all patient IDs from the dataset."""
    try:
        ids = get_all_patient_ids()
        return {"patient_ids": ids, "total": len(ids)}
    except Exception as e:
        logger.error(f"/patients error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/transfer/{patient_id}", response_model=IndexResponse)
async def index_patient(patient_id: int):
    """
    Index all records for a given patient_id into ChromaDB.
    Safe to call multiple times (re-indexes).
    """
    try:
        logger.info(f"Indexing patient {patient_id}...")
        chunk_count = ingest_patient(patient_id)
        if chunk_count == 0:
            raise HTTPException(
                status_code=404,
                detail=f"No records found for patient {patient_id}. "
                       "Ensure data files are present in data/hosp/."
            )
        return IndexResponse(status="indexed", patient_id=patient_id, chunks=chunk_count)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"/transfer/{patient_id} error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ask", response_model=AskResponse)
async def ask_question(req: AskRequest):
    """
    Answer a question about a specific patient using the RAG pipeline.
    """
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        result = ask(patient_id=req.patient_id, question=req.question)
        return AskResponse(
            answer=result["answer"],
            sources=[SourceItem(**s) for s in result["sources"]],
            cached=result["cached"],
        )
    except ValueError as e:
        # API key not configured
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.error(f"/ask error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
