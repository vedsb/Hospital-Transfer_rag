"""
ingest.py — MIMIC-IV Demo Data Ingestion Pipeline
Converts structured CSVs → text chunks → ChromaDB vector store
"""

import os
import logging
import warnings
from math import exp
from datetime import datetime
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
import chromadb

warnings.filterwarnings("ignore")
load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────
DATA_DIR = Path(__file__).parent / "data" / "hosp"
CHROMA_DIR = Path(__file__).parent / "chroma_db"
COLLECTION_NAME = "hospital_records"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# ─────────────────────────────────────────────
# Time-decay utility
# ─────────────────────────────────────────────
def calculate_time_weight(record_date) -> float:
    """Exponential decay: recent records score higher."""
    try:
        date = pd.to_datetime(record_date, errors="coerce")
        if pd.isna(date):
            return 0.1
        days_old = (datetime.now() - date.to_pydatetime().replace(tzinfo=None)).days
        years_old = max(days_old, 0) / 365.0
        return round(exp(-0.1 * years_old), 3)
    except Exception:
        return 0.1


# ─────────────────────────────────────────────
# Safe CSV reader
# ─────────────────────────────────────────────
def read_csv(filename: str) -> pd.DataFrame:
    path = DATA_DIR / filename
    if not path.exists():
        logger.warning(f"File not found: {path}")
        return pd.DataFrame()
    try:
        df = pd.read_csv(path, low_memory=False)
        logger.info(f"Loaded {filename}: {len(df):,} rows")
        return df
    except Exception as e:
        logger.error(f"Error reading {filename}: {e}")
        return pd.DataFrame()


# ─────────────────────────────────────────────
# Text converters — one per data source
# ─────────────────────────────────────────────
def convert_admissions(df: pd.DataFrame) -> list[dict]:
    records = []
    for _, row in df.iterrows():
        try:
            text = (
                f"Patient {row.get('subject_id', 'UNKNOWN')} admitted on "
                f"{row.get('admittime', 'unknown date')} with "
                f"{row.get('admission_type', 'unknown type')}. "
                f"Discharged on {row.get('dischtime', 'unknown date')}. "
                f"Primary diagnosis: {row.get('diagnosis', 'not recorded')}."
            )
            if len(text.strip()) < 50:
                continue
            records.append({
                "text": text,
                "patient_id": int(row.get("subject_id", 0)),
                "date": str(row.get("admittime", "")),
                "time_weight": calculate_time_weight(row.get("admittime")),
                "source": "admissions",
            })
        except Exception:
            continue
    return records


def convert_patients(df: pd.DataFrame) -> list[dict]:
    records = []
    for _, row in df.iterrows():
        try:
            anchor_year = row.get("anchor_year", "unknown")
            text = (
                f"Patient {row.get('subject_id', 'UNKNOWN')} gender "
                f"{row.get('gender', 'unknown')}, born around {anchor_year}."
            )
            if len(text.strip()) < 50:
                continue
            date_str = f"{anchor_year}-01-01" if pd.notna(anchor_year) else None
            records.append({
                "text": text,
                "patient_id": int(row.get("subject_id", 0)),
                "date": str(anchor_year),
                "time_weight": calculate_time_weight(date_str),
                "source": "patients",
            })
        except Exception:
            continue
    return records


def convert_diagnoses(diag_df: pd.DataFrame, d_icd_df: pd.DataFrame,
                       adm_df: pd.DataFrame) -> list[dict]:
    records = []
    # Build lookup: icd_code → long_title
    icd_lookup = {}
    if not d_icd_df.empty and "icd_code" in d_icd_df.columns:
        icd_lookup = dict(zip(d_icd_df["icd_code"].astype(str),
                               d_icd_df.get("long_title", d_icd_df.get("icd_code", ""))))

    # Build lookup: hadm_id → admittime
    adm_lookup = {}
    if not adm_df.empty and "hadm_id" in adm_df.columns:
        adm_lookup = dict(zip(adm_df["hadm_id"], adm_df.get("admittime", "")))

    for _, row in diag_df.iterrows():
        try:
            icd_code = str(row.get("icd_code", ""))
            description = icd_lookup.get(icd_code, icd_code)
            hadm_id = row.get("hadm_id")
            admittime = adm_lookup.get(hadm_id, "")
            text = (
                f"Patient {row.get('subject_id', 'UNKNOWN')} diagnosed with "
                f"{description} (ICD: {icd_code}) "
                f"during admission {hadm_id}."
            )
            if len(text.strip()) < 50:
                continue
            records.append({
                "text": text,
                "patient_id": int(row.get("subject_id", 0)),
                "date": str(admittime),
                "time_weight": calculate_time_weight(admittime),
                "source": "diagnoses",
            })
        except Exception:
            continue
    return records


def convert_prescriptions(df: pd.DataFrame) -> list[dict]:
    records = []
    for _, row in df.iterrows():
        try:
            text = (
                f"Patient {row.get('subject_id', 'UNKNOWN')} prescribed "
                f"{row.get('drug', 'unknown drug')} "
                f"{row.get('dose_val_rx', '')}{row.get('dose_unit_rx', '')} "
                f"via {row.get('route', 'unknown route')} "
                f"from {row.get('starttime', 'unknown')} to {row.get('stoptime', 'unknown')}."
            )
            if len(text.strip()) < 50:
                continue
            records.append({
                "text": text,
                "patient_id": int(row.get("subject_id", 0)),
                "date": str(row.get("starttime", "")),
                "time_weight": calculate_time_weight(row.get("starttime")),
                "source": "prescriptions",
            })
        except Exception:
            continue
    return records


def convert_labevents(lab_df: pd.DataFrame, d_lab_df: pd.DataFrame) -> list[dict]:
    records = []
    lab_lookup = {}
    if not d_lab_df.empty and "itemid" in d_lab_df.columns:
        lab_lookup = dict(zip(d_lab_df["itemid"], d_lab_df.get("label", "")))

    for _, row in lab_df.iterrows():
        try:
            itemid = row.get("itemid")
            label = lab_lookup.get(itemid, str(itemid))
            value = row.get("value", "")
            valueuom = row.get("valueuom", "")
            # Skip rows with no meaningful value
            if pd.isna(value) or str(value).strip() == "":
                continue
            text = (
                f"Lab result for patient {row.get('subject_id', 'UNKNOWN')}: "
                f"{label} = {value} {valueuom} on {row.get('charttime', 'unknown date')}."
            )
            if len(text.strip()) < 50:
                continue
            records.append({
                "text": text,
                "patient_id": int(row.get("subject_id", 0)),
                "date": str(row.get("charttime", "")),
                "time_weight": calculate_time_weight(row.get("charttime")),
                "source": "labevents",
            })
        except Exception:
            continue
    return records


def convert_omr(df: pd.DataFrame) -> list[dict]:
    records = []
    for _, row in df.iterrows():
        try:
            text = (
                f"Patient {row.get('subject_id', 'UNKNOWN')} vitals on "
                f"{row.get('chartdate', 'unknown date')}: "
                f"{row.get('result_name', 'unknown')} = {row.get('result_value', 'N/A')}."
            )
            if len(text.strip()) < 50:
                continue
            records.append({
                "text": text,
                "patient_id": int(row.get("subject_id", 0)),
                "date": str(row.get("chartdate", "")),
                "time_weight": calculate_time_weight(row.get("chartdate")),
                "source": "omr",
            })
        except Exception:
            continue
    return records


def convert_microbiology(df: pd.DataFrame) -> list[dict]:
    records = []
    for _, row in df.iterrows():
        try:
            org_name = row.get("org_name", "no growth")
            interp = row.get("interpretation", "")
            text = (
                f"Microbiology for patient {row.get('subject_id', 'UNKNOWN')} "
                f"on {row.get('chartdate', 'unknown date')}: "
                f"{row.get('test_name', 'unknown test')} showed "
                f"{org_name} - {interp}."
            )
            if len(text.strip()) < 50:
                continue
            records.append({
                "text": text,
                "patient_id": int(row.get("subject_id", 0)),
                "date": str(row.get("chartdate", "")),
                "time_weight": calculate_time_weight(row.get("chartdate")),
                "source": "microbiology",
            })
        except Exception:
            continue
    return records


def convert_procedures(proc_df: pd.DataFrame, d_icd_df: pd.DataFrame,
                        adm_df: pd.DataFrame) -> list[dict]:
    records = []
    icd_lookup = {}
    if not d_icd_df.empty and "icd_code" in d_icd_df.columns:
        icd_lookup = dict(zip(d_icd_df["icd_code"].astype(str),
                               d_icd_df.get("long_title", d_icd_df.get("icd_code", ""))))

    adm_lookup = {}
    if not adm_df.empty and "hadm_id" in adm_df.columns:
        adm_lookup = dict(zip(adm_df["hadm_id"], adm_df.get("admittime", "")))

    for _, row in proc_df.iterrows():
        try:
            icd_code = str(row.get("icd_code", ""))
            description = icd_lookup.get(icd_code, icd_code)
            hadm_id = row.get("hadm_id")
            admittime = adm_lookup.get(hadm_id, "")
            text = (
                f"Patient {row.get('subject_id', 'UNKNOWN')} underwent procedure "
                f"{description} on admission {hadm_id}."
            )
            if len(text.strip()) < 50:
                continue
            records.append({
                "text": text,
                "patient_id": int(row.get("subject_id", 0)),
                "date": str(admittime),
                "time_weight": calculate_time_weight(admittime),
                "source": "procedures",
            })
        except Exception:
            continue
    return records


def convert_transfers(df: pd.DataFrame) -> list[dict]:
    records = []
    for _, row in df.iterrows():
        try:
            text = (
                f"Patient {row.get('subject_id', 'UNKNOWN')} transferred to "
                f"{row.get('careunit', 'unknown unit')} on {row.get('intime', 'unknown')}, "
                f"discharged from unit {row.get('outtime', 'unknown')}."
            )
            if len(text.strip()) < 50:
                continue
            records.append({
                "text": text,
                "patient_id": int(row.get("subject_id", 0)),
                "date": str(row.get("intime", "")),
                "time_weight": calculate_time_weight(row.get("intime")),
                "source": "transfers",
            })
        except Exception:
            continue
    return records


# ─────────────────────────────────────────────
# ChromaDB helpers
# ─────────────────────────────────────────────
def get_chroma_collection():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    return client, collection, embeddings


def get_embeddings_model():
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


# ─────────────────────────────────────────────
# Main ingestion function (called from main.py)
# ─────────────────────────────────────────────
def ingest_patient(patient_id: int) -> int:
    """
    Ingest all MIMIC-IV records for a single patient_id into ChromaDB.
    Returns the number of chunks stored.
    """
    logger.info(f"Starting ingestion for patient {patient_id}")

    # Load all tables
    adm_df = read_csv("admissions.csv.gz")
    pat_df = read_csv("patients.csv.gz")
    diag_df = read_csv("diagnoses_icd.csv.gz")
    d_icd_df = read_csv("d_icd_diagnoses.csv.gz")
    rx_df = read_csv("prescriptions.csv.gz")
    lab_df = read_csv("labevents.csv.gz")
    d_lab_df = read_csv("d_labitems.csv.gz")
    omr_df = read_csv("omr.csv.gz")
    micro_df = read_csv("microbiologyevents.csv.gz")
    proc_df = read_csv("procedures_icd.csv.gz")
    trans_df = read_csv("transfers.csv.gz")

    # Filter each table to just this patient
    def filter_patient(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty or "subject_id" not in df.columns:
            return pd.DataFrame()
        return df[df["subject_id"] == patient_id].reset_index(drop=True)

    adm_p = filter_patient(adm_df)
    pat_p = filter_patient(pat_df)
    diag_p = filter_patient(diag_df)
    rx_p = filter_patient(rx_df)
    lab_p = filter_patient(lab_df)
    omr_p = filter_patient(omr_df)
    micro_p = filter_patient(micro_df)
    proc_p = filter_patient(proc_df)
    trans_p = filter_patient(trans_df)

    # Convert to text records
    all_records: list[dict] = []
    all_records.extend(convert_admissions(adm_p))
    all_records.extend(convert_patients(pat_p))
    all_records.extend(convert_diagnoses(diag_p, d_icd_df, adm_p))
    all_records.extend(convert_prescriptions(rx_p))
    all_records.extend(convert_labevents(lab_p, d_lab_df))
    all_records.extend(convert_omr(omr_p))
    all_records.extend(convert_microbiology(micro_p))
    all_records.extend(convert_procedures(proc_p, d_icd_df, adm_p))
    all_records.extend(convert_transfers(trans_p))

    if not all_records:
        logger.warning(f"No records found for patient {patient_id}")
        return 0

    logger.info(f"Patient {patient_id}: {len(all_records)} raw records → chunking...")

    # Chunk with RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)

    chunks = []
    metadatas = []
    ids = []

    for i, rec in enumerate(all_records):
        splits = splitter.split_text(rec["text"])
        for j, chunk in enumerate(splits):
            if len(chunk.strip()) < 50:
                continue
            uid = f"p{patient_id}_{rec['source']}_{i}_{j}"
            chunks.append(chunk)
            metadatas.append({
                "patient_id": patient_id,
                "date": rec["date"][:50] if rec["date"] else "",
                "time_weight": rec["time_weight"],
                "source": rec["source"],
            })
            ids.append(uid)

    if not chunks:
        logger.warning(f"No valid chunks for patient {patient_id}")
        return 0

    logger.info(f"Patient {patient_id}: {len(chunks)} chunks to embed & store")

    # Embed and store in ChromaDB
    embed_model = get_embeddings_model()
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    # Remove existing records for this patient (re-index support)
    try:
        existing = collection.get(where={"patient_id": patient_id})
        if existing["ids"]:
            collection.delete(ids=existing["ids"])
            logger.info(f"Removed {len(existing['ids'])} existing chunks for patient {patient_id}")
    except Exception as e:
        logger.warning(f"Could not remove existing records: {e}")

    # Batch embed and upsert (ChromaDB batch limit ~5461)
    BATCH = 500
    for start in range(0, len(chunks), BATCH):
        batch_chunks = chunks[start:start + BATCH]
        batch_meta = metadatas[start:start + BATCH]
        batch_ids = ids[start:start + BATCH]
        embeddings = embed_model.embed_documents(batch_chunks)
        collection.upsert(
            ids=batch_ids,
            documents=batch_chunks,
            embeddings=embeddings,
            metadatas=batch_meta,
        )
    logger.info(f"Patient {patient_id}: ingestion complete — {len(chunks)} chunks stored")
    return len(chunks)


def get_all_patient_ids() -> list[int]:
    """Return sorted list of all subject_ids from patients.csv.gz."""
    df = read_csv("patients.csv.gz")
    if df.empty or "subject_id" not in df.columns:
        return []
    return sorted(df["subject_id"].dropna().astype(int).tolist())


if __name__ == "__main__":
    ids = get_all_patient_ids()
    logger.info(f"Found {len(ids)} patients: {ids[:10]}...")
    # Ingest first patient as a smoke-test
    if ids:
        count = ingest_patient(ids[0])
        logger.info(f"Smoke test: patient {ids[0]} → {count} chunks")
