# Hospital Transfer RAG System

A production-ready Retrieval-Augmented Generation (RAG) system for hospital patient transfer records, built on MIMIC-IV Clinical Database Demo, Google Gemini 1.5 Flash (free tier), and locally-run sentence embeddings.

---

## 📁 Project Structure

```
hospital_rag/
├── data/
│   └── hosp/               ← place your .csv.gz files here
│       ├── admissions.csv.gz
│       ├── patients.csv.gz
│       ├── diagnoses_icd.csv.gz
│       ├── d_icd_diagnoses.csv.gz
│       ├── prescriptions.csv.gz
│       ├── labevents.csv.gz
│       ├── d_labitems.csv.gz
│       ├── omr.csv.gz
│       ├── microbiologyevents.csv.gz
│       ├── procedures_icd.csv.gz
│       └── transfers.csv.gz
├── chroma_db/              ← auto-created vector store
├── ingest.py               ← data pipeline: CSV → text → ChromaDB
├── rag.py                  ← retrieval, reranking, Gemini generation
├── main.py                 ← FastAPI server
├── app.py                  ← Streamlit UI
├── requirements.txt
├── .env
└── README.md
```

---

## ⚡ Quick Start

### 1 — Install dependencies

```bash
cd hospital_rag
pip install -r requirements.txt
```

### 2 — Get a free Gemini API key

Visit: https://aistudio.google.com/apikey  
Create a key and copy it.

### 3 — Configure `.env`

Edit `hospital_rag/.env`:
```
GOOGLE_API_KEY=your_actual_key_here
```

### 4 — Download MIMIC-IV Demo data (free, no login required)

Go to: https://physionet.org/content/mimic-iv-demo/2.2/  
Download the ZIP and extract the `hosp/` folder contents into `hospital_rag/data/hosp/`.

You need these 11 files (all `.csv.gz`):
- admissions.csv.gz
- patients.csv.gz
- diagnoses_icd.csv.gz
- d_icd_diagnoses.csv.gz
- prescriptions.csv.gz
- labevents.csv.gz
- d_labitems.csv.gz
- omr.csv.gz
- microbiologyevents.csv.gz
- procedures_icd.csv.gz
- transfers.csv.gz

### 5 — Run the system

**Terminal 1 — FastAPI backend:**
```bash
cd hospital_rag
uvicorn main:app --reload
```

**Terminal 2 — Streamlit frontend:**
```bash
cd hospital_rag
streamlit run app.py
```

Open your browser at: **http://localhost:8501**

---

## 🖥️ Usage

1. **Select a patient** from the dropdown in the sidebar (populated from `patients.csv.gz`)
2. **Click "Load Patient Records"** — this indexes all clinical data for the selected patient into ChromaDB
3. **Ask any clinical question** in the chat box (or click a suggested question)
4. The system returns a **max 3-sentence answer** with source citations showing:
   - Date of record
   - Data source (admission, lab, prescription, etc.)
   - Time-decay weight (`✓ Recent` vs `⚠️ Historical`)

---

## 🔌 API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Health check |
| GET | `/patients` | List all patient IDs |
| POST | `/transfer/{patient_id}` | Index all records for a patient |
| POST | `/ask` | Ask a question about a patient |

### POST `/ask` — Request body:
```json
{
  "patient_id": 10000032,
  "question": "What medications was this patient taking?"
}
```

### POST `/ask` — Response:
```json
{
  "answer": "Patient 10000032 was prescribed Metoprolol 25mg...",
  "sources": [
    {"date": "2180-05-03", "source": "prescriptions", "time_weight": 0.043},
    {"date": "2180-05-01", "source": "labevents", "time_weight": 0.043}
  ],
  "cached": false
}
```

---

## 🏗️ Architecture

```
User Question
      │
      ▼
[Streamlit UI] ──HTTP──► [FastAPI]
                              │
                              ├── POST /transfer/{id}
                              │        └── [ingest.py]
                              │              ├── Load CSVs (pandas)
                              │              ├── Join lookup tables
                              │              ├── Convert rows → text
                              │              ├── Calculate time_weight
                              │              ├── Chunk (size=200, overlap=20)
                              │              └── Store in ChromaDB
                              │
                              └── POST /ask
                                       └── [rag.py]
                                             ├── Embed query (MiniLM local)
                                             ├── ChromaDB filter by patient_id
                                             ├── Retrieve k=6 chunks
                                             ├── Rerank: 0.7×semantic + 0.3×time
                                             ├── Take top 3
                                             ├── Compress with Gemini
                                             ├── Generate answer (Gemini 1.5 Flash)
                                             └── Return + cache (lru_cache)
```

---

## ⚙️ How It Works

### Time-Decay Weighting
Recent records score higher using exponential decay:
```python
weight = exp(-0.1 * years_old)
```
- Record from 2024 → weight ≈ 0.90
- Record from 2019 → weight ≈ 0.60  
- Record from 2010 → weight ≈ 0.22

### Reranking Formula
```
final_score = (0.7 × semantic_similarity) + (0.3 × time_weight)
```

### Free Tier Compliance
- Embeddings: 100% local (`all-MiniLM-L6-v2`)
- LLM: Gemini 1.5 Flash free tier (15 req/min)
- `time.sleep(2)` between all Gemini calls
- LRU cache avoids duplicate API calls
- Max 3-sentence answers minimize token usage

---

## 🛠️ Troubleshooting

| Issue | Fix |
|-------|-----|
| `API Offline` banner | Run `uvicorn main:app --reload` in terminal |
| `No records found` | Ensure CSV.GZ files are in `data/hosp/` |
| `GOOGLE_API_KEY not set` | Add key to `.env` file |
| Slow first load | Embedding model downloads on first run (~90MB) |
| Rate limit error | Built-in `time.sleep(2)` guards handle this automatically |
| ChromaDB error | Delete `chroma_db/` folder and re-index |

---

## 📄 License

MIMIC-IV Demo data is subject to PhysioNet's Data Use Agreement.
