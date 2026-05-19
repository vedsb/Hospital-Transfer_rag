"""
app.py — Streamlit UI for Hospital Transfer RAG System
"""

import time
import requests
import streamlit as st

# ─────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Hospital Transfer RAG System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_BASE = "http://localhost:8000"

# ─────────────────────────────────────────────
# Custom CSS — premium dark medical UI
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Root variables ── */
:root {
    --bg-primary: #0a0e1a;
    --bg-secondary: #111827;
    --bg-card: #1a2235;
    --bg-hover: #1e2d47;
    --accent: #3b82f6;
    --accent-glow: rgba(59,130,246,0.25);
    --accent-green: #10b981;
    --accent-amber: #f59e0b;
    --accent-red: #ef4444;
    --text-primary: #f1f5f9;
    --text-secondary: #94a3b8;
    --text-muted: #64748b;
    --border: rgba(59,130,246,0.15);
    --border-hover: rgba(59,130,246,0.4);
    --radius: 12px;
    --radius-sm: 8px;
}

/* ── Global reset ── */
html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    background-color: var(--bg-primary) !important;
    color: var(--text-primary) !important;
}

/* ── Main container ── */
.main .block-container {
    background: var(--bg-primary);
    padding: 2rem 2.5rem;
    max-width: 1100px;
}

/* ── Header ── */
.rag-header {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 50%, #0f172a 100%);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
    box-shadow: 0 4px 40px rgba(59,130,246,0.1);
}
.rag-header::before {
    content: '';
    position: absolute;
    top: -50%;
    left: -50%;
    width: 200%;
    height: 200%;
    background: radial-gradient(circle at 60% 40%, rgba(59,130,246,0.08) 0%, transparent 60%);
    pointer-events: none;
}
.rag-header h1 {
    font-size: 2rem;
    font-weight: 700;
    background: linear-gradient(135deg, #60a5fa, #a78bfa, #34d399);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0 0 0.4rem 0;
}
.rag-header p {
    color: var(--text-secondary);
    font-size: 0.95rem;
    margin: 0;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: var(--bg-secondary) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] .block-container {
    padding: 1.5rem 1rem;
}
.sidebar-title {
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    color: var(--text-muted);
    text-transform: uppercase;
    margin-bottom: 1rem;
}

/* ── Selectbox & inputs ── */
[data-baseweb="select"] > div,
[data-testid="stSelectbox"] > div > div {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text-primary) !important;
}
[data-testid="stTextInput"] input,
[data-testid="stChatInput"] textarea {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text-primary) !important;
}
[data-testid="stTextInput"] input:focus,
[data-testid="stChatInput"] textarea:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px var(--accent-glow) !important;
}

/* ── Buttons ── */
[data-testid="stButton"] > button {
    background: linear-gradient(135deg, #3b82f6, #6366f1) !important;
    color: white !important;
    border: none !important;
    border-radius: var(--radius-sm) !important;
    font-weight: 600 !important;
    padding: 0.6rem 1.4rem !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 2px 12px rgba(99,102,241,0.3) !important;
}
[data-testid="stButton"] > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 20px rgba(99,102,241,0.45) !important;
}

/* ── Answer card ── */
.answer-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-left: 4px solid var(--accent);
    border-radius: var(--radius);
    padding: 1.5rem;
    margin: 1.2rem 0;
    box-shadow: 0 2px 20px rgba(0,0,0,0.3);
    animation: fadeSlideIn 0.35s ease;
}
.answer-card.cached {
    border-left-color: var(--accent-green);
}
.answer-label {
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--accent);
    margin-bottom: 0.7rem;
    display: flex;
    align-items: center;
    gap: 0.4rem;
}
.answer-card.cached .answer-label {
    color: var(--accent-green);
}
.answer-text {
    font-size: 1rem;
    line-height: 1.75;
    color: var(--text-primary);
}

/* ── Source tags ── */
.sources-header {
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    color: var(--text-muted);
    text-transform: uppercase;
    margin: 1.2rem 0 0.6rem;
}
.source-tag {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 0.35rem 0.9rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    color: var(--text-secondary);
    margin: 0.25rem 0.25rem 0.25rem 0;
    transition: border-color 0.2s;
}
.source-tag:hover {
    border-color: var(--border-hover);
}
.source-tag.recent {
    border-color: rgba(16,185,129,0.4);
    color: #6ee7b7;
}
.source-tag.historical {
    border-color: rgba(245,158,11,0.4);
    color: #fcd34d;
}

/* ── Metric cards ── */
.metric-row {
    display: flex;
    gap: 1rem;
    margin: 1rem 0;
}
.metric-card {
    flex: 1;
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1rem 1.2rem;
    text-align: center;
}
.metric-value {
    font-size: 1.6rem;
    font-weight: 700;
    color: var(--accent);
}
.metric-label {
    font-size: 0.75rem;
    color: var(--text-muted);
    margin-top: 0.2rem;
}

/* ── Status pills ── */
.pill {
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
    padding: 0.25rem 0.8rem;
    border-radius: 20px;
    font-size: 0.78rem;
    font-weight: 600;
}
.pill-green { background: rgba(16,185,129,0.15); color: #34d399; }
.pill-blue { background: rgba(59,130,246,0.15); color: #60a5fa; }
.pill-amber { background: rgba(245,158,11,0.15); color: #fbbf24; }

/* ── Chat history ── */
.chat-bubble {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 0.9rem 1.2rem;
    margin-bottom: 0.8rem;
    animation: fadeSlideIn 0.3s ease;
}
.chat-bubble.user-bubble {
    border-left: 3px solid var(--accent);
}
.chat-bubble.bot-bubble {
    border-left: 3px solid var(--accent-green);
}
.bubble-role {
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-bottom: 0.4rem;
}

/* ── Divider ── */
.section-divider {
    border: none;
    border-top: 1px solid var(--border);
    margin: 1.5rem 0;
}

/* ── Spinner override ── */
[data-testid="stSpinner"] {
    color: var(--accent) !important;
}

/* ── Animations ── */
@keyframes fadeSlideIn {
    from { opacity: 0; transform: translateY(8px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes pulse {
    0%, 100% { opacity: 1; }
    50%       { opacity: 0.5; }
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: var(--bg-secondary); }
::-webkit-scrollbar-thumb { background: var(--border-hover); border-radius: 3px; }

/* ── Hide Streamlit branding ── */
#MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Session state init
# ─────────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "indexed_patient" not in st.session_state:
    st.session_state.indexed_patient = None
if "chunk_count" not in st.session_state:
    st.session_state.chunk_count = 0
if "patient_ids" not in st.session_state:
    st.session_state.patient_ids = []


# ─────────────────────────────────────────────
# API helpers
# ─────────────────────────────────────────────
def fetch_patients() -> list[int]:
    try:
        r = requests.get(f"{API_BASE}/patients", timeout=10)
        r.raise_for_status()
        return r.json().get("patient_ids", [])
    except Exception as e:
        st.error(f"Cannot reach API server: {e}")
        return []


def index_patient(pid: int) -> dict:
    try:
        r = requests.post(f"{API_BASE}/transfer/{pid}", timeout=300)
        r.raise_for_status()
        return r.json()
    except requests.HTTPError as e:
        detail = e.response.json().get("detail", str(e)) if e.response else str(e)
        return {"error": detail}
    except Exception as e:
        return {"error": str(e)}


def ask_question(pid: int, question: str) -> dict:
    try:
        r = requests.post(
            f"{API_BASE}/ask",
            json={"patient_id": pid, "question": question},
            timeout=120,
        )
        r.raise_for_status()
        return r.json()
    except requests.HTTPError as e:
        detail = e.response.json().get("detail", str(e)) if e.response else str(e)
        return {"error": detail}
    except Exception as e:
        return {"error": str(e)}


def check_api() -> bool:
    try:
        r = requests.get(f"{API_BASE}/health", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


# ─────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────
st.markdown("""
<div class="rag-header">
    <h1>🏥 Hospital Transfer RAG System</h1>
    <p>AI-powered clinical record retrieval · MIMIC-IV Demo · Gemini 1.5 Flash · Local Embeddings</p>
</div>
""", unsafe_allow_html=True)

# API status badge
api_ok = check_api()
if api_ok:
    st.markdown('<span class="pill pill-green">● API Online</span>', unsafe_allow_html=True)
else:
    st.markdown(
        '<span class="pill pill-amber">⚠ API Offline — start uvicorn main:app --reload</span>',
        unsafe_allow_html=True,
    )
    st.stop()


# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🔧 Patient Setup")
    st.markdown('<div class="sidebar-title">Select Patient</div>', unsafe_allow_html=True)

    # Load patient list on first run
    if not st.session_state.patient_ids:
        with st.spinner("Loading patient list..."):
            st.session_state.patient_ids = fetch_patients()

    if not st.session_state.patient_ids:
        st.error("No patients found. Make sure data files are in data/hosp/")
        st.stop()

    selected_pid = st.selectbox(
        "Patient ID",
        options=st.session_state.patient_ids,
        format_func=lambda x: f"Patient {x}",
        key="patient_select",
        label_visibility="collapsed",
    )

    st.markdown("")

    if st.button("⚡ Load Patient Records", use_container_width=True):
        with st.spinner(f"Indexing records for Patient {selected_pid}..."):
            result = index_patient(selected_pid)

        if "error" in result:
            st.error(f"❌ {result['error']}")
        else:
            st.session_state.indexed_patient = selected_pid
            st.session_state.chunk_count = result.get("chunks", 0)
            st.session_state.chat_history = []
            st.success(f"✅ Records loaded for Patient {selected_pid}")

    # Status panel
    if st.session_state.indexed_patient:
        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
        st.markdown("**Active Patient**")
        st.markdown(
            f'<span class="pill pill-blue">🧑‍⚕️ Patient {st.session_state.indexed_patient}</span>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<span class="pill pill-green">📦 {st.session_state.chunk_count:,} chunks indexed</span>',
            unsafe_allow_html=True,
        )
        st.markdown("")

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
    st.markdown("**ℹ️ About**")
    st.caption(
        "Records are embedded with `all-MiniLM-L6-v2` locally. "
        "Answers use Gemini 1.5 Flash with time-decay reranking."
    )

    if st.session_state.chat_history:
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()


# ─────────────────────────────────────────────
# Main chat interface
# ─────────────────────────────────────────────
if not st.session_state.indexed_patient:
    st.markdown("""
    <div style="text-align:center;padding:3rem 1rem;color:#64748b;">
        <div style="font-size:3rem;margin-bottom:1rem;">👈</div>
        <div style="font-size:1.1rem;font-weight:500;color:#94a3b8;">
            Select a patient and click <b style="color:#60a5fa">Load Patient Records</b> to begin
        </div>
        <div style="margin-top:0.5rem;font-size:0.9rem;">
            Records will be indexed into the vector store for semantic search
        </div>
    </div>
    """, unsafe_allow_html=True)
else:
    # ── Chat history display ──
    if st.session_state.chat_history:
        st.markdown("### 💬 Conversation")
        for entry in st.session_state.chat_history:
            # User bubble
            st.markdown(f"""
            <div class="chat-bubble user-bubble">
                <div class="bubble-role">🧑‍⚕️ Doctor</div>
                <div>{entry['question']}</div>
            </div>
            """, unsafe_allow_html=True)

            # Bot answer
            cached_class = "cached" if entry.get("cached") else ""
            cached_label = "⚡ Cached" if entry.get("cached") else "🤖 AI Answer"
            label_color = "cached" if entry.get("cached") else ""

            st.markdown(f"""
            <div class="answer-card {cached_class}">
                <div class="answer-label {label_color}">{cached_label}</div>
                <div class="answer-text">{entry['answer']}</div>
            </div>
            """, unsafe_allow_html=True)

            # Sources
            if entry.get("sources"):
                st.markdown('<div class="sources-header">📎 Sources</div>', unsafe_allow_html=True)
                tags_html = ""
                for s in entry["sources"]:
                    date_str = s.get("date", "unknown")[:10] if s.get("date") else "unknown"
                    src = s.get("source", "unknown")
                    tw = float(s.get("time_weight", 0.1))
                    if tw >= 0.5:
                        tag_cls = "recent"
                        badge = "✓ Recent"
                    else:
                        tag_cls = "historical"
                        badge = "⚠️ Historical"
                    tags_html += (
                        f'<span class="source-tag {tag_cls}">'
                        f'{date_str} | {src} | weight: {tw:.2f} {badge}'
                        f'</span>'
                    )
                st.markdown(tags_html, unsafe_allow_html=True)

            st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    # ── Chat input ──
    st.markdown(f"### 🔍 Ask About Patient {st.session_state.indexed_patient}")
    question = st.chat_input(
        placeholder="Ask about diagnoses, medications, lab results, transfers...",
        key="chat_input",
    )

    # Suggested questions
    st.markdown('<div style="margin-bottom:0.5rem;">', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    suggestions = [
        "What are the primary diagnoses?",
        "List all medications prescribed.",
        "What lab results are available?",
    ]
    for col, suggestion in zip([col1, col2, col3], suggestions):
        with col:
            if st.button(suggestion, use_container_width=True, key=f"sug_{suggestion}"):
                question = suggestion
    st.markdown("</div>", unsafe_allow_html=True)

    # ── Process question ──
    if question:
        with st.spinner("🔍 Searching records and generating answer..."):
            start_t = time.time()
            result = ask_question(st.session_state.indexed_patient, question)
            elapsed = time.time() - start_t

        if "error" in result:
            st.error(f"❌ {result['error']}")
        else:
            # Add to history
            entry = {
                "question": question,
                "answer": result.get("answer", ""),
                "sources": result.get("sources", []),
                "cached": result.get("cached", False),
                "elapsed": round(elapsed, 2),
            }
            st.session_state.chat_history.append(entry)

            # Show metrics
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                st.metric("⏱️ Response Time", f"{elapsed:.1f}s")
            with col_b:
                st.metric("📎 Sources Found", len(result.get("sources", [])))
            with col_c:
                st.metric("⚡ Cache Hit", "Yes" if result.get("cached") else "No")

            st.rerun()
