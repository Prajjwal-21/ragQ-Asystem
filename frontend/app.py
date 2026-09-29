"""
RAG Q&A System — Streamlit Frontend
A modern chat interface for querying documents using RAG.
"""

import contextlib
import html
import json
import logging
import os
import uuid
from pathlib import PurePath

import requests
import streamlit as st

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
API_URL = os.getenv("API_URL", "http://localhost:8000")
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Page Config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="📚 RAG Q&A System",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS — polished, modern look
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
/* ---- Google Font ---- */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* ---- Global ---- */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ---- Main container ---- */
.main .block-container {
    padding-top: 2rem;
    max-width: 900px;
}

/* ---- Sidebar ---- */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f0c29 0%, #1a1a3e 50%, #24243e 100%);
    color: #e0e0e0;
}
section[data-testid="stSidebar"] .stMarkdown h1,
section[data-testid="stSidebar"] .stMarkdown h2,
section[data-testid="stSidebar"] .stMarkdown h3 {
    color: #ffffff;
}
section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] .stMarkdown li {
    color: #c5c5d2;
}

/* ---- Sidebar buttons: match the dark sidebar so labels stay readable ---- */
section[data-testid="stSidebar"] .stButton > button {
    background: rgba(255, 255, 255, 0.08);
    border: 1px solid rgba(255, 255, 255, 0.18);
}
section[data-testid="stSidebar"] .stButton > button:hover:enabled {
    background: rgba(255, 255, 255, 0.16);
    border-color: #667eea;
}
section[data-testid="stSidebar"] .stButton > button p {
    color: #f0f0ff;
}
section[data-testid="stSidebar"] .stButton > button:disabled p {
    color: #6f6f8a;
}

/* ---- Document card ---- */
.doc-card {
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 10px;
    padding: 0.65rem 0.85rem;
    margin-bottom: 0.5rem;
    transition: background 0.2s ease, transform 0.15s ease;
}
.doc-card:hover {
    background: rgba(255, 255, 255, 0.12);
    transform: translateX(3px);
}
.doc-card .doc-name {
    font-weight: 600;
    font-size: 0.88rem;
    color: #f0f0ff;
}
.doc-card .doc-meta {
    font-size: 0.75rem;
    color: #9b9bb5;
}

/* ---- Source badge ---- */
.source-badge {
    background: linear-gradient(135deg, #667eea, #764ba2);
    color: #fff;
    padding: 0.25rem 0.7rem;
    border-radius: 20px;
    font-size: 0.72rem;
    font-weight: 600;
    display: inline-block;
    margin-bottom: 0.35rem;
}

/* ---- Chat bubbles ---- */
.stChatMessage {
    border-radius: 12px !important;
}

/* ---- Status pill ---- */
.status-online {
    background: #00c853;
    color: #fff;
    padding: 0.2rem 0.65rem;
    border-radius: 20px;
    font-size: 0.72rem;
    font-weight: 600;
}
.status-offline {
    background: #ff1744;
    color: #fff;
    padding: 0.2rem 0.65rem;
    border-radius: 20px;
    font-size: 0.72rem;
    font-weight: 600;
}

/* ---- Title styling ---- */
.main-title {
    font-size: 2.2rem;
    font-weight: 700;
    background: linear-gradient(90deg, #667eea, #764ba2);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0;
}
.main-subtitle {
    color: #888;
    font-size: 1rem;
    margin-top: 0;
}

/* ---- Divider ---- */
.sidebar-divider {
    border: 0;
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(255,255,255,0.15), transparent);
    margin: 1.2rem 0;
}

/* ---- Upload area ---- */
.upload-section-title {
    font-size: 0.95rem;
    font-weight: 600;
    color: #c5c5d2;
    margin-bottom: 0.3rem;
}
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------
def _error_detail(resp: requests.Response) -> str:
    """Extract FastAPI's error ``detail`` from a failed response."""
    try:
        return resp.json().get("detail", resp.text)
    except ValueError:
        return resp.text or f"HTTP {resp.status_code}"


def check_api_health() -> dict | None:
    """Return the /health payload or None when the API is unreachable."""
    try:
        resp = requests.get(f"{API_URL}/health", timeout=5)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException:
        return None


def fetch_documents() -> list[dict]:
    """Return list of indexed documents from the API."""
    try:
        resp = requests.get(f"{API_URL}/documents", timeout=5)
        resp.raise_for_status()
        return resp.json().get("documents", [])
    except requests.RequestException:
        return []


def delete_document(doc_name: str) -> bool:
    """Delete a document by its ID. Returns True on success."""
    try:
        resp = requests.delete(f"{API_URL}/documents/{doc_name}", timeout=10)
        resp.raise_for_status()
        return resp.json().get("success", False)
    except requests.RequestException:
        return False


def upload_file(uploaded_file) -> dict:
    """Upload a file to POST /upload. Returns the JSON response or {"error": ...}."""
    try:
        files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
        resp = requests.post(f"{API_URL}/upload", files=files, timeout=300)
    except requests.RequestException as exc:
        return {"error": f"Connection error: {exc}"}
    if not resp.ok:
        return {"error": _error_detail(resp)}
    return resp.json()


def reset_session() -> None:
    """Forget the conversation on the server and start a new one."""
    # Best effort: a new session ID alone is enough to start fresh.
    with contextlib.suppress(requests.RequestException):
        requests.delete(f"{API_URL}/sessions/{st.session_state.session_id}", timeout=5)
    st.session_state.session_id = str(uuid.uuid4())
    st.session_state.messages = []


def stream_answer(question: str, result: dict):
    """Yield answer tokens from POST /ask/stream as they arrive.

    Stores the cited sources in ``result["sources"]`` and any failure in
    ``result["error"]``, since a generator can only yield the text itself.
    """
    payload = {"question": question, "session_id": st.session_state.session_id}
    try:
        with requests.post(
            f"{API_URL}/ask/stream", json=payload, stream=True, timeout=(5, 300)
        ) as resp:
            if not resp.ok:
                result["error"] = _error_detail(resp)
                return
            # chunk_size=None hands over each token as soon as it is received.
            for line in resp.iter_lines(chunk_size=None):
                if not line:
                    continue
                event = json.loads(line)
                if event["type"] == "sources":
                    result["sources"] = event["sources"]
                elif event["type"] == "token":
                    yield event["content"]
                elif event["type"] == "error":
                    result["error"] = event["detail"]
    except requests.RequestException as exc:
        result["error"] = f"Connection error: {exc}"


def render_sources(sources: list[dict]) -> None:
    """Show the chunks an answer was generated from."""
    if not sources:
        return
    with st.expander(f"📋 Sources ({len(sources)})", expanded=False):
        for idx, src in enumerate(sources, 1):
            doc_name = PurePath(src.get("document") or "Unknown").name
            # PDF pages are stored 0-based; people count from 1.
            page = src.get("page")
            location = f" — page {page + 1}" if page is not None else ""
            st.markdown(
                f'<span class="source-badge">Source {idx}</span>',
                unsafe_allow_html=True,
            )
            st.markdown(f"**📄 {doc_name}**{location}")
            # Quote every line: a bare "> " only covers the first paragraph.
            excerpt = src.get("content", "")[:300] + "…"
            st.markdown("\n".join(f"> {line}" for line in excerpt.splitlines()))


# ═══════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 📚 RAG Q&A System")
    st.markdown(
        "Upload your documents and ask questions — answers are "
        "grounded in **your** data using retrieval-augmented generation."
    )

    st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)

    # ── Document Upload ──────────────────────────────────────────────────
    st.markdown('<p class="upload-section-title">📤 Upload Document</p>', unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Choose a file",
        type=["pdf", "txt", "md"],
        accept_multiple_files=False,
        label_visibility="collapsed",
    )

    upload_clicked = st.button("⬆️ Upload", use_container_width=True, disabled=uploaded_file is None)
    if upload_clicked and uploaded_file is not None:
        with st.spinner("Uploading & processing…"):
            result = upload_file(uploaded_file)
        if "error" in result:
            st.error(f"❌ {result['error']}")
        else:
            st.success(
                f"✅ **{uploaded_file.name}** uploaded — "
                f"{result.get('chunk_count', '?')} chunks indexed."
            )

    st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)

    # ── Indexed Documents ────────────────────────────────────────────────
    st.markdown("### 📄 Indexed Documents")

    documents = fetch_documents()
    if documents:
        for doc in documents:
            col1, col2 = st.columns([4, 1])
            with col1:
                filename = html.escape(doc.get("filename", doc["name"]))
                st.markdown(
                    f'<div class="doc-card">'
                    f'<span class="doc-name">📄 {filename}</span><br>'
                    f'<span class="doc-meta">{doc.get("chunk_count", "?")} chunks</span>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
            with col2:
                if st.button("🗑️", key=f"del_{doc['name']}", help=f"Delete {doc['name']}"):
                    if delete_document(doc["name"]):
                        st.rerun()
                    else:
                        st.error("Delete failed")
    else:
        st.caption("No documents indexed yet. Upload one above ☝️")

    st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)

    # ── Conversation ─────────────────────────────────────────────────────
    if st.button("🧹 New chat", use_container_width=True):
        reset_session()
        st.rerun()

    st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)

    # ── Status ───────────────────────────────────────────────────────────
    st.markdown("### ⚙️ Status")
    st.markdown(f"**API URL:** `{API_URL}`")

    health = check_api_health()
    if health is None:
        st.markdown(
            '<span class="status-offline">● Disconnected</span>',
            unsafe_allow_html=True,
        )
        st.caption("Could not reach the API. Is the server running?")
    else:
        st.markdown(
            '<span class="status-online">● Connected</span>',
            unsafe_allow_html=True,
        )
        st.caption(
            f"LLM: `{health.get('llm_model', 'N/A')}` · "
            f"Embeddings: `{health.get('embedding_model', 'N/A')}` · "
            f"Docs: {health.get('document_count', 0)}"
        )
        if not health.get("ollama_reachable", True):
            st.warning("The API cannot reach Ollama. Start it with `ollama serve`.")
        elif health.get("missing_models"):
            pulls = "\n".join(f"ollama pull {m}" for m in health["missing_models"])
            st.warning(f"Missing Ollama models. Run:\n```\n{pulls}\n```")


# ═══════════════════════════════════════════════════════════════════════════
# MAIN CHAT AREA
# ═══════════════════════════════════════════════════════════════════════════
st.markdown('<p class="main-title">📚 RAG Q&A System</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="main-subtitle">'
    "Upload documents and ask questions — answers are grounded in your data"
    "</p>",
    unsafe_allow_html=True,
)

# ── Display chat history ─────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        render_sources(msg.get("sources", []))

# ── Chat input ───────────────────────────────────────────────────────────
if prompt := st.chat_input("Ask a question about your documents…"):
    st.session_state.messages.append({"role": "user", "content": prompt, "sources": []})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        result: dict = {"sources": [], "error": None}
        answer = st.write_stream(stream_answer(prompt, result))

        if result["error"]:
            st.error(f"⚠️ {result['error']}")
            st.session_state.messages.append(
                {"role": "assistant", "content": f"⚠️ {result['error']}", "sources": []}
            )
        else:
            render_sources(result["sources"])
            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": result["sources"]}
            )
