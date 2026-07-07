"""
RAG Q&A System — Streamlit Frontend
A modern chat interface for querying documents using RAG.
"""

import streamlit as st
import requests
import uuid
import os
import logging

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
# Helper: API health check
# ---------------------------------------------------------------------------
def check_api_health() -> dict | None:
    """Return the /health payload or None on failure."""
    try:
        resp = requests.get(f"{API_URL}/health", timeout=5)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Helper: Fetch documents
# ---------------------------------------------------------------------------
def fetch_documents() -> list[dict]:
    """Return list of indexed documents from the API."""
    try:
        resp = requests.get(f"{API_URL}/documents", timeout=5)
        resp.raise_for_status()
        return resp.json().get("documents", [])
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Helper: Delete document
# ---------------------------------------------------------------------------
def delete_document(doc_name: str) -> bool:
    """Delete a document by name. Returns True on success."""
    try:
        resp = requests.delete(f"{API_URL}/documents/{doc_name}", timeout=10)
        resp.raise_for_status()
        return resp.json().get("success", False)
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Helper: Upload file
# ---------------------------------------------------------------------------
def upload_file(uploaded_file) -> dict | None:
    """Upload a file to POST /upload. Returns JSON response or None."""
    try:
        files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
        resp = requests.post(f"{API_URL}/upload", files=files, timeout=60)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.HTTPError as exc:
        try:
            detail = exc.response.json().get("detail", str(exc))
        except Exception:
            detail = str(exc)
        return {"error": detail}
    except Exception as exc:
        return {"error": f"Connection error: {exc}"}


# ---------------------------------------------------------------------------
# Helper: Ask question
# ---------------------------------------------------------------------------
def ask_question(question: str) -> dict | None:
    """Send a question to POST /ask. Returns JSON response or None."""
    try:
        payload = {"question": question, "session_id": st.session_state.session_id}
        resp = requests.post(f"{API_URL}/ask", json=payload, timeout=120)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.HTTPError as exc:
        try:
            detail = exc.response.json().get("detail", str(exc))
        except Exception:
            detail = str(exc)
        return {"error": detail}
    except Exception as exc:
        return {"error": f"Connection error: {exc}"}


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

    if st.button("⬆️ Upload", use_container_width=True, disabled=uploaded_file is None):
        if uploaded_file is not None:
            with st.spinner("Uploading & processing…"):
                result = upload_file(uploaded_file)
            if result and "error" not in result:
                st.success(
                    f"✅ **{uploaded_file.name}** uploaded — "
                    f"{result.get('chunk_count', '?')} chunks indexed."
                )
            elif result:
                st.error(f"❌ {result['error']}")
            else:
                st.error("❌ Upload failed — could not reach the API.")

    st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)

    # ── Indexed Documents ────────────────────────────────────────────────
    st.markdown("### 📄 Indexed Documents")

    documents = fetch_documents()
    if documents:
        for doc in documents:
            col1, col2 = st.columns([4, 1])
            with col1:
                st.markdown(
                    f'<div class="doc-card">'
                    f'<span class="doc-name">📄 {doc["name"]}</span><br>'
                    f'<span class="doc-meta">{doc.get("chunk_count", "?")} chunks</span>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
            with col2:
                if st.button("🗑️", key=f"del_{doc['name']}", help=f"Delete {doc['name']}"):
                    if delete_document(doc["name"]):
                        st.success(f"Deleted **{doc['name']}**")
                        st.rerun()
                    else:
                        st.error("Delete failed")
    else:
        st.caption("No documents indexed yet. Upload one above ☝️")

    st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)

    # ── Settings / Status ────────────────────────────────────────────────
    st.markdown("### ⚙️ Settings")
    st.markdown(f"**API URL:** `{API_URL}`")

    health = check_api_health()
    if health:
        st.markdown(
            '<span class="status-online">● Connected</span>',
            unsafe_allow_html=True,
        )
        st.caption(
            f"LLM: `{health.get('llm_model', 'N/A')}` · "
            f"Embeddings: `{health.get('embedding_model', 'N/A')}` · "
            f"Docs: {health.get('document_count', 0)}"
        )
    else:
        st.markdown(
            '<span class="status-offline">● Disconnected</span>',
            unsafe_allow_html=True,
        )
        st.caption("Could not reach the API. Is the server running?")


# ═══════════════════════════════════════════════════════════════════════════
# MAIN CHAT AREA
# ═══════════════════════════════════════════════════════════════════════════
st.markdown('<p class="main-title">📚 RAG Q&A System</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="main-subtitle">Upload documents and ask questions — answers are grounded in your data</p>',
    unsafe_allow_html=True,
)

# ── Display chat history ─────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📋 Sources", expanded=False):
                for idx, src in enumerate(msg["sources"], 1):
                    doc_name = src.get("document", "Unknown")
                    page = src.get("page", "N/A")
                    content_preview = src.get("content", "")[:200]
                    st.markdown(
                        f'<span class="source-badge">Source {idx}</span>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(f"**📄 {doc_name}** — Page {page}")
                    st.markdown(f"> {content_preview}…")

# ── Chat input ───────────────────────────────────────────────────────────
if prompt := st.chat_input("Ask a question about your documents…"):
    # Append user message
    st.session_state.messages.append({"role": "user", "content": prompt, "sources": []})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Call API
    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            result = ask_question(prompt)

        if result and "error" not in result:
            answer = result.get("answer", "No answer received.")
            sources = result.get("sources", [])
            st.markdown(answer)

            if sources:
                with st.expander("📋 Sources", expanded=False):
                    for idx, src in enumerate(sources, 1):
                        doc_name = src.get("document", "Unknown")
                        page = src.get("page", "N/A")
                        content_preview = src.get("content", "")[:200]
                        st.markdown(
                            f'<span class="source-badge">Source {idx}</span>',
                            unsafe_allow_html=True,
                        )
                        st.markdown(f"**📄 {doc_name}** — Page {page}")
                        st.markdown(f"> {content_preview}…")

            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )
        elif result:
            error_msg = f"⚠️ {result['error']}"
            st.error(error_msg)
            st.session_state.messages.append(
                {"role": "assistant", "content": error_msg, "sources": []}
            )
        else:
            error_msg = "⚠️ Could not reach the API. Please check the connection."
            st.error(error_msg)
            st.session_state.messages.append(
                {"role": "assistant", "content": error_msg, "sources": []}
            )
