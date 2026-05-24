"""
ui/sidebar.py
Sidebar: API key input, PDF upload, ingestion trigger, and stats.
"""

import streamlit as st
from rag.pipeline import ingest_and_build, load_pdfs, split_documents
from utils.session import reset_rag_state


def render_sidebar() -> None:
    with st.sidebar:
        st.markdown("### ⚙️ Configuration")

        # ── API Key ──────────────────────────────────────────────────────
        api_key = st.text_input(
            "OpenAI API Key",
            type="password",
            value=st.session_state.openai_api_key,
            placeholder="sk-...",
            help="Your key is only held in session memory and never stored.",
        )
        if api_key:
            st.session_state.openai_api_key = api_key

        st.divider()

        # ── File upload ──────────────────────────────────────────────────
        st.markdown("### 📄 Upload Documents")
        uploaded = st.file_uploader(
            "Upload one or more PDFs",
            type=["pdf"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )

        if uploaded:
            st.session_state.uploaded_files = uploaded

        # ── Ingestion button ─────────────────────────────────────────────
        can_ingest = bool(st.session_state.openai_api_key) and bool(st.session_state.uploaded_files)

        if st.button(
            "🚀 Build Knowledge Base",
            disabled=not can_ingest,
            use_container_width=True,
            type="primary",
        ):
            _run_ingestion()

        if not st.session_state.openai_api_key:
            st.caption("⬆ Enter your API key first.")
        elif not st.session_state.uploaded_files:
            st.caption("⬆ Upload at least one PDF.")

        # ── Ingestion stats ──────────────────────────────────────────────
        if st.session_state.ingestion_done:
            stats = st.session_state.ingestion_stats
            st.success("✅ Knowledge base ready")
            st.markdown(f"""
| Metric | Value |
|--------|-------|
| Files  | {stats['num_files']} |
| Pages  | {stats['num_pages']} |
| Chunks | {stats['num_chunks']} |
""")
            with st.expander("Indexed files"):
                for name in stats["file_names"]:
                    st.markdown(f"• `{name}`")

        st.divider()

        # ── Reset ────────────────────────────────────────────────────────
        if st.button("🗑️ Reset everything", use_container_width=True):
            reset_rag_state()
            st.rerun()

        st.caption("RAG Q&A System · powered by LangChain + FAISS + OpenAI")


# ── Internal helpers ──────────────────────────────────────────────────────────

def _run_ingestion() -> None:
    files   = st.session_state.uploaded_files
    api_key = st.session_state.openai_api_key

    with st.spinner("Loading & splitting PDFs…"):
        docs   = load_pdfs(files)
        chunks = split_documents(docs)

    num_pages = len(docs)
    num_chunks = len(chunks)

    with st.spinner("Embedding & indexing with FAISS…"):
        from rag.pipeline import build_vectorstore, build_rag_chain
        vs    = build_vectorstore(chunks, api_key)
        chain = build_rag_chain(vs, api_key)

    st.session_state.vectorstore     = vs
    st.session_state.rag_chain       = chain
    st.session_state.ingestion_done  = True
    st.session_state.chat_history    = []
    st.session_state.ingestion_stats = {
        "num_files":  len(files),
        "num_pages":  num_pages,
        "num_chunks": num_chunks,
        "file_names": [f.name for f in files],
    }
    st.rerun()
