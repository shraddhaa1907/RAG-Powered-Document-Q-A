"""
utils/session.py
Centralised Streamlit session-state initialisation.
"""

import streamlit as st


DEFAULTS = {
    "openai_api_key":   "",
    "vectorstore":      None,   # FAISS index
    "rag_chain":        None,   # ConversationalRetrievalChain
    "chat_history":     [],     # list of {"role": ..., "content": ..., "sources": ...}
    "uploaded_files":   [],
    "ingestion_done":   False,
    "ingestion_stats":  {},     # {"num_docs": int, "num_chunks": int, "file_names": [...]}
}


def init_session_state() -> None:
    for key, default in DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = default


def reset_rag_state() -> None:
    """Clear only the RAG-related state (keeps API key)."""
    for key in ("vectorstore", "rag_chain", "chat_history",
                "uploaded_files", "ingestion_done", "ingestion_stats"):
        st.session_state[key] = DEFAULTS[key]
