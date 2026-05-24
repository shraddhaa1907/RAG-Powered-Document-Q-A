"""
ui/chat.py
Conversational Q&A tab with source citations.
"""

import streamlit as st


def render_chat() -> None:
    if not st.session_state.ingestion_done:
        st.info("👈 Upload PDFs and click **Build Knowledge Base** to get started.")
        return

    # ── Replay history ────────────────────────────────────────────────────────
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                _render_sources(msg["sources"])

    # ── New question ──────────────────────────────────────────────────────────
    if question := st.chat_input("Ask a question about your documents…"):
        # Show user message immediately
        with st.chat_message("user"):
            st.markdown(question)

        st.session_state.chat_history.append({"role": "user", "content": question, "sources": []})

        # Run chain
        with st.chat_message("assistant"):
            with st.spinner("Retrieving & generating…"):
                result = st.session_state.rag_chain.invoke({"question": question})

            answer       = result["answer"]
            source_docs  = result.get("source_documents", [])

            st.markdown(answer)

            sources = _extract_sources(source_docs)
            if sources:
                _render_sources(sources)

        st.session_state.chat_history.append({
            "role":    "assistant",
            "content": answer,
            "sources": sources,
        })


# ── Helpers ───────────────────────────────────────────────────────────────────

def _extract_sources(source_docs) -> list[dict]:
    seen   = set()
    result = []
    for doc in source_docs:
        meta    = doc.metadata
        file    = meta.get("source_file", meta.get("source", "Unknown"))
        page    = meta.get("page", "?")
        snippet = doc.page_content[:300].replace("\n", " ")
        key     = (file, page)
        if key not in seen:
            seen.add(key)
            result.append({"file": file, "page": page, "snippet": snippet})
    return result


def _render_sources(sources: list[dict]) -> None:
    with st.expander(f"📚 Sources ({len(sources)} chunk(s) retrieved)"):
        for i, src in enumerate(sources, 1):
            st.markdown(f"**[{i}] `{src['file']}`** — page {src['page']}")
            st.caption(src["snippet"] + "…")
            if i < len(sources):
                st.divider()
