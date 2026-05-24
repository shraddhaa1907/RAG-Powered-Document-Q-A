"""
ui/comparison.py
Side-by-side RAG answer vs plain LLM answer.
"""

import time
import streamlit as st
from rag.pipeline import plain_llm_answer


def render_comparison() -> None:
    st.markdown("#### Compare how RAG augments the base model's answer")
    st.caption(
        "Ask the same question twice — once with your documents as context (RAG) "
        "and once without. See how grounding changes the response."
    )

    if not st.session_state.ingestion_done:
        st.info("👈 Build the knowledge base first (upload PDFs in the sidebar).")
        return

    question = st.text_input(
        "Question to compare",
        placeholder="e.g. What are the main findings of the study?",
    )

    if st.button("⚖️ Compare answers", type="primary", disabled=not question):
        col_rag, col_llm = st.columns(2)

        with col_rag:
            st.markdown("### 🔍 RAG Answer")
            st.caption("Grounded in your uploaded documents")
            with st.spinner("Retrieving relevant chunks…"):
                t0     = time.perf_counter()
                result = st.session_state.rag_chain.invoke({"question": question})
                rag_ms = (time.perf_counter() - t0) * 1000

            rag_answer  = result["answer"]
            source_docs = result.get("source_documents", [])

            st.markdown(rag_answer)
            st.caption(f"⏱ {rag_ms:.0f} ms · {len(source_docs)} chunk(s) retrieved")

            if source_docs:
                with st.expander("📚 Retrieved sources"):
                    for doc in source_docs:
                        meta = doc.metadata
                        st.markdown(
                            f"**`{meta.get('source_file', 'unknown')}`** "
                            f"— page {meta.get('page', '?')}"
                        )
                        st.caption(doc.page_content[:250] + "…")
                        st.divider()

        with col_llm:
            st.markdown("### 🤖 Plain LLM Answer")
            st.caption("No document context — model knowledge only")
            with st.spinner("Querying LLM without retrieval…"):
                t0     = time.perf_counter()
                llm_ans = plain_llm_answer(question, st.session_state.openai_api_key)
                llm_ms  = (time.perf_counter() - t0) * 1000

            st.markdown(llm_ans)
            st.caption(f"⏱ {llm_ms:.0f} ms · 0 chunks retrieved")

        # ── Delta summary ─────────────────────────────────────────────────────
        st.divider()
        st.markdown("#### 📊 Quick Analysis")
        rag_words = len(rag_answer.split())
        llm_words = len(llm_ans.split())

        c1, c2, c3 = st.columns(3)
        c1.metric("RAG answer length",  f"{rag_words} words")
        c2.metric("LLM answer length",  f"{llm_words} words",
                  delta=f"{rag_words - llm_words:+d}", delta_color="off")
        c3.metric("Sources cited (RAG)", len(source_docs))

        st.info(
            "**Key takeaway:** The RAG answer is grounded in your actual documents. "
            "The plain LLM answer relies solely on pre-training knowledge and may "
            "hallucinate or lack document-specific details."
        )
