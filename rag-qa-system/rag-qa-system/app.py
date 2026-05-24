"""
RAG-Powered Document Q&A System
Main Streamlit application entry point.
"""

import streamlit as st

st.set_page_config(
    page_title="RAG Document Q&A",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

from ui.sidebar import render_sidebar
from ui.chat import render_chat
from ui.comparison import render_comparison
from utils.session import init_session_state

def main():
    init_session_state()

    st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');

        html, body, [class*="css"] {
            font-family: 'IBM Plex Sans', sans-serif;
        }
        .main-title {
            font-family: 'IBM Plex Mono', monospace;
            font-size: 2rem;
            font-weight: 600;
            color: #0f172a;
            letter-spacing: -0.5px;
        }
        .subtitle {
            font-family: 'IBM Plex Sans', sans-serif;
            color: #64748b;
            font-size: 0.95rem;
        }
        .stTabs [data-baseweb="tab"] {
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.85rem;
        }
    </style>
    """, unsafe_allow_html=True)

    st.markdown('<div class="main-title">🔍 RAG Document Q&A</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Upload PDFs · Ask questions · Compare RAG vs plain LLM responses</div>', unsafe_allow_html=True)
    st.divider()

    render_sidebar()

    tab1, tab2 = st.tabs(["💬 Conversational Q&A", "⚖️ RAG vs LLM Comparison"])

    with tab1:
        render_chat()

    with tab2:
        render_comparison()


if __name__ == "__main__":
    main()
