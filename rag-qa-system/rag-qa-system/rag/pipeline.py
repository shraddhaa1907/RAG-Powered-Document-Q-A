"""
rag/pipeline.py
Core RAG pipeline: ingestion, embedding, retrieval, and generation.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import List, Optional

from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.schema import Document


# ── Constants ──────────────────────────────────────────────────────────────────

CHUNK_SIZE      = 1_000   # characters per chunk
CHUNK_OVERLAP   = 150     # overlap between adjacent chunks
TOP_K_RETRIEVAL = 4       # documents returned per query
LLM_MODEL       = "gpt-3.5-turbo"
EMBED_MODEL     = "text-embedding-3-small"


# ── Document ingestion ─────────────────────────────────────────────────────────

def load_pdfs(uploaded_files) -> List[Document]:
    """
    Accept Streamlit UploadedFile objects, write them to a temp dir,
    load with PyPDFLoader, and return a flat list of LangChain Documents.
    """
    docs: List[Document] = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        for uploaded_file in uploaded_files:
            path = Path(tmp_dir) / uploaded_file.name
            path.write_bytes(uploaded_file.read())

            loader = PyPDFLoader(str(path))
            pages  = loader.load()

            # Tag every page with its source filename
            for page in pages:
                page.metadata["source_file"] = uploaded_file.name

            docs.extend(pages)

    return docs


def split_documents(docs: List[Document]) -> List[Document]:
    """Chunk documents for embedding."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(docs)


# ── Vector store ───────────────────────────────────────────────────────────────

def build_vectorstore(chunks: List[Document], api_key: str) -> FAISS:
    """Embed chunks and build an in-memory FAISS index."""
    embeddings = OpenAIEmbeddings(model=EMBED_MODEL, openai_api_key=api_key)
    return FAISS.from_documents(chunks, embeddings)


# ── Conversational RAG chain ───────────────────────────────────────────────────

def build_rag_chain(
    vectorstore: FAISS,
    api_key: str,
    temperature: float = 0.0,
) -> ConversationalRetrievalChain:
    """
    Wire retriever + memory + LLM into a ConversationalRetrievalChain.
    Memory is stored inside the chain object so callers can persist it
    in st.session_state.
    """
    llm = ChatOpenAI(
        model_name=LLM_MODEL,
        temperature=temperature,
        openai_api_key=api_key,
    )

    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer",
    )

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": TOP_K_RETRIEVAL},
    )

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        return_source_documents=True,
        output_key="answer",
        verbose=False,
    )

    return chain


# ── Plain LLM (no retrieval) ───────────────────────────────────────────────────

def plain_llm_answer(question: str, api_key: str, temperature: float = 0.0) -> str:
    """Answer a question using the LLM alone, without any document context."""
    llm = ChatOpenAI(
        model_name=LLM_MODEL,
        temperature=temperature,
        openai_api_key=api_key,
    )
    response = llm.invoke(question)
    return response.content


# ── High-level helper ──────────────────────────────────────────────────────────

def ingest_and_build(uploaded_files, api_key: str) -> tuple[FAISS, ConversationalRetrievalChain]:
    """
    One-shot helper used by the Streamlit UI:
      1. Load PDFs
      2. Split into chunks
      3. Embed → FAISS
      4. Build conversational chain
    Returns (vectorstore, chain) for storage in session state.
    """
    docs    = load_pdfs(uploaded_files)
    chunks  = split_documents(docs)
    vs      = build_vectorstore(chunks, api_key)
    chain   = build_rag_chain(vs, api_key)
    return vs, chain
