# 🔍 RAG-Powered Document Q&A System

> End-to-end Retrieval-Augmented Generation pipeline for natural language querying over uploaded PDF documents — with conversational memory and side-by-side RAG vs. plain LLM comparison.

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue?logo=python)](https://python.org)
[![LangChain](https://img.shields.io/badge/LangChain-0.2%2B-green)](https://python.langchain.com)
[![FAISS](https://img.shields.io/badge/FAISS-CPU-orange)](https://github.com/facebookresearch/faiss)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-red?logo=streamlit)](https://streamlit.io)
[![OpenAI](https://img.shields.io/badge/OpenAI-GPT--3.5-blueviolet?logo=openai)](https://openai.com)

---

## ✨ Features

| Feature | Details |
|---|---|
| **Multi-document upload** | Upload one or many PDFs via the sidebar |
| **PDF ingestion pipeline** | PyPDFLoader → RecursiveCharacterTextSplitter → OpenAI Embeddings |
| **FAISS vector store** | In-memory similarity search with top-k retrieval |
| **Conversational memory** | `ConversationBufferMemory` preserves context across multi-turn dialogues |
| **Source citations** | Every answer shows the exact pages/chunks it was grounded in |
| **RAG vs LLM comparison** | Side-by-side tab to see how document grounding changes the answer |
| **Ingestion stats** | File count, page count, and chunk count displayed after indexing |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Streamlit UI                             │
│  ┌──────────────┐   ┌──────────────────┐   ┌────────────────┐  │
│  │   Sidebar    │   │  Conversational  │   │  RAG vs LLM   │  │
│  │  (upload +   │   │   Q&A  (Tab 1)   │   │ Comparison     │  │
│  │   ingest)    │   │                  │   │   (Tab 2)      │  │
│  └──────┬───────┘   └────────┬─────────┘   └───────┬────────┘  │
└─────────│────────────────────│─────────────────────│───────────┘
          │                    │                     │
          ▼                    ▼                     ▼
┌─────────────────┐   ┌─────────────────┐   ┌──────────────────┐
│  RAG Pipeline   │   │ ConversationalR  │   │  Plain ChatOpenAI│
│  (pipeline.py)  │   │ etrievalChain   │   │  (no retrieval)  │
│                 │   │  + Memory       │   └──────────────────┘
│ 1. Load PDFs    │   └────────┬────────┘
│ 2. Split chunks │            │
│ 3. Embed → FAISS│◄───────────┘
│ 4. Build chain  │   retriever (top-k)
└─────────────────┘
          │
          ▼
   OpenAI API
   (embeddings + chat)
```

### Key design decisions

- **`RecursiveCharacterTextSplitter`** with 1 000-char chunks and 150-char overlap preserves sentence context while keeping chunks small enough for precise retrieval.
- **`text-embedding-3-small`** gives a strong quality/cost tradeoff for document Q&A.
- **`ConversationBufferMemory`** is wired to `output_key="answer"` so only the final assistant answer (not intermediate retrieval steps) is stored in history.
- The FAISS index is held **in Streamlit session state**, so it survives reruns without re-embedding.

---

## 🗂️ Project Structure

```
rag-qa-system/
├── app.py                  # Streamlit entry point
├── requirements.txt
├── .env.example            # API key template
├── .gitignore
├── .streamlit/
│   └── config.toml         # Theme & upload size settings
│
├── rag/
│   ├── __init__.py
│   └── pipeline.py         # Ingestion, embedding, retrieval, chain
│
├── ui/
│   ├── __init__.py
│   ├── sidebar.py          # File upload + ingestion trigger
│   ├── chat.py             # Conversational Q&A tab
│   └── comparison.py       # RAG vs plain LLM tab
│
└── utils/
    ├── __init__.py
    └── session.py          # Session state initialisation & reset
```

---

## 🚀 Quick Start

### 1. Clone the repo

```bash
git clone https://github.com/<your-username>/rag-qa-system.git
cd rag-qa-system
```

### 2. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set your OpenAI API key

**Option A — `.env` file (recommended for local dev):**

```bash
cp .env.example .env
# Edit .env and paste your key
```

**Option B — Streamlit secrets (recommended for deployment):**

```toml
# .streamlit/secrets.toml  (never commit this file)
OPENAI_API_KEY = "sk-..."
```

**Option C — Enter it directly in the app sidebar.**

### 5. Run the app

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 🖥️ Usage

1. **Enter your OpenAI API key** in the sidebar (or set it via `.env`).
2. **Upload one or more PDF files** using the file uploader.
3. Click **"🚀 Build Knowledge Base"** — the app loads, splits, embeds, and indexes your documents.
4. Switch to the **💬 Conversational Q&A** tab and start asking questions. The assistant maintains context across turns.
5. Switch to the **⚖️ RAG vs LLM Comparison** tab to send a single question to both the grounded RAG pipeline and the base LLM, and compare answers side-by-side.

---

## ⚙️ Configuration

All tuneable constants are at the top of `rag/pipeline.py`:

| Constant | Default | Description |
|---|---|---|
| `CHUNK_SIZE` | `1000` | Characters per text chunk |
| `CHUNK_OVERLAP` | `150` | Overlap between adjacent chunks |
| `TOP_K_RETRIEVAL` | `4` | Chunks retrieved per query |
| `LLM_MODEL` | `gpt-3.5-turbo` | OpenAI chat model |
| `EMBED_MODEL` | `text-embedding-3-small` | OpenAI embedding model |

---

## 🧩 Tech Stack

| Layer | Technology |
|---|---|
| **UI** | [Streamlit](https://streamlit.io) |
| **Orchestration** | [LangChain](https://python.langchain.com) |
| **Vector store** | [FAISS](https://github.com/facebookresearch/faiss) (CPU) |
| **Embeddings** | OpenAI `text-embedding-3-small` |
| **LLM** | OpenAI `gpt-3.5-turbo` |
| **PDF loading** | LangChain `PyPDFLoader` |
| **Memory** | LangChain `ConversationBufferMemory` |

---

## 🔒 Security Notes

- Your API key is **never stored to disk** by the app. It lives only in Streamlit session state (in-memory).
- Add `.env` and `.streamlit/secrets.toml` to `.gitignore` (already done) before committing.
- Uploaded PDFs are written to a temporary directory that is cleaned up immediately after loading.

---

## 🛣️ Potential Improvements

- [ ] Swap FAISS for a persistent vector DB (Chroma, Qdrant, Pinecone)
- [ ] Add `MMRRetriever` (Maximal Marginal Relevance) to reduce redundant chunks
- [ ] Support `.docx`, `.txt`, and web URLs as input sources
- [ ] Add a reranker (Cohere, BGE) for better chunk ordering
- [ ] Expose chunk size / overlap / top-k as sidebar sliders
- [ ] Streaming responses via `stream=True` on the LLM
- [ ] Export conversation history as PDF or Markdown

---

## 📄 License

MIT — see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgements

- [LangChain](https://python.langchain.com) for the RAG primitives
- [Facebook AI Research](https://github.com/facebookresearch/faiss) for FAISS
- [OpenAI](https://openai.com) for embeddings and the chat model
- [Streamlit](https://streamlit.io) for the rapid UI framework
