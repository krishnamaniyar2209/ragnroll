# 🎸 RAG'n'Roll — Local Retrieval-Augmented News Assistant

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![FAISS](https://img.shields.io/badge/Vector%20Search-FAISS-00A98F)
![Ollama](https://img.shields.io/badge/LLM-Ollama%20(llama3.2)-black)
![License](https://img.shields.io/badge/License-MIT-green)

> A fully **local** Retrieval-Augmented Generation (RAG) system that ingests live news, embeds it into a vector index, and answers questions with cited sources — **no API keys, no cloud, no data leaving your machine.**

---

## 🔎 Overview

RAG'n'Roll pulls recent news from RSS feeds, builds a searchable vector index, and uses a **local LLM (via Ollama)** to answer questions grounded *only* in the retrieved articles — every answer cites its sources, and the model is explicitly guarded against hallucinating or faking "today's" news.

Everything runs locally: embeddings via `sentence-transformers`, vector search via **FAISS**, and generation via **Ollama (llama3.2)**. No paid APIs.

---

## 🏗️ Architecture

```
RSS feeds ──► ingest ──► SQLite ──► chunk ──► embed ──► FAISS index
(Google News,  (trafilatura  (articles)  (1200-char  (MiniLM)   │
 NYT, Verge)    extraction)               chunks)               ▼
                                                          query ► retrieve (top-k)
                                                                   │
                                                                   ▼
                                              grounded prompt ► Ollama (llama3.2)
                                                                   │
                                                                   ▼
                                              cited answer ► Streamlit UI
```

| Stage | File | What it does |
|---|---|---|
| Ingest | `core/ingest.py` | Fetches RSS, extracts article text (`trafilatura`), cleans boilerplate, stores in SQLite |
| Store | `core/db.py` | SQLite `articles` table (URL-deduplicated) |
| Chunk | `core/chunk.py` | Character-based chunking (1200 chars, 200 overlap) |
| Embed | `core/embed.py` | `all-MiniLM-L6-v2` embeddings → FAISS `IndexFlatIP` (cosine) |
| Retrieve | `core/retrieve.py` | Embeds query, returns top-k chunks with scores |
| Generate | `core/rag.py` | Builds grounded prompt, calls Ollama, enforces citations |
| UI | `app/app.py` | Streamlit front-end with sources + Relevance@k |
| Eval | `eval/precision.py` | Precision@k retrieval metric |

---

## ✨ Features

- **Grounded answers with citations** — every claim maps to a `[1]`, `[2]` source
- **Anti-hallucination system prompt** — refuses to answer beyond the provided sources
- **Freshness guard** — if you ask for "today/latest" but sources lack dates, it explicitly says it can't verify recency
- **One-click refresh** — rebuild the news snapshot (ingest → embed) from the UI
- **Retrieval evaluation** — Precision@k / Relevance@k metrics
- **Fully offline & private** — local embeddings + local LLM, no API costs

---

## 🛠️ Tech Stack

`Python` · `Streamlit` · `FAISS` · `sentence-transformers (MiniLM)` · `Ollama (llama3.2)` · `SQLite` · `feedparser` · `trafilatura`

---

## 🚀 Setup

### 1. Install Python dependencies
```bash
git clone https://github.com/krishnamaniyar2209/ragnroll.git
cd ragnroll
python -m venv venv
venv\Scripts\activate          # Windows  (use: source venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
```

### 2. Install Ollama and pull the model
Download Ollama from [ollama.com](https://ollama.com), then:
```bash
ollama pull llama3.2
```
> If `ollama` isn't on your PATH, set the `OLLAMA_EXE` environment variable to its full path.

---

## ▶️ Usage

**Build the index** (first run / to refresh news):
```bash
python -m core.ingest     # fetch + store articles
python -m core.embed      # chunk + embed → FAISS index
```

**Launch the app:**
```bash
streamlit run app/app.py
```
Ask a question, adjust **Top-k**, and view the cited answer. Use **🔄 Refresh News** to rebuild the snapshot.

**Evaluate retrieval:**
```bash
python -m eval.precision
```

---

## 📁 Project Structure
```
ragnroll/
├── app/        # Streamlit UI
├── core/       # ingest, db, chunk, embed, retrieve, rag pipeline
├── eval/       # retrieval metrics
├── data/       # generated index/db (gitignored — rebuild locally)
└── requirements.txt
```

---

## 🧠 Design Notes
- **Retrieval:** cosine similarity over L2-normalized MiniLM embeddings (FAISS inner-product index).
- **Grounding:** the system prompt forbids using outside knowledge and requires inline citations.
- **Freshness:** a heuristic flags time-sensitive queries and forces the model to disclaim when sources lack dates — a deliberate guard against confidently wrong "today's news" answers.

---

## 👤 Author
**Krishna Maniyar** — MS in Data Science, Pace University
📧 krishnamaniyarkm22@gmail.com · [LinkedIn](https://www.linkedin.com/in/krishnamaniyar/) · [GitHub](https://github.com/krishnamaniyar2209)

## 📄 License
MIT
