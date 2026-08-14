# 🎸 RAG'n'Roll — Local Retrieval-Augmented News Assistant

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![FAISS](https://img.shields.io/badge/Vector%20Search-FAISS-00A98F)
![Ollama](https://img.shields.io/badge/LLM-Ollama%20(llama3.2)-black)
![License](https://img.shields.io/badge/License-Not%20Specified-lightgrey)

> A fully **local** Retrieval-Augmented Generation (RAG) system that ingests live news, embeds it into a vector index, and answers questions with cited sources — **no API keys, no cloud, no data leaving your machine.**

---

## 📑 Table of Contents

- [Overview](#-overview)
- [Highlights](#-highlights)
- [Demo](#-demo)
- [Architecture](#️-architecture)
- [Features](#-features)
- [Tech Stack](#️-tech-stack)
- [Setup](#-setup)
- [Usage](#️-usage)
- [Design Notes](#-design-notes)
- [Known Gaps](#-known-gaps)
- [Project Structure](#-project-structure)
- [Author](#-author)

---

## 🔎 Overview

RAG'n'Roll pulls recent news from RSS feeds, builds a searchable vector index, and uses a **local LLM (via Ollama)** to answer questions grounded *only* in the retrieved articles — every answer cites its sources, and the model is explicitly guarded against hallucinating or faking "today's" news.

Everything runs locally: embeddings via `sentence-transformers`, vector search via **FAISS**, and generation via **Ollama (llama3.2)**. No paid APIs.

---

## ✨ Highlights

- Built a complete local RAG pipeline from scratch — ingestion, chunking, embedding, vector search, grounded generation, and citation — with no managed vector DB and no hosted LLM API.
- Designed a **freshness guard**: when a query asks about "today" or "latest" news but none of the retrieved chunks carry a publication date, the system prompt is dynamically amended to force the model to disclaim rather than guess. A deliberate defense against a specific, realistic failure mode of RAG systems.
- Audited the project's own evaluation code and found it wasn't actually testing what it claimed to — the scoring script scored the first five chunks in corpus order instead of the retriever's actual output. Documented the gap and the exact fix rather than leaving a misleading metric in place.
- One-click index rebuild from the UI (re-ingest → re-embed) with per-step failure reporting, so the news snapshot can be refreshed without touching the command line.

---

## 🎥 Demo

*A screenshot of the Streamlit UI — a question, its cited answer, and the source list with relevance scores — would sell this project in about two seconds to anyone opening the repo. Worth adding before you share this one with recruiters.*

```
![RAG'n'Roll UI](docs/demo_screenshot.png)
```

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
| UI | `app/app.py` | Streamlit front-end with sources and a live Relevance@k readout |
| Metrics | `core/eval.py` | Keyword-overlap `precision_at_k` helper *(currently unused — see Known Gaps)* |
| Script | `eval/precision.py` | Standalone scoring script *(see Known Gaps — does not yet call the retriever)* |

---

## ✨ Features

- **Grounded answers with citations** — every claim maps to a `[1]`, `[2]` source
- **Anti-hallucination system prompt** — refuses to answer beyond the provided sources
- **Freshness guard** — if you ask for "today/latest" but the retrieved sources carry no publication dates, the prompt is amended to force an explicit "I cannot verify today's news from these sources" disclaimer
- **One-click refresh** — rebuild the news snapshot (ingest → embed) from the UI, with logs and per-step failure reporting
- **Live Relevance@k readout** — the UI scores each answer's retrieved set by mean question-term overlap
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
> The Ollama executable is resolved in this order: the `OLLAMA_EXE` environment variable, then a `PATH` lookup, then a hardcoded Windows fallback. If `ollama` isn't on your `PATH`, set `OLLAMA_EXE` to its full path.

---

## ▶️ Usage

> **Run all commands from the repository root.** `core/db.py`, `core/embed.py`, and `eval/precision.py` resolve `data/` relative to the current working directory.

**Build the index** (first run / to refresh news):
```bash
python -m core.ingest     # fetch + store articles (default: 20 entries per feed)
python -m core.embed      # chunk + embed the 200 most recent articles → FAISS index
```

**Launch the app:**
```bash
streamlit run app/app.py
```
Ask a question, adjust **Top-k**, and view the cited answer. Use **🔄 Refresh News** to rebuild the snapshot (this runs both steps above with the correct working directory).

**Query from the CLI** (retrieval only, no LLM):
```bash
python -m core.retrieve
```

**Run the scoring script:**
```bash
python -m eval.precision
```

---

## 🧠 Design Notes

- **Retrieval:** cosine similarity over L2-normalized MiniLM embeddings. `normalize_embeddings=True` at encode time is what makes FAISS's inner-product index equivalent to cosine.
- **Grounding:** the system prompt forbids using outside knowledge and requires inline citations.
- **Freshness:** a keyword heuristic flags time-sensitive queries; if none of the retrieved chunks carry a `published` value, an extra instruction is appended to the prompt forcing the model to disclaim recency. A deliberate guard against confidently wrong "today's news" answers.
- **Deduplication:** `url TEXT UNIQUE` plus `INSERT OR IGNORE` means re-ingesting the same feed is idempotent.

---

## ⚠️ Known Gaps

Honest accounting of what is not yet finished:

1. **`eval/precision.py` does not measure retrieval.** It loads `data/chunks.jsonl` and scores `chunks[:5]` — the first five chunks in corpus order — without ever calling `retrieve()` or touching the FAISS index. Its relevance test also splits the question on whitespace with no stopword filtering, so against a news corpus a chunk containing "news" or "today" counts as relevant and the score saturates near 1.00. Wiring it to the retriever is a three-line change:

   ```python
   from core.retrieve import retrieve
   hits = retrieve(question, top_k=k)
   score = precision_at_k(question, hits, k=k)
   ```

2. **Three separate relevance implementations exist.** `core/eval.py::precision_at_k` (regex tokens, minimum length 3 — the most robust of the three) is never imported by anything. `eval/precision.py` has its own weaker version, and `app/app.py` reimplements the idea inline as `_relevance_at_k`. These should be consolidated onto `core/eval.py`.

3. **The UI metric is not a precision.** `_relevance_at_k` averages `|question ∩ snippet| / |question|` across the retrieved chunks, which measures query-term coverage per chunk rather than the fraction of retrieved chunks that are relevant. The name reflects that, but it is not comparable to a textbook Precision@k.

4. **`core/rag.py` contains a hardcoded Windows fallback path** to a specific user's Ollama install. It only fires when both `OLLAMA_EXE` and the `PATH` lookup fail, but it produces a confusing error on macOS and Linux.

5. **`requirements.txt` lists unused packages.** `fastapi`, `uvicorn`, and `pydantic` are not imported anywhere — leftovers from an earlier API-based design. `numpy` is a genuine transitive dependency of FAISS but is imported and unused in three modules.

6. **No automated tests**, and no evaluation set. The scoring script uses a single hardcoded question.

---

## 📁 Project Structure
```
ragnroll/
├── app/
│   ├── __init__.py
│   └── app.py          # Streamlit UI
├── core/
│   ├── __init__.py
│   ├── ingest.py       # RSS fetch + article extraction
│   ├── db.py            # SQLite schema and connection
│   ├── chunk.py         # character-based chunking
│   ├── embed.py         # MiniLM embeddings → FAISS index
│   ├── retrieve.py      # query embedding + top-k search
│   ├── rag.py            # grounded prompt + Ollama call
│   └── eval.py            # precision_at_k helper (unused)
├── eval/
│   └── precision.py    # standalone scoring script
├── data/                # generated index/db (gitignored — rebuild locally)
├── requirements.txt
└── README.md
```

---

## 👤 Author
**Krishna Maniyar** — MS in Data Science, Pace University
📧 maniyarkrishnakm22@gmail.com · [LinkedIn](https://www.linkedin.com/in/krishnamaniyar/) · [GitHub](https://github.com/krishnamaniyar2209)
