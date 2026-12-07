# 🚆 RailDoc Agent

**An agentic RAG assistant for railway infrastructure design documents.**
Engineers ask questions in plain English; the agent searches technical guidelines, looks up exact design limits, runs engineering calculations and answers **with citations to file, page and section**.

> *"Check a curve: 160 km/h, radius 1200 m, applied cant 100 mm on ballasted track."*
> → the agent looks up the cant limits in the guideline, calls the curve calculator, and reports
> that the cant deficiency (151.7 mm) exceeds the 130 mm limit, citing `RTDG-01, p. 1, § 2.2`.

![tests](https://github.com/GiftyAugustine/Raildoc-Agent/actions/workflows/ci.yml/badge.svg)

![Agent mode: the agent searches the guideline, calls the curve calculator and cites the source](docs/images/agent-curve-check.png)
*Agent mode: the agent searches the guideline for the cant limits, runs the curve calculator and cites the source. The tool trace is shown under the answer.*

## Features

| Area | What it does | Tech |
|---|---|---|
| Document preprocessing | Layout-aware PDF parsing (font-size/bold heading detection, table extraction, hyphenation repair), HTML cleaning, Markdown | PyMuPDF, pdfplumber, Docling (optional), BeautifulSoup |
| Chunking | Section-aware chunks with overlap; tables kept whole or split by rows with repeated header; contextual chunk headers | Python |
| Vector search | Semantic search over chunk embeddings | ChromaDB, sentence-transformers (`BAAI/bge-small-en-v1.5`) |
| Keyword search | BM25 implemented from scratch, good for codes like `60E1`, `EW 60-500-1:12` | NumPy-free pure Python |
| Hybrid retrieval | Vector + BM25 merged with Reciprocal Rank Fusion | Python |
| Structured data | Design parameters extracted from spec tables into SQL; read-only text-to-SQL tool | SQLite |
| Agent | Tool-calling agent (FunctionAgent or ReAct) that chains *retrieve → calculate → cite* | LlamaIndex |
| Domain tools | Cant / cant deficiency check, minimum curve radius, gradient check | Python |
| LLM | Local & free via Ollama, or any OpenAI-compatible API (tested with Groq) | Ollama, OpenAI-like |
| Serving | REST API with OpenAPI docs; chat UI with tool trace | FastAPI, Streamlit |
| Quality | Unit tests (offline), retrieval evaluation (Hit@k, MRR), CI | pytest, pandas, matplotlib, GitHub Actions |
| Deployment | API + UI + Ollama in one command | Docker, docker compose |

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        A[PDF / HTML / MD] --> B[Loaders<br/>PyMuPDF · Docling · BeautifulSoup]
        B --> C[Sections<br/>heading · page · tables]
        C --> D[Chunker]
        C --> E[Parameter extractor]
        D --> F[(ChromaDB<br/>vectors)]
        E --> G[(SQLite<br/>parameters)]
    end
    subgraph Query
        Q[Question] --> H[LlamaIndex Agent]
        H -- search_documents --> R[Hybrid retriever<br/>Vector + BM25 + RRF]
        R --> F
        H -- lookup_parameter / run_sql --> G
        H -- check_curve_design ... --> K[Calculators]
        H --> Ans[Answer + citations]
    end
    UI[Streamlit] --> H
    API[FastAPI] --> H
```

## Quickstart

Requires **Python 3.10+** (3.11 recommended, the same as CI). On macOS, the system `python3` is often 3.9;
install a newer one with `brew install python@3.11`.

```bash
git clone https://github.com/GiftyAugustine/Raildoc-Agent.git && cd Raildoc-Agent
python3.11 -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
cp .env.example .env
```

Then choose one of two setups.

### Option A - Full local (free, private, about 7 GB disk with qwen2.5:7b)

Real embedding model and a local LLM via Ollama. Nothing leaves your machine.

```bash
pip install -r requirements.txt
# install Ollama from https://ollama.com, then:
ollama pull qwen2.5:7b          # or qwen2.5:3b on smaller machines
```

### Option B - Lite (about 1 GB disk, no GPU, no model downloads)

Offline hashing embedder plus a hosted LLM through an OpenAI-compatible API (here: Groq's free tier).
Good for laptops with little free space.

```bash
pip install --no-cache-dir -r requirements-lite.txt
```

Set these lines in `.env` (the file is git-ignored, so your key is never committed):

```bash
EMBEDDING_MODEL=hashing
LLM_PROVIDER=openai_compatible
OPENAI_API_BASE=https://api.groq.com/openai/v1
OPENAI_API_KEY=<your key from console.groq.com>
LLM_MODEL=openai/gpt-oss-120b   # any model with tool-use support
```

To see which models your key can use:

```bash
export $(grep '^OPENAI_API_KEY=' .env)
curl -s https://api.groq.com/openai/v1/models -H "Authorization: Bearer $OPENAI_API_KEY" | python -m json.tool | grep '"id"'
```

### Index the documents and use it (both options)

```bash
python scripts/ingest.py data/samples                      # 3 documents -> 23 chunks
python scripts/ask.py --search "sleeper spacing"          # retrieval only, no LLM
python scripts/ask.py "Max cant deficiency for freight trains?"
streamlit run app/streamlit_app.py                         # chat UI  -> http://localhost:8501
uvicorn raildoc.api:app --reload                           # REST API -> http://localhost:8000/docs
```

`data/samples` already contains the documents. To regenerate them, run `python scripts/make_sample_docs.py`
(needs `reportlab`, included in `requirements-dev.txt` and `requirements-lite.txt`).

![Search-only mode: hybrid retrieval returns sections with file, page and section citations](docs/images/search-only.png)
*Search-only mode works without any LLM: hybrid retrieval (vectors + BM25 + RRF) returns the matching sections with citations.
Tables stay intact because they are kept whole during chunking.*

### Docker

```bash
docker compose up --build
docker compose exec ollama ollama pull qwen2.5:7b    # first run only
docker compose exec api python scripts/ingest.py data/samples
```

Note: the Docker setup is the full local option (PyTorch + Ollama) and needs several GB of disk space.

### Example results

| Question | Tools the agent called | Answer |
|---|---|---|
| Max cant deficiency for freight trains? | `lookup_parameter` | 100 mm [RTDG-01, p. 1, § 2.2] |
| Check a curve: 160 km/h, R = 1200 m, cant 100 mm, ballasted | `search_documents` → `check_curve_design` | Fail: equilibrium cant 251.7 mm, deficiency 151.7 mm > 130 mm [RTDG-01, p. 1, § 2.2] |

## Evaluation

```bash
python scripts/evaluate.py --k 3
```

Measures **Hit@3** and **MRR** of vector, keyword and hybrid search on `eval/questions.json`
(15 questions with the expected source section) and saves a CSV + chart to `eval/results/`.

> The bundled question set is small and the sample documents are synthetic, so scores are high.
> Add your own documents and harder questions for a meaningful benchmark.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q        # 36 tests
```

Tests are fully offline (hashing embedder + in-memory vector store), so they run in CI in seconds.
Running pytest through `python -m` makes sure the virtual environment's Python is used.
`tests/test_agent.py` drives the real LlamaIndex ReAct agent with a scripted fake LLM to verify tool wiring.

## Project structure

```
raildoc/
  config.py            settings from .env
  models.py            Section / Chunk / SearchResult dataclasses
  ingestion/
    loaders.py         PDF (PyMuPDF, pdfplumber, Docling), HTML, Markdown -> Sections
    layout.py          heading detection from font size / bold, table -> Markdown
    chunker.py         section-aware chunking with overlap
    pipeline.py        load -> chunk -> embed -> store, SHA-256 dedup
  extraction.py        design parameters from tables -> SQL rows
  embeddings.py        sentence-transformers + offline hashing embedder
  vector_store.py      ChromaDB + in-memory store
  bm25.py              BM25 from scratch
  retriever.py         hybrid search with Reciprocal Rank Fusion
  metadata_db.py       SQLite schema, read-only SQL execution
  calculators.py       cant, radius, gradient formulas
  tools.py             agent tools (plain Python, docstrings = tool descriptions)
  agent.py             LlamaIndex FunctionAgent / ReActAgent
  llm.py               Ollama or OpenAI-compatible LLM
  services.py          wires everything together
  api.py               FastAPI app
app/streamlit_app.py   chat UI
docs/images/           screenshots for this README
scripts/               make_sample_docs, ingest, ask, evaluate
tests/                 pytest suite
```

## Design decisions

- **Hybrid retrieval instead of vectors only.** Engineering text is full of codes and numbers
  (`R350HT`, `1:18.5`) that embeddings blur. BM25 catches them, and RRF merges both rankings without score calibration.
- **Tables go to SQL as well as the vector index.** Limits live in tables; exact lookups and comparisons are more reliable in SQL than in generated text.
- **Calculators as tools.** The LLM never does arithmetic; it retrieves limits and passes them to deterministic functions.
- **Read-only SQL.** LLM-written SQL is restricted to one `SELECT`, and the connection is opened in SQLite read-only mode.
- **Framework-free core.** Parsing, chunking, retrieval and tools don't import LlamaIndex, so they're unit-testable and the agent framework is swappable.

## Limitations & roadmap

- Scanned PDFs need OCR (Docling supports it) before ingestion.
- Heading detection is heuristic; Docling handles complex multi-column layouts better.
- The hashing embedder (lite mode) is weaker than the real model: search can return loosely related sections
  below the correct one, because retrieval always returns the top k results.
- Next: re-ranking with a cross-encoder, a minimum relevance score, answer-faithfulness evaluation, German-language documents
  with a multilingual embedding model (`BAAI/bge-m3`), fine-tuning an embedding model on domain Q&A pairs.

## Disclaimer

The documents in `data/samples` are **synthetic** and generated by `scripts/make_sample_docs.py`.
Their values are illustrative and are **not** taken from any railway standard.
