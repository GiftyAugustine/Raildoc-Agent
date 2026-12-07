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
| Quality | Unit tests (offline), retrieval evaluation (Hit@k, MRR) on a basic and a hard question set, answer-level agent evaluation, CI | pytest, pandas, matplotlib, GitHub Actions |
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

Two levels: **retrieval** (is the right section found?) and **answers** (is the agent's final answer right?).

### Question sets

| Set | Questions | What it tests |
|---|---|---|
| `eval/questions.json` | 15 | Basic: questions mostly share key words with the guideline text |
| `eval/questions_hard.json` | 28 | 14 paraphrased + 8 synonym questions with little word overlap ("goods trains" for *freight*, "easement curve" for *transition curve*, "cross ties" for *sleepers*), 2 that need two sections, 4 **unanswerable** ones that aren't covered by the documents |

### Retrieval results

```bash
python scripts/evaluate.py --k 3
python scripts/evaluate.py --k 3 --questions eval/questions_hard.json
```

Hit@3 = share of questions whose correct section is in the top 3. MRR = mean of 1/rank of the first correct
result (1.0 = always first). Measured with the lite setup (`EMBEDDING_MODEL=hashing`), k = 3:

| Search | Basic set: Hit@3 | Basic set: MRR | Hard set: Hit@3 | Hard set: MRR |
|---|---|---|---|---|
| Vector only | 1.00 | 0.97 | 0.71 | 0.58 |
| BM25 keyword only | 1.00 | 1.00 | **0.79** | 0.69 |
| **Hybrid (RRF)** | 1.00 | 1.00 | 0.75 | **0.71** |

What the numbers show:

- **The basic set is too easy.** Every method scores close to 100 %, so it can't show the difference between methods or the effect of improvements.
- **Paraphrases are the weak spot.** On the hard set, hybrid search finds 88 % of synonym questions but only 64 % of paraphrased ones. Misses include
  *"What slope is allowed alongside platforms?"* and *"Where are wooden ties still allowed?"*.
- **Hybrid ranks best (highest MRR), but it isn't automatically better on every metric.** With the weak hashing embedder, fusing in the vector
  ranking costs one Hit@3 compared to BM25 alone. A real embedding model should help most on exactly the paraphrased questions; measuring that
  with `BAAI/bge-small-en-v1.5` is the next comparison.

### Answer-level evaluation

```bash
python scripts/evaluate_answers.py            # needs a working LLM in .env; ~30 agent runs
```

This runs the agent on every question of the hard set and checks the final answer (`raildoc/evaluation.py`):

- **value correct:** the expected value or key phrase appears in the answer
- **document cited:** the answer cites the expected guideline (e.g. `RTDG-01`)
- **refused:** for unanswerable questions, the agent says the documents don't cover it instead of inventing a value

The checks are simple string rules. They are cheap and deterministic, but strict, so every row marked `CHECK` should be read by hand.
Full answers are saved to `eval/results/questions_hard_answers.csv`.

**Results** on the hard set (lite setup, `openai/gpt-oss-120b` via Groq, 28 questions, 0 errors):

| Check | Result |
|---|---|
| Expected value in the answer | **23 / 23** (100 %). The first run flagged 2, which were correct but worded differently ("31.5 mm – 63 mm", "settle rapidly"); the checks now accept such alternatives |
| Correct guideline cited | **24 / 24** (100 %) |
| Unanswerable questions: says "not in the documents" | **4 / 4** (100 %). It never invented an axle load, signalling system, inspection interval or barrier height |

Two observations:

- **The agent beats plain retrieval.** Hybrid search alone puts the right section in the top 3 for 75 % of the hard questions,
  but the agent answered all of them correctly. It rewrites the user's wording into a better search query, can search again,
  and uses the exact SQL lookup for table values.
- **The evaluation found a real bug.** On the first run, every second question failed with `Event loop is closed`. `chat()` used
  `asyncio.run()`, which closes the event loop after each call while the LLM's HTTP client stays bound to it. The fix keeps one loop
  per agent (`raildoc/agent.py`), and `tests/test_agent_loop.py` guards against regressions. The same bug would have broken the second
  question in every Streamlit chat.

> All documents and questions are synthetic. The point of the evaluation is the method (measure, find the weak spots, improve, re-measure),
> not the absolute numbers.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q        # 45 tests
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
  evaluation.py        answer checks for the agent evaluation
  api.py               FastAPI app
app/streamlit_app.py   chat UI
docs/images/           screenshots for this README
scripts/               make_sample_docs, ingest, ask, evaluate (retrieval), evaluate_answers (agent)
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
