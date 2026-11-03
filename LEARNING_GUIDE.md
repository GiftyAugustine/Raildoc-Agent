# Learning guide - how RailDoc Agent works, file by file

Read this top to bottom once, then open each file next to it. For every file you get
**what it does**, **why it is built this way**, and **interview questions** you should be able to answer.

---

## 0. The big picture in 5 sentences

1. **Ingestion:** documents are parsed into *sections* (heading + text + page), split into *chunks*,
   turned into *vectors* by an embedding model and stored in ChromaDB. Numbers from tables also go into SQLite.
2. **Retrieval:** a question is turned into a vector and compared with all chunk vectors (semantic search);
   in parallel, BM25 scores chunks by keyword overlap. Both rankings are fused.
3. **Agent:** the LLM sees the question and a list of tools. It decides which tool to call, reads the
   result, maybe calls another tool, then writes the answer.
4. **Grounding:** every tool result carries a citation, and the system prompt forces the LLM to cite and
   to say "not in the documents" instead of guessing. This is how RAG reduces hallucination.
5. **Serving:** the same `Services` object powers the CLI, the FastAPI API and the Streamlit UI.

---

## 1. `raildoc/config.py`

**What:** reads settings (which LLM, which embedding model, where to store data) from environment variables / `.env`.

**Why:** the "12-factor app" principle: configuration lives outside the code. The same code runs on your laptop,
in Docker (different `OLLAMA_BASE_URL`) and in CI (hashing embedder) without edits. The dataclass is `frozen` so
nothing can change settings by accident at runtime.

**Interview Q:** *Why not hard-code the model name?* So you can switch models or providers by changing one line in `.env`, and never commit API keys to Git (`.env` is in `.gitignore`).

## 2. `raildoc/models.py`

**What:** three small data classes. `Section` (output of a loader), `Chunk` (what gets indexed), `SearchResult` (chunk + score + citation).

**Why:** a shared vocabulary between layers. None of them import LlamaIndex or Chroma, so the core is testable without heavy libraries.
`embedding_text()` prepends `source | section` to each chunk: a **contextual chunk header**. A chunk that only says
"shall not exceed 160 mm" now also contains the word *cant* from its heading, so it can be found.

**Interview Q:** *Why does Chroma need `page=-1`?* Chroma metadata only accepts str/int/float/bool, not None.

## 3. `raildoc/ingestion/layout.py`

**What:** decides which PDF lines are headings and groups lines into sections.

**Why:** a PDF has no real structure, just positioned text. Headings are recognised by:
- font size ≥ 1.15 × body font size (body size = the most common size, weighted by characters),
- or bold + numbered ("2.3 Transition Curves"),
- or short bold text that doesn't look like a sentence.

It also repairs hyphenation (`hori-` + `zontal` → `horizontal`), drops page numbers and starts a new section on a
new page so page citations stay correct. `rows_to_markdown()` turns tables into Markdown, which LLMs read very well.

**Interview Q:** *Why convert tables to Markdown?* It keeps rows/columns aligned as text, LLMs are trained on lots of Markdown, and it's easy to parse back into rows (see `extraction.py`).

## 4. `raildoc/ingestion/loaders.py`

**What:** one entry point `load_document(path)` for PDF, HTML and Markdown.

- **PyMuPDF** (`_lines_pymupdf`): `page.get_text("dict")` gives every text span with font size and flags
  (`flags & 16` means bold). `page.find_tables()` finds tables; text inside a table's bounding box is skipped so it isn't indexed twice.
- **pdfplumber** (`_lines_pdfplumber`): same output, pure Python. Used as a fallback and in the tests.
- **Docling** (`_load_pdf_docling`): ML-based layout analysis → Markdown. Best for complex layouts, but heavy.
- **BeautifulSoup** (`load_html`): removes `<script>`, `<nav>`, `<footer>` etc., then walks headings,
  paragraphs, list items and tables in document order.

**Why:** the *adapter pattern*: different backends, one output format (`list[Section]`). Everything downstream doesn't care where text came from.

**Interview Q:** *When would you pick Docling over PyMuPDF?* Multi-column layouts, complex/merged-cell tables, scanned pages (OCR). PyMuPDF when speed matters and layouts are simple.

## 5. `raildoc/ingestion/chunker.py`

**What:** splits sections into chunks of ≤ 1200 characters on sentence boundaries, with 150 characters overlap.

**Why:**
- *Not too big:* one vector for a whole chapter mixes many topics and matches nothing well.
- *Not too small:* a fragment loses context.
- *Overlap:* a fact at a chunk border appears in both neighbours.
- *Never across sections:* every chunk has exactly one heading and page → precise citations.
- *Tables:* kept whole; big ones split by rows with the header repeated so each part is self-describing.
- *Deterministic IDs* (SHA-1 of content + position): re-ingesting produces the same IDs → upserts instead of duplicates.

**Interview Q:** *How did you choose chunk size?* Tradeoff between precision and context; measured with `scripts/evaluate.py` (try 600 / 1200 / 2000 and compare Hit@k).

## 6. `raildoc/ingestion/pipeline.py`

**What:** load → chunk → embed → upsert, plus parameter extraction → SQLite.

**Why:** a SHA-256 hash of the file is stored; unchanged files are skipped. Changed files first delete their old chunks
(`delete_source`) so the index never contains two versions of a guideline. Errors are returned as a report instead of
crashing a batch of 100 files.

## 7. `raildoc/extraction.py`

**What:** finds tables with "Parameter" and "Value" columns and turns each row into a `Parameter(name, value, unit, condition, page)`.
A regex also catches `Name: 12.5 mm` patterns in text.

**Why:** RAG is fuzzy; engineering limits are exact. Structured rows let the agent answer "max gradient?" precisely and run SQL comparisons.

## 8. `raildoc/embeddings.py`

**What:** `SentenceTransformerEmbedder` (real model from HuggingFace) and `HashingEmbedder` (offline, for tests).

**Why:**
- `bge-small-en-v1.5`: small (33M params), fast on CPU, strong on retrieval benchmarks.
- BGE expects an instruction prefix on **queries only**; that's why there are separate `embed_query` / `embed_documents`.
- `normalize_embeddings=True` → vectors have length 1, so **cosine similarity = dot product**.
- Both classes have the same methods, so they're interchangeable ("duck typing" / `Protocol`).

**Interview Q:** *What is an embedding?* A vector where texts with similar meaning are close together; the model is trained so that a question and its answer passage get similar vectors.

## 9. `raildoc/vector_store.py`

**What:** `ChromaVectorStore` (persistent, HNSW approximate nearest-neighbour index, cosine space) and `InMemoryVectorStore` (exact search with one NumPy matrix multiplication).

**Why:** the in-memory version shows what a vector DB does: `scores = matrix @ query`, then `argsort`.
Chroma does the same at scale with an index (HNSW) so it doesn't compare against every vector, and stores data on disk.
Chroma returns *distance* (`1 - cosine`), converted back to similarity.

**Interview Q:** *Chroma vs FAISS?* FAISS is a library for fast vector search only (you manage storage/metadata yourself); Chroma is a database with persistence, metadata filters (`where={"source": ...}`) and a simple API.

## 10. `raildoc/bm25.py`

**What:** BM25 ranking from scratch.

**Why:** embeddings blur exact tokens (`60E1`, `R350HT`, `1:18.5`). BM25 rewards documents containing rare query
terms (IDF), with diminishing returns for repeated terms (`k1`) and a penalty for long documents (`b`).
The tokenizer keeps tokens like `60-500-1` together.

**Interview Q:** explain the formula: IDF × saturated term frequency × length normalisation.

## 11. `raildoc/retriever.py`

**What:** runs vector and BM25 search, merges with **Reciprocal Rank Fusion**: `score = Σ 1/(60 + rank)`.

**Why:** cosine scores (0-1) and BM25 scores (0-20+) can't be added directly. RRF only uses ranks, needs no tuning,
and rewards chunks that both methods like. `refresh()` rebuilds BM25 after ingestion.

## 12. `raildoc/metadata_db.py`

**What:** SQLite tables `documents` and `parameters`; `run_readonly_sql()` for LLM-written SQL.

**Why:** three safety layers for text-to-SQL: (1) must start with SELECT/WITH, (2) no `;` (one statement), (3) the connection is opened with `mode=ro`, so even a tricky `WITH ... DELETE` fails (there's a test for it).
`with self._conn() as con:` commits on success and rolls back on error = a transaction.

**Interview Q:** *What is SQL injection and how do you prevent it?* User input concatenated into SQL; prevented with `?` placeholders (see `search_parameters`). For LLM-generated SQL, use read-only access.

## 13. `raildoc/calculators.py`

**What:** equilibrium cant `E = 11.8·V²/R`, cant deficiency, minimum radius, max speed, gradient.

**Why:** LLMs are bad at arithmetic. The agent retrieves limits from the documents and passes them to these
deterministic functions. Where does 11.8 come from? `1500 mm / (3.6² × 9.81)`: rail-centre distance, km/h → m/s conversion, gravity.

## 14. `raildoc/tools.py`

**What:** the 7 tools the agent can use, as normal Python methods.

**Why:** LlamaIndex turns the **name, type hints and docstring** of each method into the tool schema the LLM sees, so
docstrings are effectively prompts. They say *when* to use the tool ("prefer this over search for a specific limit")
and the calculator docstrings say "look up limits FIRST". Tools return short strings with citations and catch errors
so the LLM gets a useful message instead of a crash.

## 15. `raildoc/llm.py` and `raildoc/agent.py`

**What:** `build_llm()` returns an Ollama or OpenAI-compatible LLM. `RailDocAgent` wraps a LlamaIndex
`FunctionAgent` (native tool calling) or `ReActAgent` (text-based Thought → Action → Observation loop).

**Why:**
- Low temperature (0.1) → factual, repeatable answers.
- System prompt rules: always use tools, never compute yourself, always cite, admit when the answer isn't there.
- `achat()` returns the answer **and the tool calls**, so the UI can show *how* the answer was found (transparency for engineers).
- Chat history is passed explicitly each turn (stateless), which works across API requests and Streamlit reruns.

**Interview Q:** *FunctionAgent vs ReAct?* Function calling uses structured JSON from models trained for it (more reliable). ReAct works with any model by parsing text, but can fail if the model breaks the format.

**Interview Q:** *How does the agent chain tools?* Example: "check this curve" → `lookup_parameter("cant deficiency")` → reads 130 mm → `check_curve_design(..., max_deficiency_mm=130)` → answer.

## 16. `raildoc/services.py`

**What:** builds all components once and connects them (a small dependency-injection container). The agent is built lazily, so search works even without an LLM.

## 17. `raildoc/api.py`

**What:** FastAPI endpoints `/health`, `/documents`, `/ingest`, `/search`, `/parameters`, `/ask`.

**Why:** Pydantic models validate input (e.g. `top_k` between 1 and 20, `mode` must be hybrid/vector/keyword) and generate OpenAPI docs at `/docs` automatically. `lifespan` loads the embedding model once at startup. Errors map to HTTP codes (415 wrong file type, 422 parse failure, 503 LLM down).

## 18. `app/streamlit_app.py`

**What:** chat UI with document upload, a document table, Agent / Search-only mode, and expandable tool traces.

**Why:** `@st.cache_resource` keeps models loaded across reruns (Streamlit reruns the whole script on every click). `st.session_state` stores the conversation.

## 19. `scripts/evaluate.py`

**What:** Hit@k and MRR for each retrieval mode, saved as CSV + chart.

**Why:** you can't improve what you don't measure. Use it to justify choices (chunk size, embedding model, hybrid vs vector).
**Hit@k** = how often the right section is in the top k; **MRR** = average of 1/rank of the first right result.

## 20. Tests, Docker, CI

- `tests/`: 35 offline tests + 1 agent test with a scripted fake LLM (`ScriptedLLM` replays the ReAct protocol).
- `Dockerfile`: CPU-only torch (smaller image), dependencies installed before copying code (layer caching), embedding model downloaded at build time.
- `docker-compose.yml`: API, UI and Ollama; inside Docker the API reaches Ollama at `http://ollama:11434` (service name), not localhost.
- `.github/workflows/ci.yml`: runs the tests on every push → the green badge in the README.

---

## First-run checklist on your laptop

1. `pip install -r requirements.txt`, then `pytest -q`: all tests should pass, **including `test_agent.py`**.
2. `python scripts/ingest.py data/samples`: this uses PyMuPDF + Chroma + the bge model (downloads ~130 MB once).
3. `python scripts/evaluate.py`: note your numbers.
4. `ollama pull qwen2.5:7b`, then `python scripts/ask.py "Check a curve: 160 km/h, radius 1200 m, applied cant 100 mm on ballasted track"`. You should see `lookup_parameter` then `check_curve_design` in the trace.
5. `streamlit run app/streamlit_app.py`: take a screenshot or GIF for the README.

## Ideas to extend it yourself (and talk about in interviews)

- Add a cross-encoder re-ranker (`BAAI/bge-reranker-base`) after hybrid search and measure the MRR change.
- Ingest German documents with `BAAI/bge-m3` (multilingual), relevant for German rail companies.
- Generate synthetic question/answer pairs from your chunks and fine-tune the embedding model on them.
- Add an LLM-as-judge evaluation for answer faithfulness (does every claim have a citation?).
