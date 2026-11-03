"""REST API (FastAPI).

    uvicorn raildoc.api:app --reload      ->  interactive docs at http://localhost:8000/docs

Endpoints
  GET  /health         liveness + index size
  GET  /documents      ingested documents
  POST /ingest         upload a PDF/HTML/MD file
  POST /search         hybrid retrieval (no LLM needed)
  POST /parameters     exact parameter lookup
  POST /ask            full agent answer with tool trace
"""

from __future__ import annotations

import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from pydantic import BaseModel, Field

from .ingestion.loaders import SUPPORTED
from .services import Services, build_services

state: dict[str, Services] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["svc"] = build_services()   # load models once at startup, not per request
    yield
    state.clear()


app = FastAPI(title="RailDoc Agent API", version="0.1.0", lifespan=lifespan)


def svc() -> Services:
    return state["svc"]


# ------------------------------------------------------------------ schemas
class SearchRequest(BaseModel):
    query: str = Field(..., min_length=2)
    top_k: int = Field(5, ge=1, le=20)
    mode: str = Field("hybrid", pattern="^(hybrid|vector|keyword)$")
    source: str | None = None


class SearchHit(BaseModel):
    text: str
    source: str
    page: int | None
    section: str
    kind: str
    score: float


class Message(BaseModel):
    role: str = Field(..., pattern="^(user|assistant)$")
    content: str


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2)
    history: list[Message] = []


class ToolCallOut(BaseModel):
    name: str
    arguments: dict
    output: str


class AskResponse(BaseModel):
    answer: str
    tool_calls: list[ToolCallOut]


class ParameterRequest(BaseModel):
    keyword: str = Field(..., min_length=2)


# ---------------------------------------------------------------- endpoints
@app.get("/health")
def health():
    return {"status": "ok", "chunks": svc().store.count(), "embedding_model": svc().embedder.name}


@app.get("/documents")
def documents():
    return svc().db.list_documents()


@app.post("/ingest")
def ingest(file: UploadFile, parser: str = "auto", force: bool = False):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in SUPPORTED:
        raise HTTPException(415, f"Unsupported file type {ext!r}")
    # keep the original file name: it becomes the citation source
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / Path(file.filename).name
        with dest.open("wb") as f:
            shutil.copyfileobj(file.file, f)
        report = svc().ingest(dest, parser=parser, force=force)
    if report.status == "error":
        raise HTTPException(422, report.message)
    return report.__dict__


@app.post("/search", response_model=list[SearchHit])
def search(req: SearchRequest):
    results = svc().retriever.search(req.query, k=req.top_k, mode=req.mode, source=req.source)
    return [SearchHit(text=r.chunk.text, source=r.chunk.source, page=r.chunk.page, section=r.chunk.section, kind=r.chunk.kind, score=r.score) for r in results]


@app.post("/parameters")
def parameters(req: ParameterRequest):
    return svc().db.search_parameters(req.keyword)


@app.post("/ask", response_model=AskResponse)
async def ask(req: AskRequest):
    try:
        agent = svc().agent()
        ans = await agent.achat(req.question, [m.model_dump() for m in req.history])
    except Exception as exc:  # e.g. Ollama not running
        raise HTTPException(503, f"Agent unavailable: {exc}") from exc
    return AskResponse(answer=ans.text, tool_calls=[ToolCallOut(**tc.__dict__) for tc in ans.tool_calls])
