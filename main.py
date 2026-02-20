import os
import shutil
import tempfile
from contextlib import asynccontextmanager
from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.ingestion import ingest_file, load_vectorstore, FAISS_INDEX_PATH
from app.retrieval import RAGPipeline
from app.summarization import ContractSummarizer

_rag_pipeline: RAGPipeline | None = None
_summarizer: ContractSummarizer | None = None
_current_text: str = ""


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _rag_pipeline
    api_key = os.getenv("XAI_API_KEY", "")
    if api_key and os.path.exists(FAISS_INDEX_PATH):
        try:
            vs = load_vectorstore(api_key)
            _rag_pipeline = RAGPipeline(vs, api_key)
            print("[Startup] Loaded existing FAISS index.")
        except Exception as e:
            print(f"[Startup] Could not load existing index: {e}")
    yield


app = FastAPI(title="Smart Contract Assistant API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    question: str
    api_key: str = ""


class SummarizeRequest(BaseModel):
    api_key: str = ""


class IngestResponse(BaseModel):
    message: str
    num_chunks: int


def _resolve_api_key(provided: str) -> str:
    key = provided or os.getenv("XAI_API_KEY", "")
    if not key:
        raise HTTPException(status_code=400, detail="xAI API key required.")
    return key


@app.get("/health")
async def health():
    return {"status": "ok", "index_loaded": _rag_pipeline is not None}


@app.post("/ingest", response_model=IngestResponse)
async def ingest(file: UploadFile = File(...), api_key: str = ""):
    global _rag_pipeline, _summarizer, _current_text

    resolved_key = _resolve_api_key(api_key)
    suffix = os.path.splitext(file.filename)[-1].lower()

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        vs, num_chunks = ingest_file(tmp_path, resolved_key)
        from app.ingestion import extract_text
        _current_text = extract_text(tmp_path)
    finally:
        os.unlink(tmp_path)

    _rag_pipeline = RAGPipeline(vs, resolved_key)
    _summarizer = ContractSummarizer(resolved_key)

    return IngestResponse(
        message=f"Document '{file.filename}' ingested successfully.",
        num_chunks=num_chunks,
    )


@app.post("/ask")
async def ask(body: AskRequest):
    global _rag_pipeline
    if _rag_pipeline is None:
        raise HTTPException(status_code=400, detail="No document ingested yet.")
    answer = _rag_pipeline.ask(body.question)
    return {"answer": answer}


@app.post("/summarize")
async def summarize(body: SummarizeRequest):
    global _summarizer, _current_text
    if _summarizer is None:
        raise HTTPException(status_code=400, detail="No document ingested yet.")
    if not _current_text:
        raise HTTPException(status_code=400, detail="Document text not available.")
    summary = _summarizer.summarize(_current_text)
    return {"summary": summary}


@app.post("/reset")
async def reset():
    global _rag_pipeline
    if _rag_pipeline:
        _rag_pipeline.reset_memory()
    return {"message": "Conversation history cleared."}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)