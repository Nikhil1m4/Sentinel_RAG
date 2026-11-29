"""FastAPI application entry point for SentinelRAG KBMS."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse

from app.admin import router as admin_router
from app.chat_router import router as chat_router
from app.config import BASE_DIR, get_settings
from app.db import check_db_health, close_db_pool, init_db_pool
from app.docs_router import router as docs_router
from app.embeddings import _get_embed_model
from app.rerank import _get_ranker
from app.storage import check_bucket_health
from app.submissions import router as submissions_router


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialize DB pool and pre-warm local ONNX models so first query is fast."""
    init_db_pool()
    _get_embed_model()
    _get_ranker()
    yield
    close_db_pool()


app = FastAPI(
    title="SentinelRAG KBMS",
    description="Role-Aware Hybrid RAG + PDF Knowledge Base Management System",
    version="0.7.0",
    lifespan=lifespan,
)
app.include_router(submissions_router)
app.include_router(admin_router)
app.include_router(docs_router)
app.include_router(chat_router)


@app.get("/", include_in_schema=False)
def serve_ui() -> FileResponse:
    """Serve the unified Member + Admin single-page web dashboard."""
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.get("/health")
async def health() -> JSONResponse:
    """Verify PostgreSQL schema and Supabase Storage bucket connectivity."""
    settings = get_settings()
    db_status = check_db_health()
    storage_status = await check_bucket_health()
    groq_configured = bool(settings.groq_api_key) and "<your_groq_api_key>" not in settings.groq_api_key

    healthy = db_status.get("status") == "connected" and storage_status.get("status") == "connected"
    payload = {
        "status": "ok" if healthy else "degraded",
        "postgres": db_status,
        "storage": storage_status,
        "llm": {
            "provider": settings.llm_provider,
            "model": settings.llm_model,
            "configured": groq_configured,
        },
    }
    return JSONResponse(content=payload, status_code=200 if healthy else 503)
