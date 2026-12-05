"""FastAPI application entrypoint for MemOS."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api import chat_router, memory_router, settings_router, versions_router
from backend.config import TOKEN_BUDGET
from backend.providers.registry import ProviderRegistry
from backend.storage.blob_store import BlobStore
from backend.storage.db import init_db
from backend.storage.vector_store import VectorStore


@asynccontextmanager
async def lifespan(fastapi_app: FastAPI):
    """Initialize SQLite tables, stores, and the runtime ProviderRegistry on startup."""
    init_db(getattr(fastapi_app.state, "db_engine", None))
    if getattr(fastapi_app.state, "blob_store", None) is None:
        fastapi_app.state.blob_store = BlobStore()
    if getattr(fastapi_app.state, "vector_store", None) is None:
        fastapi_app.state.vector_store = VectorStore()
    if getattr(fastapi_app.state, "provider_registry", None) is None:
        fastapi_app.state.provider_registry = ProviderRegistry()
    if getattr(fastapi_app.state, "token_budget", None) is None:
        fastapi_app.state.token_budget = TOKEN_BUDGET
    yield


app = FastAPI(
    title="MemOS",
    description="OS-Inspired, Version-Controlled Context Memory System for Long-Running AI Agents",
    version="0.3.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat_router)
app.include_router(memory_router)
app.include_router(versions_router)
app.include_router(settings_router)


@app.get("/health")
def health_check() -> dict[str, str]:
    """Readiness check endpoint."""
    return {"status": "ok", "phase": "3"}
