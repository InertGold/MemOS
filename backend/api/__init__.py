"""MemOS FastAPI route modules."""

from backend.api.chat import router as chat_router
from backend.api.memory import router as memory_router
from backend.api.settings import router as settings_router
from backend.api.versions import router as versions_router

__all__ = ["chat_router", "memory_router", "settings_router", "versions_router"]
