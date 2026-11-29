"""Role-scoped in-memory exact query cache with admin mutation invalidation."""

from dataclasses import dataclass
from threading import Lock


@dataclass(slots=True)
class CachedAnswer:
    """Cached grounded answer and citation chunks for a specific role."""

    answer: str
    chunks: list[dict]
    rewritten_query: str


_CACHE: dict[tuple[str, str], CachedAnswer] = {}
_LOCK = Lock()
_MAX_ENTRIES = 256


def _normalize(query: str) -> str:
    return " ".join(query.lower().split())


def get_cached_answer(user_role: str, query: str) -> CachedAnswer | None:
    """Fetch cached answer scoped strictly to user_role."""
    key = (user_role, _normalize(query))
    with _LOCK:
        return _CACHE.get(key)


def set_cached_answer(user_role: str, query: str, entry: CachedAnswer) -> None:
    """Store a grounded answer under (user_role, normalized_query)."""
    key = (user_role, _normalize(query))
    with _LOCK:
        if len(_CACHE) >= _MAX_ENTRIES:
            _CACHE.clear()
        _CACHE[key] = entry


def invalidate_cache() -> None:
    """Clear all cached answers when documents, chunks, or roles change."""
    with _LOCK:
        _CACHE.clear()
