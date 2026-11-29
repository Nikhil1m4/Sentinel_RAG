"""Local embedding runtime using fastembed (BAAI/bge-small-en-v1.5, 384d)."""

from functools import lru_cache

from fastembed import TextEmbedding

from app.config import get_settings


@lru_cache(maxsize=1)
def _get_embed_model() -> TextEmbedding:
    """Load the local ONNX embedding model once per process."""
    settings = get_settings()
    return TextEmbedding(model_name=settings.embed_model)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Compute normalized dense embeddings for a batch of texts."""
    if not texts:
        return []
    model = _get_embed_model()
    return [vec.tolist() for vec in model.embed(texts)]


def format_pgvector(vector: list[float]) -> str:
    """Format a float list into pgvector literal syntax '[0.1,0.2,...]'."""
    return "[" + ",".join(f"{val:.6f}" for val in vector) + "]"
