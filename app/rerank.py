"""Cross-encoder reranking using local FlashRank ONNX."""

import time
from functools import lru_cache

from flashrank import Ranker, RerankRequest


@lru_cache(maxsize=1)
def _get_ranker() -> Ranker:
    """Load the lightweight FlashRank ONNX model once per process."""
    return Ranker()


def rerank_chunks(
    query: str,
    candidates: list[dict],
    top_k: int = 5,
) -> tuple[list[dict], float]:
    """Re-score candidate chunks jointly with query and return Top-K."""
    if not candidates:
        return [], 0.0

    t0 = time.perf_counter()
    ranker = _get_ranker()
    passages = [{"id": i, "text": c["content"]} for i, c in enumerate(candidates)]
    results = ranker.rerank(RerankRequest(query=query, passages=passages))
    rerank_ms = (time.perf_counter() - t0) * 1000.0

    ranked: list[dict] = []
    for idx, item in enumerate(results[:top_k], start=1):
        src = dict(candidates[int(item["id"])])
        src["citation_id"] = idx
        src["rerank_score"] = round(float(item["score"]), 4)
        ranked.append(src)
    return ranked, round(rerank_ms, 2)
