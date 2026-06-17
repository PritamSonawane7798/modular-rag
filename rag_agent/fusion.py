"""Fusion node: merge multi-source results with Reciprocal Rank Fusion (RRF).

RRF is the standard production choice for combining heterogeneous retrievers
because it needs no score calibration — only ranks — so vector cosine scores
and graph hits can be merged fairly. score(d) = sum over lists of 1/(k + rank).
"""
import logging
from collections import defaultdict

from langchain_core.documents import Document

from .config import get_settings
from .state import AgentState

logger = logging.getLogger(__name__)


def _dedup_key(doc: Document) -> str:
    return doc.metadata.get("source", "") + "::" + doc.page_content[:120]


def fuse(state: AgentState) -> dict:
    s = get_settings()
    docs = state.get("retrieved", [])

    # Rebuild per-retriever ranked lists from the merged state
    by_retriever: dict[str, list[Document]] = defaultdict(list)
    for d in docs:
        by_retriever[d.metadata.get("retriever", "unknown")].append(d)

    scores: dict[str, float] = defaultdict(float)
    registry: dict[str, Document] = {}
    for ranked in by_retriever.values():
        for rank, doc in enumerate(ranked):
            key = _dedup_key(doc)
            scores[key] += 1.0 / (s.rrf_k + rank + 1)
            registry.setdefault(key, doc)

    fused = [registry[k] for k, _ in
             sorted(scores.items(), key=lambda kv: kv[1], reverse=True)]
    fused = fused[: s.fused_top_k]
    logger.info("fused %d -> %d docs from %s", len(docs), len(fused),
                list(by_retriever))
    return {"fused": fused}
