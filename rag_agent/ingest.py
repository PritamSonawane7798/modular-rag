"""Ingest sample data into BOTH knowledge sources.

Run once:  python -m rag_agent.ingest
"""
import logging

from langchain_core.documents import Document

from .config import get_settings
from .retrievers.graph import KnowledgeGraph
from .retrievers.vector import get_vectorstore

logging.basicConfig(level=logging.INFO)

DOCS = [
    Document(
        page_content=(
            "LangGraph is a low-level orchestration framework for building "
            "stateful, multi-step AI agents as graphs of nodes and edges. "
            "It supports cycles, branching, parallel execution, and "
            "checkpointing for durable runs."
        ),
        metadata={"source": "docs/langgraph.md"},
    ),
    Document(
        page_content=(
            "Reciprocal Rank Fusion (RRF) merges ranked lists from multiple "
            "retrievers without score normalization, scoring each document "
            "as the sum of 1/(k + rank) across lists. It is robust when "
            "combining vector search with keyword or graph retrieval."
        ),
        metadata={"source": "docs/fusion.md"},
    ),
    Document(
        page_content=(
            "LangSmith provides tracing, evaluation, and monitoring for LLM "
            "applications. Enabling LANGCHAIN_TRACING_V2 captures every node "
            "run, prompt, and token count of a LangGraph agent automatically."
        ),
        metadata={"source": "docs/langsmith.md"},
    ),
    Document(
        page_content=(
            "A hybrid RAG system combines a vector store for semantic recall "
            "with a knowledge graph for precise relational facts, fusing "
            "results before generation to reduce hallucinations."
        ),
        metadata={"source": "docs/hybrid_rag.md"},
    ),
]

TRIPLES = [
    ("LangGraph", "is built by", "LangChain"),
    ("LangGraph", "integrates with", "LangSmith"),
    ("LangSmith", "provides", "observability"),
    ("RAG", "uses", "vector store"),
    ("RAG", "uses", "knowledge graph"),
    ("knowledge graph", "stores", "entity relationships"),
    ("vector store", "enables", "semantic search"),
]


def main() -> None:
    s = get_settings()

    vs = get_vectorstore()
    vs.add_documents(DOCS)
    logging.info("Ingested %d documents into Chroma (%s)", len(DOCS), s.chroma_dir)

    kg = KnowledgeGraph(s.kg_path)
    kg.add_triples(TRIPLES)
    kg.save()
    logging.info("Ingested %d triples into KG (%s)", len(TRIPLES), s.kg_path)


if __name__ == "__main__":
    main()
