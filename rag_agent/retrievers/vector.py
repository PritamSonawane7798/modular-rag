"""Vector store retrieval source (semantic similarity)."""
import logging

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from ..config import get_settings
from ..state import AgentState

logger = logging.getLogger(__name__)


def get_vectorstore() -> Chroma:
    s = get_settings()
    return Chroma(
        collection_name=s.collection_name,
        persist_directory=s.chroma_dir,
        embedding_function=OpenAIEmbeddings(model=s.embedding_model),
    )


def retrieve_vector(state: AgentState) -> dict:
    """LangGraph node: semantic search. Fails soft (empty list) so one bad
    source never takes down the whole pipeline."""
    s = get_settings()
    try:
        docs: list[Document] = get_vectorstore().similarity_search(
            state["question"], k=s.vector_top_k
        )
        for d in docs:
            d.metadata["retriever"] = "vector"
        logger.info("vector retrieved %d docs", len(docs))
        return {"retrieved": docs}
    except Exception:
        logger.exception("Vector retrieval failed")
        return {"retrieved": []}
