"""Single source of truth for the agent's state flowing through LangGraph."""
from typing import Annotated, Literal, TypedDict

from langchain_core.documents import Document

Intent = Literal["factual_qa", "relational_qa", "chitchat"]


def merge_docs(left: list[Document], right: list[Document]) -> list[Document]:
    """Reducer so parallel retriever nodes can append without clobbering."""
    return (left or []) + (right or [])


class AgentState(TypedDict, total=False):
    question: str
    intent: Intent
    # Parallel branches write here concurrently -> needs a reducer
    retrieved: Annotated[list[Document], merge_docs]
    fused: list[Document]
    answer: str
    sources: list[str]
