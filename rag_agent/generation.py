"""Generation nodes: grounded answer with source attribution, plus chitchat."""
import logging

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from .config import get_settings
from .state import AgentState

logger = logging.getLogger(__name__)

_RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Answer using ONLY the provided context. If the context is "
            "insufficient, say so explicitly — do not invent facts. Be concise.",
        ),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ]
)


def generate(state: AgentState) -> dict:
    s = get_settings()
    llm = ChatOpenAI(model=s.llm_model, temperature=s.temperature)
    docs = state.get("fused", [])

    if not docs:
        return {
            "answer": "I couldn't find relevant information in my knowledge sources.",
            "sources": [],
        }

    context = "\n\n".join(
        f"[{i + 1}] ({d.metadata.get('retriever')}) {d.page_content}"
        for i, d in enumerate(docs)
    )
    answer = (_RAG_PROMPT | llm).invoke(
        {"context": context, "question": state["question"]}
    ).content
    sources = [d.metadata.get("source", "unknown") for d in docs]
    return {"answer": answer, "sources": sources}


def chitchat(state: AgentState) -> dict:
    s = get_settings()
    llm = ChatOpenAI(model=s.llm_model, temperature=0.7)
    answer = llm.invoke(
        f"Reply briefly and warmly as a helpful assistant: {state['question']}"
    ).content
    return {"answer": answer, "sources": []}
