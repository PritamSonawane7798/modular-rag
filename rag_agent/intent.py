"""Intent classification node.

Production notes:
- Structured output (Pydantic) instead of free-text parsing -> no regex fragility.
- Deterministic rule-based fallback if the LLM call fails -> graceful degradation.
"""
import logging

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from .config import get_settings
from .state import AgentState, Intent

logger = logging.getLogger(__name__)

GREETINGS = ("hi", "hello", "hey", "thanks", "thank you", "bye")
RELATIONAL_CUES = ("related", "relationship", "connected", "depends", "between", "link")


class IntentLabel(BaseModel):
    """Routing decision for the query."""

    intent: Intent = Field(
        description=(
            "factual_qa: needs document lookup. "
            "relational_qa: asks how entities relate (graph traversal helps). "
            "chitchat: greeting/small talk, no retrieval needed."
        )
    )


_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", "Classify the user query for a RAG router. Choose exactly one intent."),
        ("human", "{question}"),
    ]
)


def _rule_fallback(question: str) -> Intent:
    q = question.lower().strip()
    if any(q.startswith(g) or q == g for g in GREETINGS):
        return "chitchat"
    if any(cue in q for cue in RELATIONAL_CUES):
        return "relational_qa"
    return "factual_qa"


def classify_intent(state: AgentState) -> dict:
    s = get_settings()
    question = state["question"]
    try:
        llm = ChatOpenAI(model=s.llm_model, temperature=0).with_structured_output(IntentLabel)
        result: IntentLabel = (_PROMPT | llm).invoke({"question": question})
        intent = result.intent
    except Exception:
        logger.exception("Intent LLM failed; using rule fallback")
        intent = _rule_fallback(question)
    logger.info("intent=%s question=%r", intent, question)
    return {"intent": intent}
