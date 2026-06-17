"""Knowledge-graph retrieval source.

A NetworkX graph persisted to JSON keeps the demo dependency-free; the
interface (entity linking -> 1-hop traversal -> verbalized triples) is the
same pattern you'd use against Neo4j in production — only `KnowledgeGraph`
would be swapped for a Cypher-backed implementation.
"""
import json
import logging
from pathlib import Path

import networkx as nx
from langchain_core.documents import Document

from ..config import get_settings
from ..state import AgentState

logger = logging.getLogger(__name__)


class KnowledgeGraph:
    def __init__(self, path: str):
        self.path = Path(path)
        self.g = nx.DiGraph()
        if self.path.exists():
            data = json.loads(self.path.read_text())
            self.g = nx.node_link_graph(data, directed=True, edges="links")

    def add_triples(self, triples: list[tuple[str, str, str]]) -> None:
        for head, relation, tail in triples:
            self.g.add_edge(head.lower(), tail.lower(), relation=relation,
                            head_label=head, tail_label=tail)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(nx.node_link_data(self.g, edges="links")))

    def link_entities(self, question: str) -> list[str]:
        """Naive entity linking: graph nodes mentioned in the question.
        In production: NER model or LLM-based entity extraction."""
        q = question.lower()
        return [n for n in self.g.nodes if n in q]

    def neighborhood(self, entity: str) -> list[str]:
        """Verbalize 1-hop triples around an entity."""
        facts = []
        for _, tail, attrs in self.g.out_edges(entity, data=True):
            facts.append(f"{attrs.get('head_label', entity)} {attrs['relation']} "
                         f"{attrs.get('tail_label', tail)}.")
        for head, _, attrs in self.g.in_edges(entity, data=True):
            facts.append(f"{attrs.get('head_label', head)} {attrs['relation']} "
                         f"{attrs.get('tail_label', entity)}.")
        return facts


def retrieve_graph(state: AgentState) -> dict:
    """LangGraph node: entity-centric retrieval. Fails soft like the others."""
    s = get_settings()
    try:
        kg = KnowledgeGraph(s.kg_path)
        docs: list[Document] = []
        for entity in kg.link_entities(state["question"]):
            facts = kg.neighborhood(entity)[: s.kg_top_k]
            if facts:
                docs.append(
                    Document(
                        page_content=" ".join(facts),
                        metadata={"retriever": "graph", "source": f"kg:{entity}"},
                    )
                )
        logger.info("graph retrieved %d entity neighborhoods", len(docs))
        return {"retrieved": docs}
    except Exception:
        logger.exception("Graph retrieval failed")
        return {"retrieved": []}
