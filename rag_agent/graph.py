r"""LangGraph assembly.

Topology:

                 classify_intent
                /               \
          (chitchat)        (factual / relational)
              |               /            \
           chitchat    retrieve_vector  retrieve_graph   <- run in PARALLEL
              |               \            /
             END                  fuse
                                   |
                                generate -> END

Production notes:
- Parallel fan-out: both retrievers run concurrently in one superstep;
  the `retrieved` reducer in state.py merges their outputs safely.
- The compiled graph is a singleton; pass a `thread_id` + a real checkpointer
  (e.g. Postgres) to make runs durable/resumable.
"""
from langgraph.graph import END, START, StateGraph

from .fusion import fuse
from .generation import chitchat, generate
from .intent import classify_intent
from .retrievers.graph import retrieve_graph
from .retrievers.vector import retrieve_vector
from .state import AgentState


def route_after_intent(state: AgentState) -> list[str]:
    if state["intent"] == "chitchat":
        return ["chitchat"]
    # Fan out to both sources; fusion will rank what comes back.
    return ["retrieve_vector", "retrieve_graph"]


def build_graph():
    g = StateGraph(AgentState)

    g.add_node("classify_intent", classify_intent)
    g.add_node("retrieve_vector", retrieve_vector)
    g.add_node("retrieve_graph", retrieve_graph)
    g.add_node("fuse", fuse)
    g.add_node("generate", generate)
    g.add_node("chitchat", chitchat)

    g.add_edge(START, "classify_intent")
    g.add_conditional_edges(
        "classify_intent",
        route_after_intent,
        ["chitchat", "retrieve_vector", "retrieve_graph"],
    )
    g.add_edge("retrieve_vector", "fuse")
    g.add_edge("retrieve_graph", "fuse")
    g.add_edge("fuse", "generate")
    g.add_edge("generate", END)
    g.add_edge("chitchat", END)

    return g.compile()


agent = build_graph()
