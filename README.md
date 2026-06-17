# Modular RAG Agent

A short, practical demo of a production-style modular RAG pipeline built on **LangGraph**, combining **intent classification**, **multi-source retrieval** (vector store + knowledge graph), **RRF fusion**, grounded generation, and **LangSmith observability**.

## Architecture

```
                classify_intent
               /               \
         chitchat        factual / relational
            |             /             \
            |     retrieve_vector   retrieve_graph    (parallel fan-out)
            |             \             /
           END            fuse (RRF, dedup)
                            |
                         generate (grounded, cited)
                            |
                           END
```

| Module | Responsibility |
|---|---|
| `rag_agent/config.py` | Validated env-based settings (12-factor) |
| `rag_agent/state.py` | Typed graph state + reducer for parallel writes |
| `rag_agent/intent.py` | LLM intent classifier (structured output) + rule fallback |
| `rag_agent/retrievers/vector.py` | Chroma semantic search |
| `rag_agent/retrievers/graph.py` | Knowledge graph (entity link → 1-hop traversal) |
| `rag_agent/fusion.py` | Reciprocal Rank Fusion across sources |
| `rag_agent/generation.py` | Context-only answer with source citations |
| `rag_agent/graph.py` | LangGraph wiring: routing + parallel retrieval |
| `rag_agent/ingest.py` | Loads sample docs + triples into both stores |

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # add your OPENAI_API_KEY (and LangSmith keys)

python -m rag_agent.ingest  # populate Chroma + the knowledge graph
python main.py
```

Try:
- `What is reciprocal rank fusion?` → factual_qa, vector store dominates
- `How is LangGraph related to LangSmith?` → relational_qa, KG contributes triples
- `hey there` → chitchat, retrieval skipped entirely

## LangSmith observability

Set in `.env`:

```
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=lsv2_...
LANGCHAIN_PROJECT=modular-rag-agent
```

Every run is then traced automatically — each graph node (intent, both retrievers, fusion, generation) appears as a span with inputs/outputs, latency, and token usage. No code changes needed; LangChain reads these env vars. In the LangSmith UI you can replay runs, build eval datasets from traces, and attach feedback scores.

## Production methods demonstrated

1. **Modularity** — every stage is a pure function over typed state; swap Chroma for pgvector or NetworkX for Neo4j without touching the graph wiring.
2. **Typed state with reducers** — `Annotated[list[Document], merge_docs]` lets parallel retrievers write concurrently without race conditions.
3. **Routing before retrieval** — chitchat skips retrieval entirely, saving latency and cost.
4. **Parallel fan-out** — vector and graph retrieval run in the same superstep, so total latency ≈ max(sources), not sum.
5. **Fail-soft retrievers** — any source that errors returns `[]` and is logged; one broken backend never 500s the whole request.
6. **Rank-based fusion (RRF)** — no fragile score normalization across heterogeneous retrievers; built-in dedup.
7. **Grounded generation** — the model is instructed to answer only from context and to admit insufficiency; sources are returned for attribution.
8. **Structured outputs** — intent classification returns a validated Pydantic object, never parsed free text, with a deterministic fallback.
9. **Config & secrets via environment** — `pydantic-settings`, `.env.example` checked in, real `.env` ignored.
10. **Observability by default** — LangSmith tracing on every node, plus standard `logging` for log aggregation.

## Hardening checklist for real deployments

- Persistence: LangGraph checkpointer (Postgres/Redis) + `thread_id` for resumable, multi-turn sessions.
- Serve via FastAPI with `agent.astream()` for token streaming.
- Replace naive entity linking with NER / LLM extraction; back the KG with Neo4j.
- Add a reranker (e.g. cross-encoder) after fusion for higher precision.
- LangSmith evaluations as CI regression tests on a golden Q&A dataset.
- Rate limiting, request timeouts, and retries (`llm.with_retry()`).
