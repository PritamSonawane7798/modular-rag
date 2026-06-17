"""Interactive CLI.  Run:  python main.py  (after `python -m rag_agent.ingest`)"""
import logging

from rag_agent.graph import agent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
)


def main() -> None:
    print("Modular RAG Agent — type 'exit' to quit\n")
    while True:
        question = input("You: ").strip()
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break

        result = agent.invoke({"question": question})

        print(f"\n[intent: {result.get('intent')}]")
        print(f"Agent: {result['answer']}")
        if result.get("sources"):
            print(f"Sources: {', '.join(dict.fromkeys(result['sources']))}")
        print()


if __name__ == "__main__":
    main()
