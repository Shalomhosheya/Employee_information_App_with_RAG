import argparse
import sys
from rag import RAGPipeline


def format_sources(sources):
    seen = set()
    unique = []
    for src in sources:
        key = (src.get("source"), src.get("page"))
        if key not in seen:
            seen.add(key)
            unique.append(f"{key[0]} (page {key[1]})")
    return ", ".join(unique)


def main():
    parser = argparse.ArgumentParser(description="RAG Question-Answering CLI")
    parser.add_argument(
        "--docs-dir",
        default="documents",
        help="Directory containing PDF documents (default: documents)",
    )
    parser.add_argument(
        "--persist-dir",
        default="chroma_db",
        help="ChromaDB persistence directory (default: chroma_db)",
    )
    parser.add_argument(
        "--ingest",
        action="store_true",
        help="Ingest documents from --docs-dir and exit",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Clear existing index and re-ingest all documents",
    )
    parser.add_argument(
        "--ask",
        type=str,
        help="Ask a single question and exit",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=4,
        help="Number of chunks to retrieve per query (default: 4)",
    )
    parser.add_argument(
        "--local",
        action="store_true",
        help="Run offline using local embeddings and extractive answers without OpenAI API",
    )
    args = parser.parse_args()

    pipeline = RAGPipeline(persist_dir=args.persist_dir, use_local=args.local)

    if args.rebuild or args.ingest or pipeline.vector_store.count() == 0:
        print(f"Indexing PDFs from '{args.docs_dir}'...")
        indexed = pipeline.ingest(
            documents_dir=args.docs_dir,
            rebuild=args.rebuild,
        )
        print(f"Indexed {indexed} chunks (total in store: {pipeline.vector_store.count()}).")
        if args.ingest and not args.ask:
            return

    if args.ask:
        result = pipeline.ask(args.ask, top_k=args.top_k)
        print("\nAnswer:")
        print(result["answer"])
        if result["sources"]:
            print(f"\nSources: {format_sources(result['sources'])}")
        return

    print("\nRAG System ready. Type your question or 'exit' to quit.\n")
    while True:
        try:
            question = input("Question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            print("Exiting.")
            break

        try:
            result = pipeline.ask(question, top_k=args.top_k)
            print(f"\nAnswer:\n{result['answer']}")
            if result["sources"]:
                print(f"\nSources: {format_sources(result['sources'])}")
            print()
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)


if __name__ == "__main__":
    main()
