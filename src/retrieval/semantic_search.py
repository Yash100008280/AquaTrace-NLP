
import argparse
import time

from pathlib import Path

from src.retrieval.semantic import SemanticRetriever


ROOT = Path(__file__).resolve().parents[2]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--index-type",
        choices=["flat", "hnsw"],
        default="flat"
    )

    args = parser.parse_args()

    directory = (
        ROOT
        / "data"
        / "processed"
        / "semantic_index"
        / args.index_type
    )

    retriever = SemanticRetriever.load(directory)

    print("AquaTrace Semantic Search")

    print("Index:", args.index_type)

    print("Vectors:", retriever.index.index.ntotal)

    while True:

        query = input("\nEnter your question: ").strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        start = time.perf_counter()

        results = retriever.search(query, top_k=5)

        latency = (
            time.perf_counter() - start
        ) * 1000

        print(f"\nSearch latency: {latency:.2f} ms")

        for rank, result in enumerate(results, start=1):

            print(f"\nResult {rank}")

            print(f"Score: {result['score']:.4f}")

            print("Source:", result["source_path"])

            print("Location:", result["locator"])

            print("Evidence:", result["text"])

            print("-" * 50)


if __name__ == "__main__":

    main()
