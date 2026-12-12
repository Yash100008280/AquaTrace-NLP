
import argparse
import time

from pathlib import Path

from src.retrieval.search import load_chunks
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

    documents = load_chunks()

    if not documents:
        raise ValueError("No document chunks available")

    print(f"Loaded {len(documents)} chunks")

    retriever = SemanticRetriever(
        index_type=args.index_type
    )

    start = time.perf_counter()

    retriever.fit(documents)

    elapsed = time.perf_counter() - start

    output_directory = (
        ROOT
        / "data"
        / "processed"
        / "semantic_index"
        / args.index_type
    )

    retriever.save(output_directory)

    print("\nIndex construction complete")

    print("Index type:", args.index_type)

    print("Vectors:", retriever.index.index.ntotal)

    print("Dimensions:", retriever.encoder.dimension)

    print(f"Build time: {elapsed:.2f} seconds")

    print("Saved to:", output_directory)


if __name__ == "__main__":

    main()
