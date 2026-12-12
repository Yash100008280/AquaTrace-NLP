
import json

from pathlib import Path

from src.retrieval.bm25 import BM25


ROOT = Path(__file__).resolve().parents[2]

CHUNKS_FILE = (
    ROOT / "data" / "processed" / "chunks.jsonl"
)


def load_chunks() -> list[dict]:

    with CHUNKS_FILE.open(
        encoding="utf-8"
    ) as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def main():

    documents = load_chunks()

    engine = BM25(k1=1.5, b=0.75)

    engine.fit(documents)

    print(f"Indexed {len(documents)} chunks")

    while True:

        query = input("\nEnter your question: ").strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        results = engine.search(query, top_k=5)

        if not results:

            print("No matching evidence found.")

            continue

        for rank, result in enumerate(results, start=1):

            print(f"\nResult {rank}")

            print(f"Score: {result['score']:.4f}")

            print(f"Source: {result['source_path']}")

            print(f"Location: {result['locator']}")

            print(result["text"][:500])

            print("-" * 50)


if __name__ == "__main__":

    main()
