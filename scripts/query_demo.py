
import json
import time

from src.retrieval.query_analyzer import (
    QueryAnalyzer
)


def main():

    analyzer = QueryAnalyzer(
        use_transformer=False
    )

    print("\nAquaTrace Query Understanding")

    print("Type 'exit' to stop.")

    while True:

        query = input("\nQuery: ").strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        start = time.perf_counter()

        result = analyzer.analyze(query)

        elapsed = time.perf_counter() - start

        print(
            json.dumps(
                result,
                indent=4,
                ensure_ascii=False
            )
        )

        print(
            f"\nAnalysis time: "
            f"{elapsed * 1000:.3f} ms"
        )


if __name__ == "__main__":

    main()
