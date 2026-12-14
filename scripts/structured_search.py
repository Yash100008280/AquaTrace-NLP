
import json
import argparse
import time

from src.retrieval.structured_retriever import (
    StructuredRetriever
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--top-k",
        type=int,
        default=10
    )

    parser.add_argument(
        "--include-unknown",
        action="store_true"
    )

    args = parser.parse_args()

    retriever = StructuredRetriever()

    print("\nAquaTrace Structured Retrieval")

    print("Available facts:", len(retriever.facts))

    print("Type 'exit' to stop.")

    while True:

        query = input("\nQuery: ").strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        start = time.perf_counter()

        response = retriever.search(

            query,

            top_k=args.top_k,

            include_unknown=args.include_unknown
        )

        elapsed = time.perf_counter() - start

        print("\nEXTRACTED CONSTRAINTS")

        print(
            json.dumps(
                response["constraints"],
                indent=4,
                ensure_ascii=False
            )
        )

        print("\nMATCHING STATISTICS")

        print(
            "Total facts:",
            response["total_facts"]
        )

        print(
            "Matched:",
            response["matched_count"]
        )

        print(
            "Unknown:",
            response["unknown_count"]
        )

        print(
            "Mismatched:",
            response["mismatched_count"]
        )

        print(
            "Excluded:",
            response["excluded_count"]
        )

        print("\nRESULTS")

        for index, result in enumerate(
            response["results"],
            start=1
        ):

            print("\n" + "=" * 60)

            print("Result:", index)

            print(
                "Status:",
                result["constraint_status"]
            )

            print(
                "Parameter:",
                result.get("parameter")
            )

            print(
                "Value:",
                result.get("normalized_value"),
                result.get("normalized_unit")
            )

            print(
                "Location:",
                result.get("location")
            )

            print(
                "Date:",
                result.get("date")
            )

            print(
                "Checks:",
                result["constraint_checks"]
            )

            print(
                "Source:",
                result.get("source_path")
            )

            print(
                "Locator:",
                result.get("locator")
            )

            print(
                "Evidence:",
                result.get("sentence")
            )

        print(
            f"\nLatency: {elapsed * 1000:.3f} ms"
        )


if __name__ == "__main__":

    main()
