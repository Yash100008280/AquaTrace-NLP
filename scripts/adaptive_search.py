
import argparse

from src.retrieval.adaptive_retriever import (
    AdaptiveRetriever
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=[
            "adaptive",
            "bm25",
            "semantic",
            "graph",
            "all"
        ],
        default="adaptive"
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5
    )

    # NEW: Number of candidates per engine
    parser.add_argument(
        "--candidate-k",
        type=int,
        default=20
    )

    # NEW: RRF smoothing constant
    parser.add_argument(
        "--rrf-k",
        type=float,
        default=60
    )

    args = parser.parse_args()

    retriever = AdaptiveRetriever()

    print("\nAquaTrace Hybrid Retrieval")

    print("Mode:", args.mode)

    print("Top K:", args.top_k)

    print("Candidate K:", args.candidate_k)

    print("RRF K:", args.rrf_k)

    print("Type 'exit' to stop.")

    while True:

        query = input("\nQuery: ").strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        response = retriever.search(

            query,

            top_k=args.top_k,

            mode=args.mode,

            candidate_k=args.candidate_k,

            rrf_k=args.rrf_k
        )

        print("\nQUERY UNDERSTANDING")

        print(
            "Primary intent:",
            response["analysis"]["primary_intent"]
        )

        print(
            "Detected intents:",
            response["analysis"]["intents"]
        )

        print(
            "Selected engines:",
            response["selected_engines"]
        )

        print(
            "Attempted engines:",
            response["attempted_engines"]
        )

        print(
            "Loaded engines:",
            response["loaded_engines"]
        )

        print(
            "Fallback used:",
            response["fallback_used"]
        )

        # Individual retrieval results

        for name, execution in (
            response["executions"].items()
        ):

            print("\n" + "=" * 60)

            print("ENGINE:", name.upper())

            print(
                "Results:",
                execution["result_count"]
            )

            print(
                f"Initialization: "
                f"{execution['initialization_ms']:.3f} ms"
            )

            print(
                f"Search: "
                f"{execution['search_ms']:.3f} ms"
            )

            for result in execution["results"][:args.top_k]:

                print(
                    "\nRank:",
                    result["retrieval_rank"]
                )

                print(
                    "Score:",
                    round(result["score"], 4)
                )

                print(
                    "Source:",
                    result["source_path"]
                )

                print(
                    "Locator:",
                    result["locator"]
                )

                print(result["text"][:300])

        # Display retrieval errors

        if response["errors"]:

            print("\nENGINE ERRORS")

            for name, error in (
                response["errors"].items()
            ):

                print(name, error)

        # NEW: Final RRF results

        print("\n" + "=" * 60)

        print("FINAL FUSED RESULTS")

        print("=" * 60)

        if not response["fused_results"]:

            print("No evidence retrieved.")

        for result in response["fused_results"]:

            print(
                "\nRank:",
                result["fusion_rank"]
            )

            print(
                "Chunk ID:",
                result["chunk_id"]
            )

            print(
                "RRF score:",
                round(result["rrf_score"], 6)
            )

            print(
                "Methods:",
                result["retrieval_methods"]
            )

            print(
                "Engine ranks:",
                result["engine_ranks"]
            )

            print(
                "Original scores:",
                result["engine_scores"]
            )

            print(
                "Contributions:",
                result["contributions"]
            )

            print(
                "Source:",
                result["source_path"]
            )

            print(
                "Locator:",
                result["locator"]
            )

            print(
                "\nEvidence:",
                result["text"][:500]
            )

            print("-" * 60)

        print(
            f"\nFusion time: "
            f"{response['fusion_ms']:.3f} ms"
        )

        print(
            f"Total latency: "
            f"{response['total_latency_ms']:.3f} ms"
        )


if __name__ == "__main__":

    main()
