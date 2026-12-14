
import argparse

from src.retrieval.investigation_retriever import (
    InvestigationRetriever
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--top-k",
        type=int,
        default=5
    )

    parser.add_argument(
        "--candidate-k",
        type=int,
        default=30
    )

    parser.add_argument(
        "--rerank-k",
        type=int,
        default=20
    )

    parser.add_argument(
        "--no-reranker",
        action="store_true"
    )

    parser.add_argument(
        "--no-structured",
        action="store_true"
    )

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

    args = parser.parse_args()

    retriever = InvestigationRetriever()

    print("\nAquaTrace Investigation Retrieval")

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

            candidate_k=args.candidate_k,

            rerank_k=args.rerank_k,

            use_reranker=not args.no_reranker,

            use_structured=not args.no_structured,

            mode=args.mode
        )

        print("\nQUERY UNDERSTANDING")

        print(
            "Intent:",
            response["analysis"]["primary_intent"]
        )

        print(
            "Engines:",
            response["selected_engines"]
        )

        print(
            "Candidates:",
            response["candidate_count"]
        )

        print(
            "Reranking used:",
            response["reranking_used"]
        )

        print("\nTEXTUAL EVIDENCE")

        for rank, result in enumerate(
            response["textual_results"],
            start=1
        ):

            print("\n" + "=" * 60)

            print("Rank:", rank)

            print(
                "Original RRF rank:",
                result.get("fusion_rank")
            )

            print(
                "RRF score:",
                result.get("rrf_score")
            )

            print(
                "Cross-encoder score:",
                result.get("reranker_score")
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
                result["text"][:500]
            )

        structured = response[
            "structured_response"
        ]

        if structured is not None:

            print("\nSTRUCTURED EVIDENCE")

            print(
                "Matched:",
                structured["matched_count"]
            )

            print(
                "Unknown:",
                structured["unknown_count"]
            )

            for fact in structured["results"]:

                print("\nStatus:",
                      fact["constraint_status"])

                print(
                    "Parameter:",
                    fact.get("parameter")
                )

                print(
                    "Value:",
                    fact.get("normalized_value"),
                    fact.get("normalized_unit")
                )

                print(
                    "Date:",
                    fact.get("date")
                )

                print(
                    "Location:",
                    fact.get("location")
                )

                print(
                    "Source:",
                    fact.get("source_path")
                )

                print(
                    "Locator:",
                    fact.get("locator")
                )

                print(
                    "Evidence:",
                    fact.get("sentence")
                )

        print("\nPERFORMANCE")

        print(
            f"Retrieval: "
            f"{response['retrieval_ms']:.3f} ms"
        )

        print(
            f"Reranking: "
            f"{response['reranking_ms']:.3f} ms"
        )

        print(
            f"Total: "
            f"{response['total_latency_ms']:.3f} ms"
        )

        if response["errors"]:

            print(
                "Errors:",
                response["errors"]
            )


if __name__ == "__main__":

    main()
