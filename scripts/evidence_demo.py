
import argparse
import json

from pathlib import Path

from src.reasoning.multi_hop_retriever import (
    MultiHopRetriever
)

from src.reasoning.evidence_aggregator import (
    EvidenceAggregator
)


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = (
    ROOT
    / "data"
    / "processed"
    / "latest_evidence.json"
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--top-k",
        type=int,
        default=10
    )

    parser.add_argument(
        "--diversity",
        type=float,
        default=0.5
    )

    parser.add_argument(
        "--coverage-bonus",
        type=float,
        default=0.2
    )

    args = parser.parse_args()

    retriever = MultiHopRetriever()

    aggregator = EvidenceAggregator(

        diversity_penalty=args.diversity,

        coverage_bonus=args.coverage_bonus
    )

    print("\nAquaTrace Evidence Aggregation")

    while True:

        query = input("\nQuery: ").strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        investigation = retriever.search(query)

        result = aggregator.aggregate(

            investigation,

            top_k=args.top_k
        )

        print("\n" + "=" * 70)

        for evidence in result["evidence"]:

            print(
                "\nCitation:",
                evidence["citation_id"]
            )

            print(
                "Source:",
                evidence.get("source_path")
            )

            print(
                "Locator:",
                evidence.get("locator")
            )

            print(
                "Evidence score:",
                round(
                    evidence["evidence_score"],
                    4
                )
            )

            print(
                "Selection score:",
                round(
                    evidence["selection_score"],
                    4
                )
            )

            print(
                "Retrieved steps:",
                evidence["retrieved_steps"]
            )

            print(
                "Methods:",
                evidence["retrieval_methods"]
            )

            print(
                "Components:",
                evidence["score_components"]
            )

            print(
                "Text:",
                evidence["text"][:500]
            )

        print("\n" + "=" * 70)

        print("AGGREGATION SUMMARY")

        for key in [

            "candidate_count",

            "selected_count",

            "unique_source_count",

            "covered_steps",

            "missing_steps",

            "selected_step_coverage",

            "verification_status"
        ]:

            print(f"{key}: {result[key]}")

        print(
            "Structured candidates:",
            len(result["structured_evidence"])
        )

        OUTPUT.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        OUTPUT.write_text(

            json.dumps(
                result,
                indent=2,
                ensure_ascii=False
            ),

            encoding="utf-8"
        )

        print("\nSaved:", OUTPUT)


if __name__ == "__main__":

    main()
