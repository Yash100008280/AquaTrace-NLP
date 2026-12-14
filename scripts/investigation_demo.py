
import argparse
import json

from pathlib import Path

from src.reasoning.investigation_engine import (
    InvestigationEngine
)


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "data" / "processed"


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--max-claims",
        type=int,
        default=3
    )

    parser.add_argument(
        "--evidence-budget",
        type=int,
        default=10
    )

    parser.add_argument(
        "--verification-top-k",
        type=int,
        default=5
    )

    parser.add_argument(
        "--allow-original-sources",
        action="store_true"
    )

    args = parser.parse_args()

    engine = InvestigationEngine()

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nAquaTrace NLP Investigation Engine")

    print("Type 'exit' to stop.")

    while True:

        query = input("\nQuestion: ").strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        print("\nInvestigating...\n")

        result = engine.investigate(
            query,
            evidence_budget=args.evidence_budget,
            max_claims=args.max_claims,
            verification_top_k=args.verification_top_k,
            exclude_original_sources=(
                not args.allow_original_sources
            )
        )

        print(result["answer"])

        print("\nPERFORMANCE")

        for stage, duration in result[
            "timings"
        ].items():

            print(
                f"{stage}: {duration:.2f} ms"
            )

        print(
            "Total latency:",
            round(result["total_latency_ms"], 2),
            "ms"
        )

        print(
            "Supported claims:",
            result["supported_count"]
        )

        print(
            "Citations:",
            result["citation_count"]
        )

        print(
            "Abstained:",
            result["abstained"]
        )

        report_path = (
            OUTPUT / "latest_answer.md"
        )

        report_path.write_text(
            result["answer"],
            encoding="utf-8"
        )

        json_path = (
            OUTPUT / "latest_investigation.json"
        )

        json_path.write_text(
            json.dumps(
                result,
                indent=2,
                ensure_ascii=False
            ),
            encoding="utf-8"
        )

        print("\nReport:", report_path)

        print("Investigation:", json_path)


if __name__ == "__main__":

    main()
