
import argparse
import json

from pathlib import Path

from src.reasoning.claim_verifier import (
    ClaimVerifier
)


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = (
    ROOT
    / "data"
    / "processed"
    / "latest_verification.json"
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.9
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=10
    )

    parser.add_argument(
        "--exclude-source",
        action="append",
        default=[]
    )

    args = parser.parse_args()

    verifier = ClaimVerifier(

        threshold=args.threshold
    )

    print("\nAquaTrace Claim Verification")

    print("Enter a scientific statement.")

    print("Type 'exit' to stop.")

    while True:

        claim = input("\nClaim: ").strip()

        if claim.lower() == "exit":

            break

        if not claim:

            continue

        result = verifier.verify(

            claim,

            top_k=args.top_k,

            candidate_k=max(30, args.top_k),

            excluded_sources=args.exclude_source
        )

        print("\n" + "=" * 70)

        print("Claim:", result["claim"])

        print("Verdict:", result["verdict"])

        print(
            "Maximum support:",
            round(result["max_support"], 4)
        )

        print(
            "Maximum refutation:",
            round(result["max_refutation"], 4)
        )

        print(
            "Candidates:",
            result["candidate_count"]
        )

        print(
            "Assessed:",
            result["assessed_count"]
        )

        for item in result["assessments"]:

            print("\n" + "-" * 60)

            print("Source:", item["source_path"])

            print("Locator:", item["locator"])

            print("Assessment:", item["assessment"])

            print(
                "Context:",
                item["context"]["reason"]
            )

            if item["nli"]:

                print(
                    "NLI:",
                    item["nli"]["scores"]
                )

            print("Text:", item["text"][:350])

        print(
            "\nSupporting sources:",
            result["supporting_sources"]
        )

        print(
            "Contradicting sources:",
            result["contradicting_sources"]
        )

        print(
            "Retrieval errors:",
            result["retrieval_errors"]
        )

        print(
            "Latency:",
            round(result["latency_ms"], 2),
            "ms"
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

        print("Saved:", OUTPUT)


if __name__ == "__main__":

    main()
