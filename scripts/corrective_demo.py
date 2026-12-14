
import argparse
import json

from pathlib import Path

from src.reasoning.claim_verifier import (
    ClaimVerifier
)

from src.reasoning.corrective_verifier import (
    CorrectiveVerifier
)


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = (
    ROOT
    / "data"
    / "processed"
    / "latest_corrective_verification.json"
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--max-attempts",
        type=int,
        default=4
    )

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
        "--candidate-k",
        type=int,
        default=30
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=2
    )

    args = parser.parse_args()

    verifier = CorrectiveVerifier(

        verifier=ClaimVerifier(
            threshold=args.threshold
        ),

        max_attempts=args.max_attempts,

        patience=args.patience
    )

    print("\nAquaTrace Corrective Verification")

    while True:

        claim = input("\nClaim: ").strip()

        if claim.lower() == "exit":

            break

        if not claim:

            continue

        result = verifier.verify(

            claim,

            top_k=args.top_k,

            candidate_k=args.candidate_k
        )

        print("\n" + "=" * 70)

        for attempt in result[
            "attempt_history"
        ]:

            print(
                "\nAttempt:",
                attempt["attempt"]
            )

            print(
                "Strategy:",
                attempt["strategy"]
            )

            print(
                "Search query:",
                attempt["query"]
            )

            print(
                "New evidence:",
                attempt["new_evidence"]
            )

            print(
                "Support:",
                attempt.get("max_support")
            )

            print(
                "Refutation:",
                attempt.get("max_refutation")
            )

            print(
                "Verdict:",
                attempt.get("verdict")
            )

        print("\n" + "=" * 70)

        print("FINAL VERIFICATION")

        for key in [

            "claim",

            "verdict",

            "abstained",

            "attempt_count",

            "unique_evidence_count",

            "stop_reason",

            "conflict_checked",

            "max_support",

            "max_refutation",

            "message",

            "latency_ms",

            "errors"
        ]:

            print(f"{key}: {result[key]}")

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
