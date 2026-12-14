from collections import Counter

from src.reasoning.investigation_engine import InvestigationEngine


engine = InvestigationEngine()

result = engine.investigate(
    "What is microcystin?",
    exclude_original_sources=False
)

for claim in result["verified_claims"]:

    print("\n" + "=" * 70)
    print("CLAIM:", claim["claim"])
    print("VERDICT:", claim["verdict"])
    print("MAX SUPPORT:", claim.get("max_support"))
    print("MAX REFUTATION:", claim.get("max_refutation"))
    print("STOP REASON:", claim.get("stop_reason"))
    print("ERRORS:", claim.get("errors"))

    evidence = claim.get("evidence", [])

    print("EVIDENCE COUNT:", len(evidence))

    print(
        "ASSESSMENT COUNTS:",
        Counter(
            item["assessment"]
            for item in evidence
        )
    )

    for item in evidence[:5]:

        print("\nSOURCE:", item["source_path"])
        print("ASSESSMENT:", item["assessment"])
        print("CONTEXT:", item.get("context"))

        prediction = item.get("nli")

        if prediction:
            print("NLI SCORES:", prediction.get("scores"))
            print("TRUNCATED:", prediction.get("truncated"))

        print("TEXT:", item["text"][:300])