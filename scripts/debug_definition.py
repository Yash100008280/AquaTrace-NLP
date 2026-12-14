from src.reasoning.claim_verifier import ClaimVerifier

verifier = ClaimVerifier()

claims = [
    "Microcystins are cyanobacterial toxins.",
    "Microcystins are the most common cyanobacterial toxins.",
    "There are more than 200 forms of microcystins.",
]

for claim in claims:
    result = verifier.verify(
        claim=claim,
        top_k=10,
        candidate_k=30,
        excluded_sources=None,
    )

    print("\n" + "=" * 70)
    print("CLAIM:", claim)
    print("VERDICT:", result["verdict"])
    print("MAX SUPPORT:", result["max_support"])
    print("MAX REFUTATION:", result["max_refutation"])

    for evidence in result["supporting_evidence"]:
        print("\nSUPPORTING SOURCE:")
        print(evidence["source_path"])

        print("NLI SCORES:")
        print(evidence["nli"]["scores"])

        print("VERIFICATION SCOPE:")
        print(evidence.get("verification_scope"))

        print("EXACT SUPPORTING EVIDENCE:")
        print(
            evidence.get(
                "verification_text",
                evidence["text"],
            )
        )

        print("CHUNK ID:")
        print(evidence["chunk_id"])