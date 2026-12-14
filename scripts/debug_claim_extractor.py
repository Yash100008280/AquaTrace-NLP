from src.reasoning.claim_extractor import ClaimExtractor

extractor = ClaimExtractor()

query = "What is microcystin?"

evidence = [
    {
        "chunk_id": "test_1",
        "source_path": "test_document",
        "evidence_score": 0.8,
        "text": (
            "Microcystins are the most common "
            "cyanobacterial toxins. "
            "Scums that dry on the shores of lakes "
            "may contain high concentrations of "
            "microcystin for several months."
        )
    }
]

print("QUERY KEYWORDS:")
print(extractor.keywords(query))

print("\nEXTRACTED CLAIMS:")

claims = extractor.extract(
    query,
    evidence,
    max_claims=5
)

for claim in claims:

    print("\nClaim:", claim["claim"])
    print("Score:", claim["claim_score"])
    print("Similarity:", claim["query_similarity"])

assert claims, "No claims extracted."

assert claims[0]["claim"].startswith(
    "Microcystins are"
), "Definition was not ranked first."

print("\nTEST PASSED")