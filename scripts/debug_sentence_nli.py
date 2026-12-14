from src.reasoning.claim_verifier import ClaimVerifier

verifier = ClaimVerifier()

claim = "Microcystins are cyanobacterial toxins."

result = verifier.verify(
    claim=claim,
    top_k=10,
    candidate_k=30
)

model = verifier.get_nli_model()

import re

for evidence in result["assessments"]:

    text = evidence["text"]

    if "microcystin" not in text.lower():
        continue

    print("\n" + "=" * 70)
    print("SOURCE:", evidence["source_path"])
    print("CONTEXT:", evidence["context"])
    print("ORIGINAL NLI:", evidence["nli"])

    sentences = re.split(
        r"(?<=[.!?])\s+",
        text
    )

    for sentence in sentences:

        if "microcystin" not in sentence.lower():
            continue

        prediction = model.compare(
            sentence,
            claim
        )

        print("\nSENTENCE:", sentence)
        print("LABEL:", prediction["label"])
        print("SCORES:", prediction["scores"])
        print("TRUNCATED:", prediction["truncated"])