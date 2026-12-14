from src.reasoning.claim_extractor import ClaimExtractor
from src.reasoning.verification_context import VerificationContext

extractor = ClaimExtractor()
checker = VerificationContext()

sentence = (
    "Microcystins are the most common "
    "cyanobacterial toxins and there are "
    "more than 200 forms or congeners with "
    "microcystin-LR being the most studied."
)

claims = extractor.decompose_claim(sentence)

for index, claim in enumerate(claims, start=1):

    context = checker.check(
        claim,
        sentence
    )

    print("\n" + "=" * 60)
    print("CLAIM:", index)
    print("TEXT:", claim)
    print("ELIGIBLE:", context["eligible"])
    print("REASON:", context["reason"])

assert len(claims) == 2

assert checker.check(
    claims[0], sentence
)["eligible"]

assert not checker.check(
    claims[1], sentence
)["eligible"]

print("\nALL TESTS PASSED")