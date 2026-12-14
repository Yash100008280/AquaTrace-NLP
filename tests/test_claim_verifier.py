
import pytest

from src.reasoning.claim_verifier import (
    ClaimVerifier
)

from src.reasoning.verification_context import (
    VerificationContext
)


class FakeRetriever:

    def __init__(self, documents):

        self.documents = documents

        self.calls = []

    def search(self, query, **kwargs):

        self.calls.append({

            "query": query,

            **kwargs
        })

        return {

            "textual_results": self.documents,

            "errors": []
        }


class FakeNLI:

    def compare(self, premise, hypothesis):

        if premise in ("support", "Microcystins are hepatotoxins."):

            scores = {

                "entailment": 0.98,

                "contradiction": 0.01,

                "neutral": 0.01
            }

        elif premise in ("refute", "Microcystins are not hepatotoxins."):

            scores = {

                "entailment": 0.01,

                "contradiction": 0.98,

                "neutral": 0.01
            }

        else:

            scores = {

                "entailment": 0.1,

                "contradiction": 0.1,

                "neutral": 0.8
            }

        return {

            "scores": scores,

            "truncated": premise == "truncated"
        }


class FakeContext:

    def check(self, claim, evidence):

        return {

            "eligible": evidence != "ineligible",

            "reason": "Synthetic context check",

            "missing_context": {}
        }


def document(
    text,
    chunk_id="D1",
    source="source.pdf"
):

    return {

        "chunk_id": chunk_id,

        "source_path": source,

        "locator": {"page": 1},

        "text": text
    }


def verifier(documents):

    return ClaimVerifier(

        retriever=FakeRetriever(documents),

        nli_model=FakeNLI(),

        context_checker=FakeContext()
    )


def test_supported():

    result = verifier([

        document("support")

    ]).verify("Example claim")

    assert result["verdict"] == "SUPPORTED"


def test_refuted():

    result = verifier([
        document("Microcystins are not hepatotoxins.")
    ]).verify("Microcystins are hepatotoxins.")

    assert result["verdict"] == "REFUTED"


def test_conflicting():

    result = verifier([
        document("Microcystins are hepatotoxins.", "D1", "a.pdf"),
        document("Microcystins are not hepatotoxins.", "D2", "b.pdf")
    ]).verify("Microcystins are hepatotoxins.")

    assert result["verdict"] == "CONFLICTING"


def test_nli_contradiction_without_explicit_negation():

    result = verifier([
        document("refute")
    ]).verify("Example claim")

    assert result["verdict"] == "INSUFFICIENT_EVIDENCE"
    assert result["max_refutation"] == 0.0
    assert result["assessments"][0]["assessment"] == "INCONCLUSIVE"


def test_negation_with_different_proposition():

    assert not ClaimVerifier.explicit_negation_conflict(
        "Microcystins are hepatotoxins.",
        "Cyanobacteria are not hepatotoxins."
    )


def test_matching_explicit_negation():

    assert ClaimVerifier.explicit_negation_conflict(
        "Microcystins are hepatotoxins.",
        "Microcystins are not hepatotoxins."
    )


def test_neutral():

    result = verifier([

        document("neutral")

    ]).verify("Example claim")

    assert result["verdict"] == (
        "INSUFFICIENT_EVIDENCE"
    )


def test_no_evidence():

    result = verifier([]).verify(
        "Example claim"
    )

    assert result["candidate_count"] == 0

    assert result["verdict"] == (
        "INSUFFICIENT_EVIDENCE"
    )


def test_source_exclusion():

    result = verifier([

        document("support", "D1", "a.pdf"),

        document("neutral", "D2", "b.pdf")

    ]).verify(

        "Example claim",

        excluded_sources=["a.pdf"]
    )

    assert result["candidate_count"] == 1

    assert result["verdict"] == (
        "INSUFFICIENT_EVIDENCE"
    )


def test_duplicate_chunks():

    result = verifier([

        document("support"),

        document("support")

    ]).verify("Example claim")

    assert result["candidate_count"] == 1


def test_ineligible_context():

    result = verifier([

        document("ineligible")

    ]).verify("Example claim")

    assert result["assessed_count"] == 0


def test_truncated_evidence():

    result = verifier([

        document("truncated")

    ]).verify("Example claim")

    assert result["assessed_count"] == 0

    assert result["verdict"] == (
        "INSUFFICIENT_EVIDENCE"
    )


def test_separate_retrieval():

    engine = verifier([])

    engine.verify("Example claim")

    call = engine.retriever.calls[0]

    assert call["query"] == "Example claim"

    assert call["mode"] == "all"


def test_empty_claim():

    with pytest.raises(ValueError):

        verifier([]).verify("")


def test_invalid_threshold():

    with pytest.raises(ValueError):

        ClaimVerifier(threshold=1.5)


def test_invalid_budget():

    with pytest.raises(ValueError):

        verifier([]).verify(

            "Example claim",

            top_k=0
        )


def test_supporting_source():

    result = verifier([

        document("support", source="epa.pdf")

    ]).verify("Example claim")

    assert result["supporting_sources"] == [
        "epa.pdf"
    ]


def test_human_review_required():

    result = verifier([

        document("support")

    ]).verify("Example claim")

    assert result["requires_human_review"]


def test_numerical_context():

    checker = VerificationContext()

    result = checker.check(

        "Phosphorus was 0.5 mg/L.",

        "Phosphorus was 0.5 mg/L."
    )

    assert not result["eligible"]


def test_location_mismatch():

    checker = VerificationContext()

    result = checker.check(

        "Phosphorus increases in Lake Erie.",

        "Phosphorus increases in the Maumee River."
    )

    assert not result["eligible"]


def test_date_mismatch():

    checker = VerificationContext()

    result = checker.check(

        "Phosphorus increased in 2023.",

        "Phosphorus increased in 2022."
    )

    assert not result["eligible"]
