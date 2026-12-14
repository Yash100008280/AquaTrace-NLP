
import pytest

from src.reasoning.query_reformulator import (
    QueryReformulator
)

from src.reasoning.corrective_verifier import (
    CorrectiveVerifier
)


class FakeVerifier:

    def __init__(self, results):

        self.results = list(results)

        self.calls = []

        self.threshold = 0.9

    def decide(self, support, refutation):

        if support >= 0.9 and refutation >= 0.9:
            return "CONFLICTING"

        if support >= 0.9:
            return "SUPPORTED"

        if refutation >= 0.9:
            return "REFUTED"

        return "INSUFFICIENT_EVIDENCE"

    def verify(self, claim, **kwargs):

        self.calls.append({

            "claim": claim,

            **kwargs
        })

        if not self.results:

            return make_result()

        return self.results.pop(0)


def make_result(
    support=0.0,
    refutation=0.0,
    chunk_id=None
):

    assessments = []

    if chunk_id:

        if support >= 0.9:

            label = "SUPPORTING"

        elif refutation >= 0.9:

            label = "CONTRADICTING"

        else:

            label = "INCONCLUSIVE"

        assessments.append({

            "chunk_id": chunk_id,

            "source_path": "test.pdf",

            "text": "Synthetic evidence",

            "assessment": label
        })

    return {

        "max_support": support,

        "max_refutation": refutation,

        "assessments": assessments,

        "retrieval_errors": []
    }


CLAIM = (
    "Phosphorus contributes to "
    "harmful algal blooms."
)


def test_keyword_query():

    reformulator = QueryReformulator()

    result = reformulator.keyword_query(
        "The phosphorus is in the lake"
    )

    assert result == "phosphorus lake"


def test_negation_preserved():

    result = QueryReformulator().keyword_query(

        "Phosphorus does not cause blooms"
    )

    assert "not" in result.split()


def test_domain_expansion():

    result = QueryReformulator().expanded_query(
        CLAIM
    )

    assert "phosphate" in result

    assert "cyanobacteria" in result


def test_conflict_query():

    result = QueryReformulator().conflict_query(
        CLAIM
    )

    assert "conflicting evidence" in result


def test_original_preserved():

    variants = QueryReformulator().generate(
        CLAIM
    )

    assert variants[0]["query"] == CLAIM


def test_empty_claim():

    with pytest.raises(ValueError):

        QueryReformulator().generate("")


def test_support_after_retry():

    fake = FakeVerifier([

        make_result(0.5, 0.1, "D1"),

        make_result(0.95, 0.1, "D2"),

        make_result(0.2, 0.1, "D3")
    ])

    engine = CorrectiveVerifier(
        verifier=fake
    )

    result = engine.verify(CLAIM)

    assert result["verdict"] == "SUPPORTED"

    assert result["attempt_count"] == 3


def test_original_claim_unchanged():

    fake = FakeVerifier([

        make_result(0.5, 0.1, "D1"),

        make_result(0.95, 0.1, "D2")
    ])

    engine = CorrectiveVerifier(
        verifier=fake
    )

    engine.verify(CLAIM)

    assert all(

        call["claim"] == CLAIM

        for call in fake.calls
    )


def test_previous_chunks_excluded():

    fake = FakeVerifier([

        make_result(0.5, 0.1, "D1"),

        make_result(0.95, 0.1, "D2")
    ])

    CorrectiveVerifier(
        verifier=fake
    ).verify(CLAIM)

    assert "D1" in fake.calls[1][
        "excluded_chunks"
    ]


def test_conflict_preserved():

    fake = FakeVerifier([

        make_result(0.96, 0.01, "D1"),

        make_result(0.01, 0.97, "D2")
    ])

    result = CorrectiveVerifier(
        verifier=fake
    ).verify(CLAIM)

    assert result["verdict"] == "CONFLICTING"

    assert result["abstained"]

    assert result["conflict_checked"]


def test_abstention():

    result = CorrectiveVerifier(

        verifier=FakeVerifier([])

    ).verify(CLAIM)

    assert result["abstained"]

    assert result["verdict"] == (
        "INSUFFICIENT_EVIDENCE"
    )


def test_attempt_limit():

    result = CorrectiveVerifier(

        verifier=FakeVerifier([]),

        max_attempts=1

    ).verify(CLAIM)

    assert result["attempt_count"] == 1

    assert result["stop_reason"] == (
        "maximum_attempts_reached"
    )


def test_no_new_evidence():

    result = CorrectiveVerifier(

        verifier=FakeVerifier([]),

        patience=2

    ).verify(CLAIM)

    assert result["attempt_count"] == 2

    assert result["stop_reason"] == (
        "no_new_evidence"
    )


def test_invalid_attempts():

    with pytest.raises(ValueError):

        CorrectiveVerifier(
            max_attempts=0
        )


def test_invalid_patience():

    with pytest.raises(ValueError):

        CorrectiveVerifier(
            patience=0
        )


def test_refutation():

    fake = FakeVerifier([

        make_result(0.01, 0.98, "D1")
    ])

    result = CorrectiveVerifier(
        verifier=fake
    ).verify(CLAIM)

    assert result["verdict"] == "REFUTED"

    assert not result["abstained"]


def test_evidence_deduplication():

    fake = FakeVerifier([

        make_result(0.4, 0.1, "D1"),

        make_result(0.4, 0.1, "D1")
    ])

    result = CorrectiveVerifier(
        verifier=fake
    ).verify(CLAIM)

    assert result["unique_evidence_count"] == 1
