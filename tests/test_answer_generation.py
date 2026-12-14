
import pytest

from src.reasoning.claim_extractor import (
    ClaimExtractor
)

from src.reasoning.answer_generator import (
    AnswerGenerator
)


def evidence():

    return {
        "chunk_id": "D1",
        "source_path": "example.pdf",
        "locator": {"page": 1},
        "text": (
            "Excess phosphorus contributes "
            "to harmful algal blooms."
        ),
        "evidence_score": 0.9
    }


def verification(
    verdict="SUPPORTED",
    supporting=None,
    contradicting=None
):

    return {
        "claim": (
            "Excess phosphorus contributes "
            "to harmful algal blooms."
        ),
        "verdict": verdict,
        "supporting_evidence": (
            supporting or []
        ),
        "contradicting_evidence": (
            contradicting or []
        ),
        "max_support": 0.95,
        "max_refutation": 0.01
    }


def test_identical_similarity():

    extractor = ClaimExtractor()

    assert extractor.similarity(
        "phosphorus blooms",
        "phosphorus blooms"
    ) == 1.0


def test_unrelated_similarity():

    extractor = ClaimExtractor()

    assert extractor.similarity(
        "phosphorus",
        "computer"
    ) == 0.0


def test_empty_similarity():

    assert ClaimExtractor().similarity(
        "", ""
    ) == 0.0


def test_sentence_splitting():

    sentences = ClaimExtractor.split_sentences(
        "First sentence. Second sentence."
    )

    assert len(sentences) == 2


def test_claim_extraction():

    claims = ClaimExtractor().extract(
        "phosphorus blooms",
        [evidence()]
    )

    assert len(claims) == 1

    assert claims[0]["claim_id"] == "C1"


def test_duplicate_claims():

    claims = ClaimExtractor().extract(
        "phosphorus blooms",
        [evidence(), evidence()]
    )

    assert len(claims) == 1


def test_empty_evidence():

    claims = ClaimExtractor().extract(
        "phosphorus",
        []
    )

    assert claims == []


def test_invalid_claim_budget():

    with pytest.raises(ValueError):

        ClaimExtractor().extract(
            "phosphorus",
            [],
            max_claims=0
        )


def test_supported_answer():

    result = AnswerGenerator().generate(
        "What causes blooms?",
        [
            verification(
                supporting=[evidence()]
            )
        ]
    )

    assert result["supported_count"] == 1

    assert not result["abstained"]

    assert "[E1]" in result["answer"]


def test_missing_citation():

    result = AnswerGenerator().generate(
        "What causes blooms?",
        [verification()]
    )

    assert result["supported_count"] == 0

    assert result["abstained"]


def test_citation_deduplication():

    item = verification(
        supporting=[evidence()]
    )

    result = AnswerGenerator().generate(
        "What causes blooms?",
        [item, item]
    )

    assert result["citation_count"] == 1


def test_refuted_claim():

    result = AnswerGenerator().generate(
        "Example question",
        [
            verification(
                verdict="REFUTED",
                contradicting=[evidence()]
            )
        ]
    )

    assert len(
        result["findings"]["REFUTED"]
    ) == 1

    assert result["supported_count"] == 0


def test_conflicting_claim():

    second = {
        **evidence(),
        "chunk_id": "D2",
        "source_path": "second.pdf"
    }

    result = AnswerGenerator().generate(
        "Example question",
        [
            verification(
                verdict="CONFLICTING",
                supporting=[evidence()],
                contradicting=[second]
            )
        ]
    )

    assert len(
        result["findings"]["CONFLICTING"]
    ) == 1

    assert result["citation_count"] == 2


def test_abstention():

    result = AnswerGenerator().generate(
        "Unknown question",
        []
    )

    assert result["abstained"]

    assert result["citation_count"] == 0


def test_human_review():

    result = AnswerGenerator().generate(
        "Example question",
        []
    )

    assert result["requires_human_review"]
