
import pytest

from src.knowledge_graph.relationship_extractor import (
    RelationshipExtractor
)


@pytest.fixture
def extractor():

    return RelationshipExtractor(
        use_transformer=False
    )


def test_promotes(extractor):

    results = extractor.extract(
        "Phosphorus promotes harmful algal blooms."
    )

    assert len(results) == 1

    assert results[0]["subject"] == "phosphorus"

    assert results[0]["predicate"] == "PROMOTES"

    assert results[0]["object"] == "harmful_algal_bloom"


def test_monitors(extractor):

    results = extractor.extract(
        "NOAA monitors harmful algal blooms."
    )

    assert results[0]["predicate"] == "MONITORS"


def test_negation(extractor):

    results = extractor.extract(
        "Phosphorus does not promote harmful algal blooms."
    )

    assert results[0]["negated"] is True


def test_uncertainty(extractor):

    results = extractor.extract(
        "Phosphorus may promote harmful algal blooms."
    )

    assert results[0]["modality"] == "possible"


def test_no_relationship(extractor):

    results = extractor.extract(
        "Phosphorus and nitrogen."
    )

    assert results == []


def test_empty_text(extractor):

    assert extractor.extract("") == []


def test_multiple_sentences(extractor):

    results = extractor.extract(
        "Phosphorus promotes harmful algal blooms. "
        "NOAA monitors harmful algal blooms."
    )

    assert len(results) == 2


def test_no_cross_sentence_relationship(extractor):

    results = extractor.extract(
        "Phosphorus. Promotes harmful algal blooms."
    )

    assert results == []


def test_evidence(extractor):

    text = "Phosphorus promotes harmful algal blooms."

    results = extractor.extract(text)

    assert results[0]["evidence"] == text


def test_verification_status(extractor):

    results = extractor.extract(
        "Phosphorus promotes harmful algal blooms."
    )

    assert (
        results[0]["verification_status"]
        == "unverified"
    )
