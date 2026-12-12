
import math

import pytest

from src.retrieval.tfidf import (
    TFIDF,
    cosine_similarity
)

from src.retrieval.bm25 import BM25


def test_tfidf_idf():

    model = TFIDF()

    model.fit([
        "water phosphorus",
        "water nitrogen"
    ])

    assert model.idf["water"] == pytest.approx(1.0)

    assert model.idf["phosphorus"] == pytest.approx(
        math.log(3 / 2) + 1
    )


def test_identical_vectors():

    vector = {"water": 1.0, "lake": 2.0}

    assert cosine_similarity(
        vector, vector
    ) == pytest.approx(1.0)


def test_orthogonal_vectors():

    assert cosine_similarity(
        {"water": 1.0},
        {"nitrogen": 1.0}
    ) == 0.0


def test_empty_vector():

    assert cosine_similarity({}, {}) == 0.0


def test_bm25_ranking():

    documents = [
        {
            "document_id": "D1",
            "text": "Phosphorus causes algal blooms"
        },
        {
            "document_id": "D2",
            "text": "Temperature affects water quality"
        }
    ]

    engine = BM25().fit(documents)

    results = engine.search("phosphorus")

    assert results[0]["document_id"] == "D1"


def test_bm25_exact_score():

    documents = [
        {
            "document_id": "D1",
            "text": "phosphorus water"
        },
        {
            "document_id": "D2",
            "text": "nitrogen water"
        }
    ]

    engine = BM25().fit(documents)

    results = engine.search("phosphorus")

    assert results[0]["score"] == pytest.approx(
        math.log(2)
    )


def test_bm25_unknown_query():

    engine = BM25().fit([
        {"text": "Lake Erie water quality"}
    ])

    assert engine.search("unrelated") == []


def test_bm25_empty_corpus():

    engine = BM25().fit([])

    assert engine.search("phosphorus") == []
