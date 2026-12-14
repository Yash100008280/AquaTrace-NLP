
import pytest
import numpy as np

from src.retrieval.reranker import (
    CrossEncoderReranker
)


class FakeCrossEncoder:

    def predict(self, pairs, **kwargs):

        return np.array([

            9.0 if "relevant" in text
            else -2.0

            for query, text in pairs
        ])


def make_candidate(
    chunk_id,
    text,
    rank=1
):

    return {

        "chunk_id": chunk_id,

        "text": text,

        "fusion_rank": rank,

        "score": 0.05,

        "source_path": "test.pdf"
    }


@pytest.fixture
def reranker():

    return CrossEncoderReranker(

        model=FakeCrossEncoder(),

        device="cpu"
    )


def test_reranking(reranker):

    candidates = [

        make_candidate(
            "A", "Unrelated document", 1
        ),

        make_candidate(
            "B", "relevant evidence", 2
        )
    ]

    results = reranker.rerank(
        "Test question",
        candidates
    )

    assert results[0]["chunk_id"] == "B"


def test_top_k(reranker):

    candidates = [

        make_candidate("A", "relevant"),

        make_candidate("B", "other")
    ]

    results = reranker.rerank(
        "Test question",
        candidates,
        top_k=1
    )

    assert len(results) == 1


def test_empty_candidates(reranker):

    assert reranker.rerank(
        "Test question",
        []
    ) == []


def test_invalid_query(reranker):

    with pytest.raises(ValueError):

        reranker.rerank("", [])


def test_invalid_top_k(reranker):

    with pytest.raises(ValueError):

        reranker.rerank(
            "Test question",
            [],
            top_k=0
        )


def test_preserve_original_rank(reranker):

    results = reranker.rerank(

        "Test question",

        [
            make_candidate(
                "A",
                "relevant",
                rank=3
            )
        ]
    )

    assert results[0]["previous_rank"] == 3


def test_preserve_source(reranker):

    results = reranker.rerank(

        "Test question",

        [
            make_candidate(
                "A",
                "relevant"
            )
        ]
    )

    assert results[0]["source_path"] == (
        "test.pdf"
    )


def test_negative_scores(reranker):

    results = reranker.rerank(

        "Test question",

        [
            make_candidate(
                "A",
                "other document"
            )
        ]
    )

    assert results[0]["reranker_score"] == -2.0


def test_deterministic_tie(reranker):

    results = reranker.rerank(

        "Test question",

        [
            make_candidate("B", "relevant"),

            make_candidate("A", "relevant")
        ]
    )

    assert results[0]["chunk_id"] == "A"


def test_rank_assignment(reranker):

    results = reranker.rerank(

        "Test question",

        [
            make_candidate("A", "other"),

            make_candidate("B", "relevant")
        ]
    )

    assert results[0]["reranker_rank"] == 1

    assert results[1]["reranker_rank"] == 2


def test_original_score_preserved(reranker):

    results = reranker.rerank(

        "Test question",

        [
            make_candidate("A", "relevant")
        ]
    )

    assert results[0]["previous_score"] == 0.05


def test_invalid_batch_size():

    with pytest.raises(ValueError):

        CrossEncoderReranker(

            model=FakeCrossEncoder(),

            batch_size=0
        )
