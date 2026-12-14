
import pytest

from src.retrieval.rank_fusion import (
    reciprocal_rank_fusion
)


def make_result(chunk_id, score=1.0):

    return {
        "chunk_id": chunk_id,
        "score": score,
        "text": "Synthetic evidence"
    }


# Test 1: Single retrieval engine
def test_single_engine():

    results = reciprocal_rank_fusion({
        "bm25": [
            make_result("A"),
            make_result("B")
        ]
    })

    assert results[0]["chunk_id"] == "A"


# Test 2: Mathematical correctness
def test_rrf_formula():

    results = reciprocal_rank_fusion({
        "bm25": [make_result("A")],
        "semantic": [make_result("A")]
    })

    assert results[0]["rrf_score"] == pytest.approx(
        2 / 61
    )


# Test 3: Multiple retrieval engines
def test_multiple_engines():

    results = reciprocal_rank_fusion({
        "bm25": [
            make_result("A"),
            make_result("B")
        ],
        "semantic": [
            make_result("B")
        ]
    })

    assert results[0]["chunk_id"] == "B"


# Test 4: Duplicate parent chunks
def test_duplicate_chunks():

    results = reciprocal_rank_fusion({
        "semantic": [
            make_result("A"),
            make_result("A"),
            make_result("B")
        ]
    })

    assert len(results) == 2

    assert results[0]["rrf_score"] == pytest.approx(
        1 / 61
    )

    assert results[1]["engine_ranks"] == {
        "semantic": 2
    }


# Test 5: Weighted rank fusion
def test_weighted_rrf():

    results = reciprocal_rank_fusion(
        {
            "bm25": [make_result("A")],
            "semantic": [make_result("B")]
        },
        weights={
            "bm25": 1.0,
            "semantic": 2.0
        }
    )

    assert results[0]["chunk_id"] == "B"

    assert results[0]["rrf_score"] == pytest.approx(
        2 / 61
    )


# Test 6: Disable an engine using zero weight
def test_zero_weight():

    results = reciprocal_rank_fusion(
        {
            "bm25": [make_result("A")],
            "semantic": [make_result("B")]
        },
        weights={
            "semantic": 0
        }
    )

    assert len(results) == 1

    assert results[0]["chunk_id"] == "A"


# Test 7: Empty retrieval results
def test_empty_results():

    assert reciprocal_rank_fusion({}) == []


# Test 8: Limit final result count
def test_top_k():

    results = reciprocal_rank_fusion(
        {
            "bm25": [
                make_result("A"),
                make_result("B"),
                make_result("C")
            ]
        },
        top_k=2
    )

    assert len(results) == 2


# Test 9: Invalid smoothing constant
def test_invalid_k():

    with pytest.raises(ValueError):

        reciprocal_rank_fusion(
            {},
            k=-1
        )


# Test 10: Invalid engine weight
def test_invalid_weight():

    with pytest.raises(ValueError):

        reciprocal_rank_fusion(
            {
                "bm25": [make_result("A")]
            },
            weights={
                "bm25": -1
            }
        )


# Test 11: Invalid result count
def test_invalid_top_k():

    with pytest.raises(ValueError):

        reciprocal_rank_fusion(
            {},
            top_k=0
        )


# Test 12: Preserve original evidence
def test_preserve_evidence():

    results = reciprocal_rank_fusion({
        "bm25": [
            make_result("A", 10.0)
        ],
        "semantic": [
            make_result("A", 0.9)
        ]
    })

    result = results[0]

    assert result["engine_scores"] == {
        "bm25": 10.0,
        "semantic": 0.9
    }

    assert len(
        result["evidence_by_engine"]
    ) == 2


# Test 13: Deterministic tie-breaking
def test_deterministic_tie():

    results = reciprocal_rank_fusion({
        "bm25": [make_result("B")],
        "semantic": [make_result("A")]
    })

    assert results[0]["chunk_id"] == "A"


# Test 14: Raw scores must not affect RRF
def test_raw_scores_do_not_affect_rrf():

    results = reciprocal_rank_fusion({
        "bm25": [
            make_result("A", 1000),
            make_result("B", 500)
        ],
        "semantic": [
            make_result("B", 0.9)
        ]
    })

    assert results[0]["chunk_id"] == "B"
