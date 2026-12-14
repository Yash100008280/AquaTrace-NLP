
import pytest

from evaluation.retrieval.metrics import (

    precision_at_k,

    recall_at_k,

    f1_score,

    reciprocal_rank,

    average_precision_at_k,

    discounted_cumulative_gain,

    ndcg_at_k,

    evaluate_query
)


def test_precision():

    assert precision_at_k(

        ["A", "B", "C", "D", "E"],

        {"A", "C", "F", "H"},

        5

    ) == pytest.approx(0.4)


def test_recall():

    assert recall_at_k(

        ["A", "B", "C", "D", "E"],

        {"A", "C", "F", "H"},

        5

    ) == pytest.approx(0.5)


def test_f1():

    assert f1_score(

        0.4, 0.5

    ) == pytest.approx(0.44444444)


def test_reciprocal_rank():

    assert reciprocal_rank(

        ["A", "B", "C"],

        {"C"},

        3

    ) == pytest.approx(1 / 3)


def test_no_relevant_result():

    assert reciprocal_rank(

        ["A", "B"],

        {"C"},

        2

    ) == 0.0


def test_average_precision():

    assert average_precision_at_k(

        ["A", "B", "C", "D", "E"],

        {"A", "C", "E", "F"},

        5

    ) == pytest.approx(

        (1 + 2 / 3 + 3 / 5) / 4
    )


def test_dcg():

    assert discounted_cumulative_gain(

        [3]

    ) == pytest.approx(7.0)


def test_perfect_ndcg():

    assert ndcg_at_k(

        ["A", "B", "C"],

        {"A": 3, "B": 2, "C": 1},

        3

    ) == pytest.approx(1.0)


def test_imperfect_ndcg():

    score = ndcg_at_k(

        ["C", "B", "A"],

        {"A": 3, "B": 2, "C": 1},

        3
    )

    assert 0 < score < 1


def test_duplicate_results():

    assert recall_at_k(

        ["A", "A", "A"],

        {"A", "B"},

        3

    ) == pytest.approx(0.5)


def test_empty_results():

    assert precision_at_k(

        [], {"A"}, 5

    ) == 0.0


def test_empty_ground_truth():

    assert recall_at_k(

        ["A"], set(), 5

    ) == 0.0


def test_invalid_k():

    with pytest.raises(ValueError):

        precision_at_k(

            ["A"], {"A"}, 0
        )


def test_complete_evaluation():

    result = evaluate_query(

        ["A", "B"],

        {"A": 3, "B": 0},

        k=2
    )

    assert result["precision"] == 0.5

    assert result["recall"] == 1.0

    assert result["reciprocal_rank"] == 1.0

    assert result["hit_rate"] == 1.0
