
import pytest

from src.reasoning.query_decomposer import (
    QueryDecomposer
)


@pytest.fixture
def decomposer():

    return QueryDecomposer()


def test_direct_query(decomposer):

    result = decomposer.decompose(
        "What is microcystin?"
    )

    assert result["strategy"] == "DIRECT"

    assert result["subquery_count"] == 1


def test_temporal_comparison(decomposer):

    result = decomposer.decompose(
        "Compare phosphorus measurements "
        "in 2022 and 2023."
    )

    assert result["strategy"] == (
        "TEMPORAL_COMPARISON"
    )

    assert result["subquery_count"] == 2


def test_temporal_years(decomposer):

    result = decomposer.decompose(
        "Compare phosphorus measurements "
        "in 2022 and 2023."
    )

    assert "2022" in result["steps"][0]["query"]

    assert "2023" in result["steps"][1]["query"]


def test_parameter_comparison(decomposer):

    result = decomposer.decompose(
        "Compare the roles of nitrogen "
        "and phosphorus in bloom formation."
    )

    assert result["strategy"] == (
        "PARAMETER_COMPARISON"
    )

    assert result["subquery_count"] == 2


def test_causal_chain(decomposer):

    result = decomposer.decompose(
        "How does agricultural runoff "
        "lead to oxygen depletion?"
    )

    assert result["strategy"] == "CAUSAL_CHAIN"

    assert result["subquery_count"] == 3


def test_multi_hop_required(decomposer):

    result = decomposer.decompose(
        "How does agricultural runoff "
        "lead to oxygen depletion?"
    )

    assert result["requires_multi_hop"]


def test_causal_dependencies(decomposer):

    result = decomposer.decompose(
        "How does agricultural runoff "
        "lead to oxygen depletion?"
    )

    steps = result["steps"]

    assert steps[0]["depends_on"] == []

    assert steps[1]["depends_on"] == ["S1"]

    assert steps[2]["depends_on"] == ["S2"]


def test_independent_comparison(decomposer):

    result = decomposer.decompose(
        "Compare phosphorus measurements "
        "in 2022 and 2023."
    )

    assert all(

        not step["depends_on"]

        for step in result["steps"]
    )


def test_multi_aspect(decomposer):

    result = decomposer.decompose(
        "What are the environmental and "
        "human health impacts of algal blooms?"
    )

    assert result["strategy"] == "MULTI_ASPECT"

    assert result["subquery_count"] == 2


def test_empty_query(decomposer):

    with pytest.raises(ValueError):

        decomposer.decompose("")


def test_invalid_type(decomposer):

    with pytest.raises(TypeError):

        decomposer.decompose(None)


def test_invalid_max_subqueries():

    with pytest.raises(ValueError):

        QueryDecomposer(
            max_subqueries=0
        )


def test_max_subqueries():

    decomposer = QueryDecomposer(
        max_subqueries=2
    )

    result = decomposer.decompose(
        "How does agricultural runoff "
        "lead to oxygen depletion?"
    )

    assert result["subquery_count"] == 2

    assert result["truncated"]


def test_original_query_preserved(decomposer):

    query = "What is phosphorus?"

    result = decomposer.decompose(query)

    assert result["original_query"] == query


def test_original_location_preserved(decomposer):

    result = decomposer.decompose(
        "How does agricultural runoff lead "
        "to oxygen depletion in Lake Erie?"
    )

    assert "lake_erie" in (
        result["original_constraints"]["locations"]
    )


def test_initial_step_status(decomposer):

    result = decomposer.decompose(
        "What is microcystin?"
    )

    assert result["steps"][0]["status"] == (
        "pending"
    )
