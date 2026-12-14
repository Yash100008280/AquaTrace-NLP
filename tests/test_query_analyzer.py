
import pytest

from src.retrieval.query_analyzer import (
    QueryAnalyzer
)


@pytest.fixture
def analyzer():

    return QueryAnalyzer(
        use_transformer=False
    )


@pytest.mark.parametrize(
    "query, expected",
    [
        ("Microcystin", "EXACT"),

        (
            "Explain why lakes turn green",
            "SEMANTIC"
        ),

        (
            "How does phosphorus affect HABs?",
            "RELATIONSHIP"
        ),

        (
            "What happened in Lake Erie in 2023?",
            "TEMPORAL"
        ),

        (
            "What is the dissolved oxygen concentration?",
            "NUMERICAL"
        ),

        (
            "Compare phosphorus levels in 2022 and 2023",
            "COMPLEX"
        )
    ]
)
def test_primary_intent(
    analyzer,
    query,
    expected
):

    result = analyzer.analyze(query)

    assert result["primary_intent"] == expected


def test_multiple_intents(analyzer):

    result = analyzer.analyze(
        "Compare phosphorus levels in 2023"
    )

    assert "COMPLEX" in result["intents"]

    assert "TEMPORAL" in result["intents"]

    assert "NUMERICAL" in result["intents"]


def test_parameter_extraction(analyzer):

    result = analyzer.analyze(
        "Total phosphorus concentration"
    )

    assert "total_phosphorus" in result["parameters"]


def test_location_extraction(analyzer):

    result = analyzer.analyze(
        "Phosphorus in Lake Erie"
    )

    assert "lake_erie" in result["locations"]


def test_date_extraction(analyzer):

    result = analyzer.analyze(
        "Lake Erie in 2023"
    )

    assert result["dates"]

    assert result["requires_temporal_filter"]


def test_quoted_phrase(analyzer):

    result = analyzer.analyze(
        'Find "dissolved oxygen"'
    )

    assert result["quoted_phrases"] == [
        "dissolved oxygen"
    ]


def test_empty_query(analyzer):

    with pytest.raises(ValueError):

        analyzer.analyze("")


def test_invalid_query(analyzer):

    with pytest.raises(TypeError):

        analyzer.analyze(None)


def test_graph_requirement(analyzer):

    result = analyzer.analyze(
        "What does NOAA monitor?"
    )

    assert result["requires_graph"]


def test_semantic_fallback(analyzer):

    result = analyzer.analyze(
        "Environmental processes within freshwater ecosystems"
    )

    assert result["primary_intent"] == "SEMANTIC"
