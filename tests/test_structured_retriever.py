
import pytest

from src.retrieval.structured_retriever import (
    StructuredRetriever,
    compare_values,
    combine_statuses
)

from src.retrieval.query_constraints import (
    QueryConstraintExtractor
)


def make_fact(**updates):

    fact = {

        "fact_id": "fact_1",

        "chunk_id": "chunk_1",

        "parameter": "dissolved_oxygen",

        "normalized_value": 1.5,

        "normalized_unit": "mg/L",

        "normalized_upper_value": None,

        "operator": "=",

        "location": "lake_erie",

        "location_status": "single_candidate",

        "date": "2023-07-15",

        "date_status": "single_candidate",

        "claim_type": "measurement_candidate",

        "source_path": "test.pdf",

        "locator": "page 1"
    }

    fact.update(updates)

    return fact


@pytest.fixture
def retriever():

    return StructuredRetriever(
        facts=[make_fact()]
    )


def test_less_than():

    assert compare_values(1.5, "<", 2)


def test_greater_than():

    assert compare_values(3, ">", 2)


def test_inclusive_comparison():

    assert compare_values(2, "<=", 2)


def test_equality():

    assert compare_values(2, "=", 2)


def test_invalid_operator():

    with pytest.raises(ValueError):

        compare_values(2, "invalid", 3)


def test_combined_match():

    assert combine_statuses([
        "MATCH",
        "MATCH"
    ]) == "MATCH"


def test_combined_unknown():

    assert combine_statuses([
        "MATCH",
        "UNKNOWN"
    ]) == "UNKNOWN"


def test_combined_mismatch():

    assert combine_statuses([
        "UNKNOWN",
        "MISMATCH"
    ]) == "MISMATCH"


def test_parameter_match(retriever):

    result = retriever.search(
        "Find dissolved oxygen"
    )

    assert result["matched_count"] == 1


def test_parameter_mismatch(retriever):

    result = retriever.search(
        "Find phosphorus"
    )

    assert result["matched_count"] == 0


def test_numerical_match(retriever):

    result = retriever.search(
        "Find dissolved oxygen below 2 mg/L"
    )

    assert result["matched_count"] == 1


def test_numerical_mismatch(retriever):

    result = retriever.search(
        "Find dissolved oxygen above 2 mg/L"
    )

    assert result["matched_count"] == 0


def test_year_match(retriever):

    result = retriever.search(
        "Find dissolved oxygen in 2023"
    )

    assert result["matched_count"] == 1


def test_year_mismatch(retriever):

    result = retriever.search(
        "Find dissolved oxygen in 2020"
    )

    assert result["matched_count"] == 0


def test_year_range(retriever):

    result = retriever.search(
        "Find dissolved oxygen between 2021 and 2024"
    )

    assert result["matched_count"] == 1


def test_location_match(retriever):

    result = retriever.search(
        "Find dissolved oxygen in Lake Erie"
    )

    assert result["matched_count"] == 1


def test_missing_location():

    retriever = StructuredRetriever(

        facts=[
            make_fact(
                location=None,
                location_status="missing"
            )
        ]
    )

    result = retriever.search(

        "Find dissolved oxygen in Lake Erie",

        include_unknown=True
    )

    assert result["unknown_count"] == 1

    assert result["matched_count"] == 0


def test_exclude_target():

    retriever = StructuredRetriever(

        facts=[
            make_fact(
                claim_type="target"
            )
        ]
    )

    result = retriever.search(
        "Find dissolved oxygen"
    )

    assert result["excluded_count"] == 1

    assert result["matched_count"] == 0


def test_unit_conversion():

    extractor = QueryConstraintExtractor()

    result = extractor.extract(
        "Find phosphorus above 500 µg/L"
    )

    constraint = result[
        "numerical_constraints"
    ][0]

    assert constraint["normalized_value"] == (
        pytest.approx(0.5)
    )

    assert constraint["normalized_unit"] == "mg/L"


def test_combined_constraints(retriever):

    result = retriever.search(
        "Find dissolved oxygen below 2 mg/L "
        "in Lake Erie in 2023"
    )

    assert result["matched_count"] == 1


def test_range_not_exact_measurement():

    retriever = StructuredRetriever(

        facts=[
            make_fact(
                normalized_upper_value=3.0
            )
        ]
    )

    result = retriever.search(
        "Find dissolved oxygen below 2 mg/L"
    )

    assert result["unknown_count"] == 1
