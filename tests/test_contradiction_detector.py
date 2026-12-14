
import pytest

from src.reasoning.contradiction_detector import (
    ContradictionDetector
)


@pytest.fixture
def detector():

    return ContradictionDetector()


@pytest.fixture
def fact():

    return {

        "fact_id": "F1",

        "parameter": "phosphorus",

        "normalized_value": 0.5,

        "normalized_unit": "mg/L",

        "location": "lake_erie",

        "location_status": "single_candidate",

        "date": "2023-06-15",

        "date_status": "single_candidate",

        "date_precision": "day",

        "measurement_id": "TEST:SAMPLE001",

        "claim_type": "measurement_candidate",

        "operator": "=",

        "upper_value": None
    }


def test_equivalent(detector, fact):

    result = detector.compare_measurements(

        fact,

        {**fact, "fact_id": "F2"}
    )

    assert result["label"] == "EQUIVALENT"


def test_different_dates(detector, fact):

    second = {

        **fact,

        "date": "2023-07-15",

        "normalized_value": 0.8
    }

    result = detector.compare_measurements(
        fact,
        second
    )

    assert result["label"] == "CONTEXT_DIFFERENCE"


def test_different_locations(detector, fact):

    second = {

        **fact,

        "location": "maumee_river"
    }

    assert detector.compare_measurements(

        fact, second

    )["label"] == "CONTEXT_DIFFERENCE"


def test_different_parameters(detector, fact):

    second = {

        **fact,

        "parameter": "nitrogen"
    }

    assert detector.compare_measurements(

        fact, second

    )["label"] == "NOT_COMPARABLE"


def test_potential_contradiction(detector, fact):

    second = {

        **fact,

        "normalized_value": 0.9
    }

    assert detector.compare_measurements(

        fact, second

    )["label"] == "POTENTIAL_CONTRADICTION"


def test_missing_identity(detector, fact):

    second = {

        **fact,

        "measurement_id": None,

        "normalized_value": 0.9
    }

    assert detector.compare_measurements(

        fact, second

    )["label"] == "INSUFFICIENT_CONTEXT"


def test_different_events(detector, fact):

    second = {

        **fact,

        "measurement_id": "TEST:SAMPLE002",

        "normalized_value": 0.9
    }

    assert detector.compare_measurements(

        fact, second

    )["label"] == "CONTEXT_DIFFERENCE"


def test_numerical_agreement(detector, fact):

    second = {

        **fact,

        "measurement_id": None
    }

    assert detector.compare_measurements(

        fact, second

    )["label"] == "NUMERICAL_AGREEMENT"


def test_tolerance(detector, fact):

    second = {

        **fact,

        "normalized_value": 0.502
    }

    assert detector.compare_measurements(

        fact, second

    )["label"] == "EQUIVALENT"


def test_target_vs_measurement(detector, fact):

    second = {

        **fact,

        "claim_type": "target"
    }

    assert detector.compare_measurements(

        fact, second

    )["label"] == "NOT_COMPARABLE"


def test_ambiguous_location(detector, fact):

    second = {

        **fact,

        "location_status": "ambiguous",

        "normalized_value": 0.9
    }

    assert detector.compare_measurements(

        fact, second

    )["label"] == "INSUFFICIENT_CONTEXT"


def test_year_only(detector, fact):

    second = {

        **fact,

        "date": "2023",

        "date_precision": "year",

        "normalized_value": 0.9
    }

    assert detector.compare_measurements(

        fact, second

    )["label"] == "INSUFFICIENT_CONTEXT"


def test_inequality(detector, fact):

    second = {

        **fact,

        "operator": "<"
    }

    assert detector.compare_measurements(

        fact, second

    )["label"] == "NOT_COMPARABLE"


def test_invalid_value(detector, fact):

    second = {

        **fact,

        "normalized_value": float("nan")
    }

    assert detector.compare_measurements(

        fact, second

    )["label"] == "INSUFFICIENT_CONTEXT"


def test_pair_scan(detector, fact):

    facts = [

        fact,

        {
            **fact,

            "fact_id": "F2",

            "normalized_value": 0.9
        }
    ]

    result = detector.scan_measurements(
        facts
    )

    assert result["examined_pairs"] == 1

    assert result["conflict_count"] == 1


def test_pair_limit(detector, fact):

    result = detector.scan_measurements(

        [fact, fact, fact],

        max_pairs=1
    )

    assert result["examined_pairs"] == 1

    assert result["truncated"]


class FakeNLI:

    def compare(self, premise, hypothesis):

        return {

            "scores": {

                "contradiction": 0.98,

                "entailment": 0.01,

                "neutral": 0.01
            },

            "truncated": False
        }


def test_text_contradiction():

    detector = ContradictionDetector(

        nli_model=FakeNLI()
    )

    result = detector.compare_text(

        "Phosphorus promotes blooms.",

        "Phosphorus does not promote blooms."
    )

    assert result["label"] == (
        "POTENTIAL_TEXT_CONTRADICTION"
    )


def test_invalid_tolerance():

    with pytest.raises(ValueError):

        ContradictionDetector(

            relative_tolerance=-1
        )
