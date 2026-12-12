
import pytest

from src.language_understanding.unit_normalizer import (
    convert_to_canonical
)

from src.language_understanding.measurements import (
    extract_measurements
)

from src.language_understanding.temporal_extractor import (
    extract_dates
)

from src.language_understanding.fact_extractor import (
    ScientificFactExtractor
)


def test_microgram_conversion():

    value, unit = convert_to_canonical(
        50,
        "µg/L"
    )

    assert value == pytest.approx(0.05)

    assert unit == "mg/L"


def test_nanogram_conversion():

    value, unit = convert_to_canonical(
        50000,
        "ng/L"
    )

    assert value == pytest.approx(0.05)

    assert unit == "mg/L"


def test_temperature_conversion():

    value, unit = convert_to_canonical(
        77,
        "°F"
    )

    assert value == pytest.approx(25)

    assert unit == "°C"


def test_exact_measurement():

    results = extract_measurements(

        "Dissolved oxygen concentration "
        "was measured at 7.5 mg/L."
    )

    assert len(results) == 1

    assert results[0]["parameter"] == (
        "dissolved_oxygen"
    )

    assert results[0]["value"] == 7.5


def test_scientific_notation():

    results = extract_measurements(
        "Total phosphorus was 5e-2 mg/L."
    )

    assert results[0]["value"] == pytest.approx(
        0.05
    )


def test_measurement_range():

    results = extract_measurements(
        "Dissolved oxygen was 5–10 mg/L."
    )

    assert results[0]["operator"] == "range"

    assert results[0]["value"] == 5

    assert results[0]["upper_value"] == 10


def test_inequality():

    results = extract_measurements(
        "Microcystin was above 10 µg/L."
    )

    assert results[0]["operator"] == ">"


def test_approximation():

    results = extract_measurements(
        "Phosphorus was approximately 0.05 mg/L."
    )

    assert results[0]["operator"] == "~"


def test_ph_measurement():

    results = extract_measurements(
        "pH was 7.8."
    )

    assert results[0]["unit"] == "unitless"

    assert results[0]["value"] == 7.8


def test_invalid_unit():

    results = extract_measurements(
        "Total phosphorus was 25 °C."
    )

    assert results == []


def test_missing_unit():

    results = extract_measurements(
        "Total phosphorus was 50."
    )

    assert results == []


def test_date_extraction():

    dates = extract_dates(
        "July 15, 2025"
    )

    assert len(dates) == 1

    assert dates[0]["date"] == "2025-07-15"

    assert dates[0]["precision"] == "day"


def test_month_precision():

    dates = extract_dates(
        "July 2025"
    )

    assert dates[0]["date"] == "2025-07"

    assert dates[0]["precision"] == "month"


def test_contextual_fact():

    extractor = ScientificFactExtractor(
        use_transformer=False
    )

    results = extractor.extract(

        "Dissolved oxygen was 7.5 mg/L "
        "in Lake Erie on July 15, 2025."
    )

    assert len(results) == 1

    assert results[0]["location"] == "lake_erie"

    assert results[0]["date"] == "2025-07-15"


def test_ambiguous_location():

    extractor = ScientificFactExtractor(
        use_transformer=False
    )

    results = extractor.extract(

        "Phosphorus was 0.05 mg/L in a study "
        "comparing Lake Erie and Maumee River."
    )

    assert results[0]["location"] is None

    assert results[0]["location_status"] == (
        "ambiguous"
    )


def test_missing_context():

    extractor = ScientificFactExtractor(
        use_transformer=False
    )

    results = extractor.extract(
        "Dissolved oxygen was 7.5 mg/L."
    )

    assert results[0]["location"] is None

    assert results[0]["date"] is None


def test_threshold_requires_review():

    extractor = ScientificFactExtractor(
        use_transformer=False
    )

    results = extractor.extract(

        "The regulatory threshold for phosphorus "
        "was discussed. Phosphorus was 0.05 mg/L "
        "according to the guideline."
    )

    assert results[0]["claim_type"] == (
        "requires_review"
    )


def test_evidence_offsets():

    extractor = ScientificFactExtractor(
        use_transformer=False
    )

    text = (

        "Monitoring continued. "

        "Phosphorus was 0.05 mg/L in Lake Erie."
    )

    results = extractor.extract(text)

    for fact in results:

        assert text[
            fact["start"]:fact["end"]
        ].strip() == fact["evidence"]
