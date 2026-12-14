import math
from datetime import date

from src.language_understanding.unit_normalizer import (
    convert_to_canonical,
    normalize_unit,
)


def extract_csv_facts(chunk):
    record = chunk["metadata"]["original_record"]

    characteristic = record.get(
        "CharacteristicName", ""
    ).strip().lower()

    fraction = record.get(
        "ResultSampleFractionText", ""
    ).strip().lower()

    if characteristic == "phosphorus":
        parameter = {
            "total": "total_phosphorus",
            "dissolved": "dissolved_phosphorus",
        }.get(fraction, "phosphorus")

    elif characteristic == "nitrogen":
        parameter = "nitrogen"

    elif characteristic == "chlorophyll a":
        parameter = "chlorophyll_a"

    else:
        return []

    detection = record.get(
        "ResultDetectionConditionText", ""
    ).strip()

    if detection:
        return []

    raw_value = record.get("ResultMeasureValue", "")

    try:
        value = float(raw_value)
    except (ValueError, TypeError):
        return []

    if not math.isfinite(value) or value < 0:
        return []

    raw_unit = record.get(
        "ResultMeasure/MeasureUnitCode", ""
    )

    unit = normalize_unit(
        raw_unit.lower().replace(" as p", "")
    )

    if unit not in {"mg/L", "µg/L", "g/L", "ng/L"}:
        return []

    normalized_value, normalized_unit = (
        convert_to_canonical(value, unit)
    )

    location = record.get(
        "MonitoringLocationIdentifier", ""
    ).strip()

    sampling_date = record.get(
        "ActivityStartDate", ""
    ).strip()

    try:
        sampling_date = date.fromisoformat(
            sampling_date
        ).isoformat()
    except ValueError:
        sampling_date = None

    status = record.get("ResultStatusIdentifier", "")
    qualifier = record.get("MeasureQualifierCode", "")

    activity_type = record.get("ActivityTypeCode", "").strip()
    value_type = record.get("ResultValueTypeName", "").strip()

    claim_type = (
        "measurement_candidate"
        if status in {"Accepted", "Final"}
        and not qualifier.strip()
        and activity_type == "Sample-Routine"
        and value_type == "Actual"
        else "requires_review"
    )

    text = chunk["text"]

    return [{
        "parameter": parameter,
        "value": value,
        "upper_value": None,
        "unit": unit,
        "raw_unit": raw_unit,
        "operator": "=",

        "normalized_value": normalized_value,
        "normalized_upper_value": None,
        "normalized_unit": normalized_unit,

        "location": location or None,
        "location_status": (
            "single_candidate" if location else "missing"
        ),
        "location_candidates": [location] if location else [],

        "date": sampling_date,
        "date_precision": "day" if sampling_date else None,
        "date_status": (
            "single_candidate" if sampling_date else "missing"
        ),
        "date_candidates": (
            [{"date": sampling_date, "precision": "day"}]
            if sampling_date else []
        ),

        "claim_type": claim_type,
        "verification_status": "unverified",

        "measurement_id": chunk["document_id"],
        "activity_id": record.get("ActivityIdentifier"),
        "sample_fraction": fraction,
        "result_status": status,
        "qualifier": qualifier,
        "activity_type": activity_type,
        "result_value_type": value_type,
        "chemical_basis": (
            "P" if "as p" in raw_unit.lower() else None
        ),
        "usgs_parameter_code": record.get("USGSPCode"),

        "evidence": text,
        "sentence": text,
        "sentence_start": 0,
        "start": 0,
        "end": len(text),

        "method": "structured_csv",
    }]