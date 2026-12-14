
import json
import argparse

from pathlib import Path

from src.reasoning.contradiction_detector import (
    ContradictionDetector
)


ROOT = Path(__file__).resolve().parents[1]


def measurement(
    fact_id,
    value,
    **overrides
):

    fact = {

        "fact_id": fact_id,

        "parameter": "phosphorus",

        "normalized_value": value,

        "normalized_unit": "mg/L",

        "location": "lake_erie",

        "location_status": "single_candidate",

        "date": "2023-06-15",

        "date_status": "single_candidate",

        "date_precision": "day",

        "measurement_id": "DEMO:SAMPLE001",

        "claim_type": "measurement_candidate",

        "operator": "=",

        "upper_value": None,

        "source_path": f"synthetic/{fact_id}.txt"
    }

    fact.update(overrides)

    return fact


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--nli",
        action="store_true"
    )

    parser.add_argument(
        "--real",
        action="store_true"
    )

    args = parser.parse_args()

    detector = ContradictionDetector()

    experiments = [

        (
            "Equivalent measurements",

            measurement("F1", 0.5),

            measurement("F2", 0.5)
        ),

        (
            "Different observation dates",

            measurement("F3", 0.1),

            measurement(
                "F4",
                0.5,
                date="2023-07-15"
            )
        ),

        (
            "Different locations",

            measurement("F5", 0.1),

            measurement(
                "F6",
                0.5,
                location="maumee_river"
            )
        ),

        (
            "Potential contradiction",

            measurement("F7", 0.1),

            measurement("F8", 0.5)
        ),

        (
            "Missing measurement identity",

            measurement("F9", 0.1),

            measurement(
                "F10",
                0.5,
                measurement_id=None
            )
        ),

        (
            "Target versus observation",

            measurement("F11", 0.1),

            measurement(
                "F12",
                0.5,
                claim_type="target"
            )
        )
    ]

    for name, first, second in experiments:

        print("\n" + "=" * 60)

        print(name)

        result = detector.compare_measurements(
            first,
            second
        )

        print(json.dumps(result, indent=2))

    if args.nli:

        result = detector.compare_text(

            "Phosphorus promotes harmful algal blooms.",

            "Phosphorus does not promote harmful algal blooms."
        )

        print("\nNLI RESULT")

        print(json.dumps(result, indent=2))

    if args.real:

        path = (

            ROOT

            / "data"

            / "processed"

            / "latest_evidence.json"
        )

        evidence = json.loads(

            path.read_text(encoding="utf-8")
        )

        facts = evidence.get(
            "structured_evidence",
            []
        )

        result = detector.scan_measurements(
            facts
        )

        print("\nREAL EVIDENCE ANALYSIS")

        print(json.dumps(result, indent=2))

        output = (

            ROOT

            / "data"

            / "processed"

            / "latest_contradictions.json"
        )

        output.write_text(

            json.dumps(result, indent=2),

            encoding="utf-8"
        )

        print("Saved:", output)


if __name__ == "__main__":

    main()
