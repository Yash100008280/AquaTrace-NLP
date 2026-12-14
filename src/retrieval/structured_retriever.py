
import json
import math

from pathlib import Path

from src.retrieval.query_constraints import (
    QueryConstraintExtractor
)


ROOT = Path(__file__).resolve().parents[2]

FACTS_FILE = (
    ROOT / "data" / "processed" / "facts.jsonl"
)


def compare_values(value, operator, threshold):

    if operator == "<":
        return value < threshold

    if operator == ">":
        return value > threshold

    if operator == "<=":
        return value <= threshold

    if operator == ">=":
        return value >= threshold

    if operator == "=":
        return math.isclose(
            value,
            threshold,
            rel_tol=1e-9,
            abs_tol=1e-12
        )

    raise ValueError(
        f"Unsupported operator: {operator}"
    )


def combine_statuses(statuses):

    if "MISMATCH" in statuses:
        return "MISMATCH"

    if "UNKNOWN" in statuses:
        return "UNKNOWN"

    return "MATCH"


class StructuredRetriever:

    def __init__(self, facts=None):

        self.extractor = QueryConstraintExtractor()

        self.facts = (
            facts
            if facts is not None
            else self.load_facts()
        )

    @staticmethod
    def load_facts():

        if not FACTS_FILE.exists():

            raise FileNotFoundError(
                f"Facts file not found: {FACTS_FILE}"
            )

        with FACTS_FILE.open(
            "r",
            encoding="utf-8"
        ) as file:

            return [
                json.loads(line)
                for line in file
                if line.strip()
            ]

    @staticmethod
    def match_parameter(fact, constraints):

        parameters = constraints["parameters"]

        if not parameters:
            if (
                constraints.get("numerical_constraints")
                or constraints.get("numerical_parse_failed")
            ):
                return "UNKNOWN"

            return "MATCH"

        parameter = fact.get("parameter")

        if not parameter:
            return "UNKNOWN"

        expanded = set(parameters)

        if "phosphorus" in expanded:
            expanded.update({
                "total_phosphorus",
                "dissolved_phosphorus"
            })

        if parameter in expanded:
            return "MATCH"

        return "MISMATCH"

    @staticmethod
    def match_location(fact, constraints):

        locations = constraints["locations"]

        if not locations:
            return "MATCH"

        if fact.get("location_status") != (
            "single_candidate"
        ):
            return "UNKNOWN"

        location = fact.get("location")

        if not location:
            return "UNKNOWN"

        if location in locations:
            return "MATCH"

        return "MISMATCH"

    @staticmethod
    def match_date(fact, constraints):

        years = constraints["years"]

        year_range = constraints["year_range"]

        if not years and not year_range:
            return "MATCH"

        if fact.get("date_status") != (
            "single_candidate"
        ):
            return "UNKNOWN"

        date = fact.get("date")

        if not date:
            return "UNKNOWN"

        try:

            year = int(str(date)[:4])

        except (ValueError, TypeError):

            return "UNKNOWN"

        if year_range:

            start, end = year_range

            if start <= year <= end:
                return "MATCH"

            return "MISMATCH"

        if year in years:
            return "MATCH"

        return "MISMATCH"

    @staticmethod
    def match_numerical(fact, constraints):

        numerical = constraints[
            "numerical_constraints"
        ]

        if constraints.get("numerical_parse_failed"):
            return "UNKNOWN"

        if not numerical:
            return "MATCH"

        value = fact.get("normalized_value")

        unit = fact.get("normalized_unit")

        if value is None or unit is None:
            return "UNKNOWN"

        # Do not treat ranges or inequalities
        # as exact observed measurements.
        if fact.get("normalized_upper_value") is not None:
            return "UNKNOWN"

        if fact.get("operator") != "=":
            return "UNKNOWN"

        statuses = []

        for constraint in numerical:

            if unit != constraint["normalized_unit"]:

                statuses.append("MISMATCH")

                continue

            matched = compare_values(

                value,

                constraint["operator"],

                constraint["normalized_value"]
            )

            statuses.append(
                "MATCH" if matched else "MISMATCH"
            )

        return combine_statuses(statuses)

    def evaluate_fact(self, fact, constraints):

        checks = {

            "parameter": self.match_parameter(
                fact,
                constraints
            ),

            "location": self.match_location(
                fact,
                constraints
            ),

            "date": self.match_date(
                fact,
                constraints
            ),

            "numerical": self.match_numerical(
                fact,
                constraints
            )
        }

        status = combine_statuses(
            checks.values()
        )

        return {

            **fact,

            "constraint_checks": checks,

            "constraint_status": status,

            "retrieval_method": "structured"
        }

    def search(
        self,
        query,
        top_k=10,
        include_unknown=False
    ):

        if top_k <= 0:

            raise ValueError(
                "top_k must be positive."
            )

        constraints = self.extractor.extract(
            query
        )

        matched = []

        unknown = []

        mismatched_count = 0

        excluded_count = 0

        for fact in self.facts:

            # Exclude targets, forecasts,
            # thresholds and requirements.
            if fact.get("claim_type") != (
                "measurement_candidate"
            ):

                excluded_count += 1

                continue

            result = self.evaluate_fact(
                fact,
                constraints
            )

            status = result["constraint_status"]

            if status == "MATCH":

                matched.append(result)

            elif status == "UNKNOWN":

                unknown.append(result)

            else:

                mismatched_count += 1

        results = matched.copy()

        if include_unknown:

            results.extend(unknown)

        return {

            "query": query,

            "constraints": constraints,

            "matched_count": len(matched),

            "unknown_count": len(unknown),

            "mismatched_count": mismatched_count,

            "excluded_count": excluded_count,

            "total_facts": len(self.facts),

            "results": results[:top_k]
        }
