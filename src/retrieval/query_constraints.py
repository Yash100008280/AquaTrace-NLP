
import re

from src.retrieval.query_analyzer import QueryAnalyzer

from src.language_understanding.unit_normalizer import (
    convert_to_canonical
)


OPERATOR_MAP = {
    "less than": "<",
    "below": "<",
    "under": "<",
    "greater than": ">",
    "above": ">",
    "at most": "<=",
    "at least": ">=",
    "equal to": "=",
    "<=": "<=",
    ">=": ">=",
    "<": "<",
    ">": ">",
    "=": "=",
    "≤": "<=",
    "≥": ">="
}


NUMBER_PATTERN = re.compile(
    r"(?P<operator>"
    r"less than|below|under|greater than|above|"
    r"at most|at least|equal to|<=|>=|≤|≥|<|>|="
    r")\s*"
    r"(?P<value>[+-]?\d+(?:\.\d+)?)\s*"
    r"(?P<unit>"
    r"mg/L|µg/L|μg/L|ug/L|ng/L|g/L|"
    r"NTU|°C|°F|%|K"
    r")(?![\w/])",
    re.IGNORECASE
)


class QueryConstraintExtractor:

    def __init__(self):

        self.analyzer = QueryAnalyzer(
            use_transformer=False
        )

    def extract(self, query):

        analysis = self.analyzer.analyze(query)

        numerical_constraints = []

        for match in NUMBER_PATTERN.finditer(query):

            operator = OPERATOR_MAP[
                match.group("operator").lower()
            ]

            value = float(
                match.group("value")
            )

            unit = match.group("unit")

            normalized_value, normalized_unit = (
                convert_to_canonical(
                    value,
                    unit
                )
            )

            numerical_constraints.append({

                "operator": operator,

                "value": value,

                "unit": unit,

                "normalized_value": normalized_value,

                "normalized_unit": normalized_unit
            })

        comparison_pattern = re.compile(
            r"(?:\b(?:less than|below|under|greater than|"
            r"above|at most|at least|equal to)\b|"
            r"<=|>=|<|>|=|\u2264|\u2265)"
            r"\s*[+-]?\d",
            re.IGNORECASE
        )

        comparison_starts = {
            match.start()
            for match in comparison_pattern.finditer(query)
        }

        parsed_starts = {
            match.start()
            for match in NUMBER_PATTERN.finditer(query)
        }

        numerical_parse_failed = bool(
            comparison_starts - parsed_starts
        )

        years = sorted({

            int(date["date"][:4])

            for date in analysis["dates"]
        })

        year_range = None

        # Detect explicit year ranges.
        range_match = re.search(
            r"\b(?:between|from)\s+"
            r"((?:19|20)\d{2})\s+"
            r"(?:and|to)\s+"
            r"((?:19|20)\d{2})\b",
            query,
            re.IGNORECASE
        )

        if range_match:

            start = int(range_match.group(1))

            end = int(range_match.group(2))

            year_range = [
                min(start, end),
                max(start, end)
            ]

        return {

            "query": query,

            "parameters": analysis["parameters"],

            "locations": analysis["locations"],

            "dates": analysis["dates"],

            "years": years,

            "year_range": year_range,

            "numerical_constraints": (
                numerical_constraints
            ),

            "numerical_parse_failed": numerical_parse_failed,

            "primary_intent": (
                analysis["primary_intent"]
            )
        }
