
import re

from src.retrieval.query_analyzer import (
    QueryAnalyzer
)


class VerificationContext:

    def __init__(self, analyzer=None):

        self.analyzer = (
            analyzer
            if analyzer is not None
            else QueryAnalyzer(
                use_transformer=False
            )
        )

    @staticmethod
    def date_keys(dates):

        return {
            (date.get("date"), date.get("precision"))
            for date in dates
        }

    def check(self, claim, evidence):

        claim_analysis = self.analyzer.analyze(
            claim
        )

        evidence_analysis = self.analyzer.analyze(
            evidence
        )

        missing = {}

        for field in ["parameters", "locations"]:

            required = set(
                claim_analysis[field]
            )

            available = set(
                evidence_analysis[field]
            )

            absent = required - available

            if absent:

                missing[field] = sorted(absent)

        required_dates = self.date_keys(
            claim_analysis["dates"]
        )

        available_dates = self.date_keys(
            evidence_analysis["dates"]
        )

        missing_dates = (
            required_dates - available_dates
        )

        if missing_dates:

            missing["dates"] = [
                list(date)
                for date in missing_dates
            ]

        # Conservative baseline:
        # defer claims containing explicit numbers
        # other than recognized dates.
        remaining = claim

        for date in claim_analysis["dates"]:

            remaining = remaining.replace(
                date["text"],
                ""
            )

        quantitative = bool(

            re.search(
                r"\d",
                remaining
            )
        )

        if quantitative:

            return {

                "eligible": False,

                "reason": (
                    "Structured numerical "
                    "verification required."
                ),

                "missing_context": missing
            }

        if missing:

            return {

                "eligible": False,

                "reason": (
                    "Required context not found."
                ),

                "missing_context": missing
            }

        return {

            "eligible": True,

            "reason": (
                "Basic context checks passed."
            ),

            "missing_context": {}
        }
