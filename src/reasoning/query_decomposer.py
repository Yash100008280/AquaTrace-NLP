
import re

from src.retrieval.query_analyzer import (
    QueryAnalyzer
)

from src.reasoning.decomposition_patterns import (
    CAUSAL_TEMPLATES,
    MULTI_ASPECT_TEMPLATES
)


class QueryDecomposer:

    def __init__(self, max_subqueries=5):

        if max_subqueries <= 0:

            raise ValueError(
                "max_subqueries must be positive."
            )

        self.max_subqueries = max_subqueries

        self.analyzer = QueryAnalyzer(
            use_transformer=False
        )

    @staticmethod
    def match_template(query, templates):

        normalized = query.casefold()

        for template in templates:

            if all(

                term.casefold() in normalized

                for term in template[
                    "required_terms"
                ]
            ):

                return template["subqueries"]

        return None

    @staticmethod
    def temporal_comparison(query):

        pattern = (

            r"\bcompare\s+"

            r"(?P<subject>.+?)\s+in\s+"

            r"(?P<year1>(?:19|20)\d{2})"

            r"\s+and\s+"

            r"(?P<year2>(?:19|20)\d{2})"

            r"\s*[?.]?$"
        )

        match = re.search(
            pattern,
            query,
            re.IGNORECASE
        )

        if not match:
            return None

        subject = match.group("subject")

        year1 = match.group("year1")

        year2 = match.group("year2")

        if year1 == year2:
            return None

        return [

            f"Find {subject} in {year1}.",

            f"Find {subject} in {year2}."
        ]

    @staticmethod
    def parameter_comparison(query, analysis):

        if "compare" not in query.casefold():
            return None

        parameters = list(
            dict.fromkeys(
                analysis["parameters"]
            )
        )

        if len(parameters) < 2:
            return None

        # Handle a specific supported
        # comparison pattern.
        pattern = (

            r"compare\s+the\s+roles?\s+of\s+"

            r".+?\s+in\s+(.+?)\s*[?.]?$"
        )

        match = re.search(
            pattern,
            query,
            re.IGNORECASE
        )

        if not match:
            return None

        context = match.group(1)

        return [

            f"What is the role of "
            f"{parameter.replace('_', ' ')} "
            f"in {context}?"

            for parameter in parameters
        ]

    def decompose(self, query):

        if not isinstance(query, str):

            raise TypeError(
                "Query must be a string."
            )

        query = query.strip()

        if not query:

            raise ValueError(
                "Query cannot be empty."
            )

        analysis = self.analyzer.analyze(
            query
        )

        strategy = "DIRECT"

        subqueries = self.temporal_comparison(
            query
        )

        if subqueries:

            strategy = "TEMPORAL_COMPARISON"

        if not subqueries:

            subqueries = (
                self.parameter_comparison(
                    query,
                    analysis
                )
            )

            if subqueries:

                strategy = "PARAMETER_COMPARISON"

        if not subqueries:

            subqueries = self.match_template(

                query,

                MULTI_ASPECT_TEMPLATES
            )

            if subqueries:

                strategy = "MULTI_ASPECT"

        if not subqueries:

            subqueries = self.match_template(

                query,

                CAUSAL_TEMPLATES
            )

            if subqueries:

                strategy = "CAUSAL_CHAIN"

        if not subqueries:

            subqueries = [query]

        subqueries = list(
            dict.fromkeys(subqueries)
        )

        original_count = len(subqueries)

        subqueries = subqueries[
            :self.max_subqueries
        ]

        steps = []

        for index, subquery in enumerate(
            subqueries,
            start=1
        ):

            steps.append({

                "step_id": f"S{index}",

                "query": subquery,

                "depends_on": (

                    [f"S{index - 1}"]

                    if strategy == "CAUSAL_CHAIN"
                    and index > 1

                    else []
                ),

                "status": "pending"
            })

        return {

            "original_query": query,

            "strategy": strategy,

            "primary_intent": (
                analysis["primary_intent"]
            ),

            "is_decomposed": (
                strategy != "DIRECT"
            ),

            "subquery_count": len(steps),

            "truncated": (
                original_count > len(steps)
            ),

            "requires_multi_hop": (
                strategy == "CAUSAL_CHAIN"
                and len(steps) > 1
            ),

            "requires_multi_source": (
                strategy != "DIRECT"
                or analysis["requires_multi_source"]
            ),

            "original_constraints": {

                "parameters": analysis["parameters"],

                "locations": analysis["locations"],

                "dates": analysis["dates"]
            },

            "steps": steps
        }
  