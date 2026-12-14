
import math


class EvidenceScorer:

    DEFAULT_WEIGHTS = {
        "relevance": 0.50,
        "coverage": 0.25,
        "agreement": 0.15,
        "provenance": 0.10
    }

    VALID_METHODS = {
        "bm25",
        "semantic",
        "graph"
    }

    def __init__(self, weights=None):

        self.weights = dict(
            self.DEFAULT_WEIGHTS
            if weights is None
            else weights
        )

        if set(self.weights) != set(
            self.DEFAULT_WEIGHTS
        ):
            raise ValueError(
                "Invalid weight names."
            )

        if any(
            not math.isfinite(value)
            or value < 0
            for value in self.weights.values()
        ):
            raise ValueError(
                "Weights must be finite "
                "and non-negative."
            )

        if not math.isclose(
            sum(self.weights.values()),
            1.0
        ):
            raise ValueError(
                "Weights must sum to 1."
            )

    @staticmethod
    def relevance_score(ranks):

        valid_ranks = [
            rank for rank in ranks
            if rank > 0
        ]

        if not valid_ranks:
            return 0.0

        return 1.0 / min(valid_ranks)

    @staticmethod
    def coverage_score(steps, total_steps):

        if total_steps <= 0:
            return 0.0

        return min(
            len(set(steps)) / total_steps,
            1.0
        )

    def agreement_score(self, methods):

        valid = (
            set(methods)
            & self.VALID_METHODS
        )

        return len(valid) / len(
            self.VALID_METHODS
        )

    @staticmethod
    def provenance_score(document):

        fields = [
            "chunk_id",
            "source_path",
            "locator",
            "text"
        ]

        available = sum(
            document.get(field) is not None
            and document.get(field) != ""
            and document.get(field) != {}
            for field in fields
        )

        return available / len(fields)

    def score(self, evidence, total_steps):

        components = {

            "relevance": self.relevance_score(
                evidence["retrieval_ranks"]
            ),

            "coverage": self.coverage_score(
                evidence["retrieved_steps"],
                total_steps
            ),

            "agreement": self.agreement_score(
                evidence["retrieval_methods"]
            ),

            "provenance": self.provenance_score(
                evidence
            )
        }

        contributions = {

            name: value * self.weights[name]

            for name, value in components.items()
        }

        return {

            "evidence_score": sum(
                contributions.values()
            ),

            "score_components": components,

            "score_contributions": contributions
        }
