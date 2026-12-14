
ROUTING_POLICY = {
    "EXACT": ["bm25"],
    "SEMANTIC": ["semantic"],
    "RELATIONSHIP": ["semantic", "graph"],
    "TEMPORAL": ["bm25", "semantic", "graph"],
    "NUMERICAL": ["bm25", "semantic", "graph"],
    "COMPLEX": ["bm25", "semantic", "graph"]
}


class RetrievalRouter:

    def route(self, analysis):

        primary_intent = analysis["primary_intent"]

        engines = list(
            ROUTING_POLICY.get(
                primary_intent,
                ["bm25", "semantic"]
            )
        )

        intents = analysis.get("intents", [])

        # Preserve exact matching requirements.
        if "EXACT" in intents:
            engines.append("bm25")

        # Preserve relationship requirements.
        if analysis.get("requires_graph"):
            engines.append("graph")

        # Preserve temporal requirements.
        if analysis.get("requires_temporal_filter"):
            engines.extend([
                "bm25",
                "semantic",
                "graph"
            ])

        # Preserve numerical requirements.
        if analysis.get("requires_numerical_evidence"):
            engines.extend([
                "bm25",
                "semantic",
                "graph"
            ])

        # Remove duplicates while preserving order.
        engines = list(
            dict.fromkeys(engines)
        )

        return {
            "primary_intent": primary_intent,
            "engines": engines,
            "requires_temporal_filter": analysis.get(
                "requires_temporal_filter", False
            ),
            "requires_numerical_evidence": analysis.get(
                "requires_numerical_evidence", False
            ),
            "requires_multi_source": analysis.get(
                "requires_multi_source", False
            )
        }
