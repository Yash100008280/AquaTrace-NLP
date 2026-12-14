
import re

from src.retrieval.query_patterns import (
    INTENT_PATTERNS
)

from src.preprocessing.tokenizer import (
    tokenize
)

from src.language_understanding.entity_extractor import (
    HybridEntityExtractor
)

from src.language_understanding.temporal_extractor import (
    extract_dates
)


INTENT_PRIORITY = [

    "COMPLEX",

    "TEMPORAL",

    "NUMERICAL",

    "RELATIONSHIP",

    "EXACT",

    "SEMANTIC"
]


class QueryAnalyzer:

    def __init__(self, use_transformer=False):

        self.entity_extractor = HybridEntityExtractor(
            use_transformer=use_transformer
        )

        self.patterns = {

            intent: re.compile(
                pattern,
                re.IGNORECASE
            )

            for intent, pattern
            in INTENT_PATTERNS.items()
        }

    def analyze(self, query):

        if not isinstance(query, str):

            raise TypeError(
                "Query must be a string."
            )

        query = query.strip()

        if not query:

            raise ValueError(
                "Query cannot be empty."
            )

        tokens = tokenize(query)

        entities = self.entity_extractor.extract(
            query
        )

        dates = extract_dates(query)

        quoted_phrases = re.findall(
            r'"([^"]+)"',
            query
        )

        intents = set()

        matched_patterns = {}

        for intent, pattern in self.patterns.items():

            matches = pattern.findall(query)

            if matches:

                intents.add(intent)

                matched_patterns[intent] = matches

        if dates:

            intents.add("TEMPORAL")

        if quoted_phrases:

            intents.add("EXACT")

        # Short keyword-style queries.
        if len(tokens) <= 3 and not intents:

            intents.add("EXACT")

        # Default fallback.
        if not intents:

            intents.add("SEMANTIC")

        primary_intent = next(

            intent

            for intent in INTENT_PRIORITY

            if intent in intents
        )

        parameters = sorted({

            entity["canonical"]

            for entity in entities

            if entity["type"] == "PARAMETER"
        })

        plural_parameters = {
            r"\bwater temperatures\b": "water_temperature",
            r"\bphosphorus concentrations\b": "phosphorus",
            r"\bnitrogen concentrations\b": "nitrogen",
            r"\bmicrocystins\b": "microcystin",
            r"\bchlorophyll[- ]a concentrations\b": "chlorophyll_a"
        }

        for pattern, canonical in plural_parameters.items():
            if re.search(pattern, query, re.IGNORECASE):
                if canonical == "phosphorus" and any(
                    p in parameters for p in [
                        "total_phosphorus",
                        "dissolved_phosphorus"
                    ]
                ):
                    continue

                parameters.append(canonical)

        parameters = sorted(set(parameters))

        locations = sorted({

            entity["canonical"]

            for entity in entities

            if entity["type"] == "LOCATION"
        })

        return {

            "query": query,

            "tokens": tokens,

            "token_count": len(tokens),

            "primary_intent": primary_intent,

            "intents": sorted(intents),

            "entities": entities,

            "dates": dates,

            "parameters": parameters,

            "locations": locations,

            "quoted_phrases": quoted_phrases,

            "matched_patterns": matched_patterns,

            "requires_temporal_filter": (
                "TEMPORAL" in intents
            ),

            "requires_numerical_evidence": (
                "NUMERICAL" in intents
            ),

            "requires_graph": (
                "RELATIONSHIP" in intents
            ),

            "requires_multi_source": (
                "COMPLEX" in intents
            )
        }
