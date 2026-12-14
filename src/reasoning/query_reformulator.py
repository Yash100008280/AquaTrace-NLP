
import re

from src.preprocessing.tokenizer import tokenize


class QueryReformulator:

    STOPWORDS = {
        "a", "an", "the", "is",
        "are", "was", "were", "of",
        "in", "on", "at", "to",
        "for", "with", "by", "that",
        "this", "it"
    }

    DOMAIN_EXPANSIONS = {

        "agricultural runoff": [
            "nutrient loading",
            "fertilizer",
            "watershed"
        ],

        "harmful algal blooms": [
            "HABs",
            "cyanobacteria",
            "eutrophication"
        ],

        "phosphorus": [
            "phosphate",
            "nutrient enrichment"
        ],

        "nitrogen": [
            "nitrate",
            "nutrient loading"
        ],

        "oxygen depletion": [
            "hypoxia",
            "dissolved oxygen"
        ],

        "microcystin": [
            "cyanotoxin",
            "toxin exposure"
        ],

        "water quality": [
            "monitoring",
            "water chemistry"
        ]
    }

    def keyword_query(self, claim):

        tokens = tokenize(claim)

        keywords = [

            token

            for token in tokens

            if token not in self.STOPWORDS
        ]

        return " ".join(
            dict.fromkeys(keywords)
        ) or claim

    def expanded_query(self, claim):

        expansions = []

        lowered = claim.casefold()

        for term, alternatives in (
            self.DOMAIN_EXPANSIONS.items()
        ):

            pattern = (
                r"\b"
                + re.escape(term)
                + r"\b"
            )

            if re.search(pattern, lowered):

                expansions.extend(
                    alternatives
                )

        expansions = list(
            dict.fromkeys(expansions)
        )

        return " ".join(
            [claim, *expansions]
        )

    @staticmethod
    def conflict_query(claim):

        return (
            claim
            + " conflicting evidence "
            + "limitations exceptions uncertainty"
        )

    def generate(self, claim):

        if not claim.strip():

            raise ValueError(
                "Claim cannot be empty."
            )

        variants = [

            {
                "strategy": "original",

                "query": claim
            },

            {
                "strategy": "keywords",

                "query": self.keyword_query(
                    claim
                )
            },

            {
                "strategy": "domain_expansion",

                "query": self.expanded_query(
                    claim
                )
            },

            {
                "strategy": "conflict_search",

                "query": self.conflict_query(
                    claim
                )
            }
        ]

        unique = []

        seen = set()

        for variant in variants:

            key = " ".join(

                variant["query"]
                .casefold()
                .split()
            )

            if key not in seen:

                seen.add(key)

                unique.append(variant)

        return unique
  