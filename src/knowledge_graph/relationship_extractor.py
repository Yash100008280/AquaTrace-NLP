
import re

from src.language_understanding.entity_extractor import (
    HybridEntityExtractor
)

from src.knowledge_graph.relationship_patterns import (
    RELATIONSHIP_PATTERNS
)

from src.knowledge_graph.entity_filter import (
    filter_entities
)

from src.knowledge_graph.relationship_validator import (
    validate_relationship
)


class RelationshipExtractor:

    def __init__(self, use_transformer=True):

        self.entity_extractor = HybridEntityExtractor(
            use_transformer=use_transformer
        )

        self.patterns = {

            predicate: re.compile(
                rf"\b(?:{pattern})\b",
                re.IGNORECASE
            )

            for predicate, pattern
            in RELATIONSHIP_PATTERNS.items()
        }

    def extract(self, text):

        if not isinstance(text, str):
            raise TypeError("Text must be a string.")

        relationships = []

        # Basic sentence segmentation.
        sentences = re.finditer(
            r"\S.*?(?:[.!?](?=\s|$)|$)",
            text,
            re.DOTALL
        )

        for sentence_match in sentences:

            sentence = sentence_match.group()

            entities = self.entity_extractor.extract(
                sentence
            )
            
            entities = filter_entities(entities)

            entities = sorted(
                entities,
                key=lambda entity: entity["start"]
            )

            # Examine adjacent entity pairs.
            for subject, object_entity in zip(
                entities,
                entities[1:]
            ):

                between = sentence[
                    subject["end"]:object_entity["start"]
                ]

                # Restrict extraction to short patterns.
                if len(between.split()) > 8:
                    continue

                for predicate, pattern in (
                    self.patterns.items()
                ):

                    match = pattern.search(between)

                    if match is None:
                        continue

                    negated = bool(
                        re.search(
                            r"\b(?:not|never|no)\b",
                            between,
                            re.IGNORECASE
                        )
                    )

                    uncertain = bool(
                        re.search(
                            r"\b(?:may|might|could|can|possibly)\b",
                            between,
                            re.IGNORECASE
                        )
                    )

                    relationships.append({

                        "subject": subject["canonical"],

                        "subject_type": subject["type"],

                        "predicate": predicate,

                        "object": object_entity["canonical"],

                        "object_type": object_entity["type"],

                        "negated": negated,

                        "modality": (
                            "possible"
                            if uncertain
                            else "asserted"
                        ),

                        "evidence": sentence,

                        "start": sentence_match.start(),

                        "end": sentence_match.end(),

                        "method": "rule_based",

                        "verification_status": "unverified"
                    })

                    break

        return [
              relation
              for relation in relationships
              if validate_relationship(relation)
        ]
