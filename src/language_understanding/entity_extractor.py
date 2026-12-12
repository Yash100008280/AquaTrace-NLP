
import re

from src.language_understanding.ner import (
    EntityExtractor
)

from src.language_understanding.entity_dictionary import (
    ENTITY_DICTIONARY
)

from src.language_understanding.entity_normalizer import (
    normalize_entity,
    normalize_entity_type
)


class DictionaryEntityExtractor:

    def __init__(self):

        self.patterns = []

        for entity_type, aliases in (
            ENTITY_DICTIONARY.items()
        ):

            for alias, canonical in aliases.items():

                escaped_alias = re.escape(alias)

                escaped_alias = escaped_alias.replace(
                    r"\ ",
                    r"\s+"
                )

                pattern = re.compile(

                    r"(?<!\w)"
                    + escaped_alias
                    + r"(?!\w)",

                    flags=re.IGNORECASE
                )

                self.patterns.append(
                    (
                        pattern,
                        entity_type,
                        canonical
                    )
                )

    def extract(self, text):

        entities = []

        for pattern, entity_type, canonical in (
            self.patterns
        ):

            for match in pattern.finditer(text):

                entities.append({

                    "text": match.group(),

                    "type": entity_type,

                    "canonical": canonical,

                    "start": match.start(),

                    "end": match.end(),

                    "confidence": None,

                    "method": "dictionary"
                })

        return entities


def resolve_overlaps(entities):

    # Prefer longer spans.
    # For equal-length spans, prefer dictionary matches.

    ranked = sorted(

        entities,

        key=lambda entity: (

            -(entity["end"] - entity["start"]),

            entity["method"] != "dictionary",

            entity["start"]
        )
    )

    selected = []

    for candidate in ranked:

        overlaps = any(

            candidate["start"] < existing["end"]

            and

            candidate["end"] > existing["start"]

            for existing in selected
        )

        if not overlaps:
            selected.append(candidate)

    return sorted(
        selected,
        key=lambda entity: entity["start"]
    )


class HybridEntityExtractor:

    def __init__(self, use_transformer=True):

        self.dictionary = (
            DictionaryEntityExtractor()
        )

        self.transformer = (

            EntityExtractor()

            if use_transformer

            else None
        )

    def extract(self, text):

        if not isinstance(text, str):
            raise TypeError("Text must be a string.")

        if not text.strip():
            return []

        entities = self.dictionary.extract(text)

        if self.transformer is not None:

            transformer_entities = (
                self.transformer.extract(text)
            )

            entities.extend(
                transformer_entities
            )

        entities = resolve_overlaps(entities)

        for entity in entities:

            entity["type"] = (
                normalize_entity_type(
                    entity["type"]
                )
            )

            entity["canonical"] = (
                normalize_entity(
                    entity["text"],
                    entity["type"]
                )
            )

        return entities
