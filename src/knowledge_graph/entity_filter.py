
import re

from src.language_understanding.entity_dictionary import (
    ENTITY_DICTIONARY
)


KNOWN_ENTITIES = {
    (entity_type, canonical)
    for entity_type, aliases in ENTITY_DICTIONARY.items()
    for canonical in aliases.values()
}


def is_valid_entity(entity):

    text = entity["text"].strip()

    entity_type = entity["type"]

    canonical = entity["canonical"]

    # Preserve known scientific entities.
    if (entity_type, canonical) in KNOWN_ENTITIES:
        return True

    # Reject empty entities.
    if not text or not canonical:
        return False

    # Reject single-character entities.
    if len(text) < 2:
        return False

    # Reject purely numerical entities.
    if not any(char.isalpha() for char in text):
        return False

    # Reject entities with no meaningful identifier.
    if not re.search(r"[a-zA-Z]", canonical):
        return False

    # Filter low-confidence transformer predictions.
    confidence = entity.get("confidence")

    if confidence is not None:

        if confidence < 0.85:
            return False

    return True


def filter_entities(entities):

    return [
        entity
        for entity in entities
        if is_valid_entity(entity)
    ]
