
import re
import unicodedata

from src.language_understanding.entity_dictionary import (
    ENTITY_DICTIONARY
)


TYPE_MAPPING = {

    "PER": "PERSON",

    "ORG": "ORGANIZATION",

    "LOC": "LOCATION",

    "MISC": "MISCELLANEOUS"
}


def normalize_entity_type(entity_type):

    return TYPE_MAPPING.get(
        entity_type,
        entity_type
    )


def normalize_surface(text):

    text = unicodedata.normalize(
        "NFKC",
        text
    )

    text = text.casefold().strip()

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text


def normalize_entity(text, entity_type):

    entity_type = normalize_entity_type(
        entity_type
    )

    normalized = normalize_surface(text)

    aliases = ENTITY_DICTIONARY.get(
        entity_type,
        {}
    )

    for alias, canonical in aliases.items():

        if normalize_surface(alias) == normalized:

            return canonical

    fallback = re.sub(
        r"[^\w]+",
        "_",
        normalized
    ).strip("_")

    return fallback
