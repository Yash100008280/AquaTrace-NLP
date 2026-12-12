
from src.language_understanding.entity_extractor import (
    HybridEntityExtractor,
    DictionaryEntityExtractor
)

from src.language_understanding.entity_normalizer import (
    normalize_entity,
    normalize_entity_type
)


def test_location_extraction():

    extractor = DictionaryEntityExtractor()

    entities = extractor.extract(
        "Lake Erie is a freshwater lake."
    )

    assert any(

        entity["canonical"] == "lake_erie"

        for entity in entities
    )


def test_parameter_extraction():

    extractor = DictionaryEntityExtractor()

    entities = extractor.extract(
        "Dissolved oxygen was measured."
    )

    assert any(

        entity["canonical"] == "dissolved_oxygen"

        for entity in entities
    )


def test_organization_normalization():

    assert normalize_entity(
        "Environmental Protection Agency",
        "ORG"
    ) == "epa"


def test_chlorophyll_normalization():

    assert normalize_entity(
        "Chlorophyll-a",
        "PARAMETER"
    ) == normalize_entity(
        "chlorophyll a",
        "PARAMETER"
    )


def test_entity_type_mapping():

    assert normalize_entity_type(
        "LOC"
    ) == "LOCATION"


def test_longest_entity_preferred():

    extractor = HybridEntityExtractor(
        use_transformer=False
    )

    entities = extractor.extract(
        "Total phosphorus increased."
    )

    assert len(entities) == 1

    assert (
        entities[0]["canonical"]
        == "total_phosphorus"
    )


def test_character_offsets():

    extractor = HybridEntityExtractor(
        use_transformer=False
    )

    text = "NOAA monitors Lake Erie."

    entities = extractor.extract(text)

    for entity in entities:

        assert text[
            entity["start"]:entity["end"]
        ] == entity["text"]


def test_empty_text():

    extractor = HybridEntityExtractor(
        use_transformer=False
    )

    assert extractor.extract("") == []


def test_word_boundary():

    extractor = DictionaryEntityExtractor()

    entities = extractor.extract(
        "The habitat was restored."
    )

    assert not any(

        entity["canonical"]
        == "harmful_algal_bloom"

        for entity in entities
    )


def test_preserve_parameter_distinction():

    assert normalize_entity(
        "total phosphorus",
        "PARAMETER"
    ) != normalize_entity(
        "phosphorus",
        "PARAMETER"
    )
