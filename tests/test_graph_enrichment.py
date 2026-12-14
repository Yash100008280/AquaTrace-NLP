
from src.knowledge_graph.graph import (
    KnowledgeGraph
)

from src.knowledge_graph.entity_filter import (
    is_valid_entity
)

from src.knowledge_graph.relationship_validator import (
    validate_relationship
)

from src.knowledge_graph.graph_enrichment import (
    add_measurement
)


def make_fact():

    return {

        "fact_id": "test_fact_1",

        "parameter": "total_phosphorus",

        "value": 50,

        "unit": "µg/L",

        "normalized_value": 0.05,

        "normalized_unit": "mg/L",

        "operator": "=",

        "location": "lake_erie",

        "location_status": "single_candidate",

        "date": "2025-07",

        "date_precision": "month",

        "date_status": "single_candidate",

        "claim_type": "measurement_candidate",

        "source_path": "synthetic.pdf",

        "chunk_id": "chunk_1",

        "locator": "page 1",

        "sentence": (
            "Total phosphorus was 50 µg/L "
            "in Lake Erie in July 2025."
        )
    }


def test_reject_single_character():

    entity = {

        "text": "B",

        "canonical": "b",

        "type": "ORGANIZATION",

        "confidence": 0.99
    }

    assert not is_valid_entity(entity)


def test_preserve_dictionary_entity():

    entity = {

        "text": "pH",

        "canonical": "ph",

        "type": "PARAMETER",

        "confidence": None
    }

    assert is_valid_entity(entity)


def test_reject_low_confidence():

    entity = {

        "text": "Unknown organization",

        "canonical": "unknown_organization",

        "type": "ORGANIZATION",

        "confidence": 0.40
    }

    assert not is_valid_entity(entity)


def test_invalid_relationship():

    relation = {

        "subject_type": "LOCATION",

        "predicate": "PRODUCES",

        "object_type": "PARAMETER"
    }

    assert not validate_relationship(relation)


def test_valid_relationship():

    relation = {

        "subject_type": "PARAMETER",

        "predicate": "PROMOTES",

        "object_type": "PHENOMENON"
    }

    assert validate_relationship(relation)


def test_measurement_creation():

    kg = KnowledgeGraph()

    assert add_measurement(
        kg,
        make_fact()
    )

    assert kg.statistics()["nodes"] == 4

    assert kg.statistics()["edges"] == 3


def test_normalized_value():

    kg = KnowledgeGraph()

    add_measurement(kg, make_fact())

    node = kg.get_entity(
        "MEASUREMENT:test_fact_1"
    )

    assert node["value"] == 0.05

    assert node["unit"] == "mg/L"


def test_duplicate_measurement():

    kg = KnowledgeGraph()

    add_measurement(kg, make_fact())

    assert not add_measurement(
        kg,
        make_fact()
    )

    assert kg.statistics()["edges"] == 3


def test_ambiguous_location():

    kg = KnowledgeGraph()

    fact = make_fact()

    fact["location"] = None

    fact["location_status"] = "ambiguous"

    add_measurement(kg, fact)

    assert (
        "LOCATION:lake_erie"
        not in kg.graph
    )

    assert kg.statistics()["edges"] == 2


def test_unverified_measurement():

    kg = KnowledgeGraph()

    add_measurement(kg, make_fact())

    node = kg.get_entity(
        "MEASUREMENT:test_fact_1"
    )

    assert (
        node["verification_status"]
        == "unverified"
    )
