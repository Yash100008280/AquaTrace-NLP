
import json

from pathlib import Path

from src.knowledge_graph.graph_builder import (
    create_entity_id
)

from src.knowledge_graph.graph_storage import (
    load_graph,
    save_graph
)


ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data" / "processed"

GRAPH_FILE = DATA / "knowledge_graph.json"

FACTS_FILE = DATA / "facts.jsonl"

OUTPUT_FILE = DATA / "knowledge_graph_enriched.json"


def ensure_entity(kg, entity_type, canonical):

    entity_id = create_entity_id(
        entity_type,
        canonical
    )

    if entity_id not in kg.graph:

        kg.add_entity(
            entity_id,
            entity_type,
            canonical=canonical,
            aliases=[],
            mentions=[]
        )

    return entity_id


def add_measurement(kg, fact):

    if fact.get("claim_type") != "measurement_candidate":
        return False

    measurement_id = (
        f"MEASUREMENT:{fact['fact_id']}"
    )

    if measurement_id in kg.graph:
        return False

    parameter_id = ensure_entity(
        kg,
        "PARAMETER",
        fact["parameter"]
    )

    kg.add_entity(

        measurement_id,

        "MEASUREMENT",

        canonical=fact["fact_id"],

        aliases=[],

        mentions=[],

        value=fact["normalized_value"],

        upper_value=fact.get(
            "normalized_upper_value"
        ),

        unit=fact["normalized_unit"],

        operator=fact["operator"],

        original_value=fact["value"],

        original_unit=fact["unit"],

        location_status=fact.get(
            "location_status"
        ),

        date_status=fact.get(
            "date_status"
        ),

        claim_type=fact.get(
            "claim_type"
        ),

        verification_status="unverified",

        source_path=fact["source_path"],

        chunk_id=fact["chunk_id"],

        locator=fact["locator"],

        evidence=fact["sentence"]
    )

    metadata = {

        "evidence": fact["sentence"],

        "source": fact["source_path"],

        "chunk_id": fact["chunk_id"],

        "locator": fact["locator"],

        "method": "scientific_regex",

        "negated": None,

        "modality": "unverified"
    }

    kg.add_relationship(

        measurement_id,

        "MEASURES",

        parameter_id,

        **metadata
    )

    # Only link unambiguous location candidates.
    if (
        fact.get("location")
        and fact.get("location_status")
        == "single_candidate"
    ):

        location_id = ensure_entity(

            kg,

            "LOCATION",

            fact["location"]
        )

        kg.add_relationship(

            measurement_id,

            "AT_LOCATION",

            location_id,

            **metadata
        )

    # Preserve the precision of temporal information.
    if (
        fact.get("date")
        and fact.get("date_status")
        == "single_candidate"
    ):

        date_key = (
            f"{fact['date_precision']}:"
            f"{fact['date']}"
        )

        date_id = ensure_entity(

            kg,

            "DATE",

            date_key
        )

        kg.add_relationship(

            measurement_id,

            "AT_DATE",

            date_id,

            **metadata
        )

    return True


def main():

    kg = load_graph(GRAPH_FILE)

    print("Before enrichment:")

    print(kg.statistics())

    added = 0

    with FACTS_FILE.open(
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:

            if not line.strip():
                continue

            fact = json.loads(line)

            if add_measurement(kg, fact):
                added += 1

    save_graph(kg, OUTPUT_FILE)

    print("\nAfter enrichment:")

    print(kg.statistics())

    print("\nMeasurement nodes added:", added)

    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":

    main()
