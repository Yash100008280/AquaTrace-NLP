
import json

from pathlib import Path

import networkx as nx

from src.knowledge_graph.graph_storage import (
    load_graph
)


ROOT = Path(__file__).resolve().parents[1]

GRAPH_FILE = (

    ROOT

    / "data"

    / "processed"

    / "knowledge_graph.json"
)


def main():

    kg = load_graph(GRAPH_FILE)

    graph = kg.graph

    print("\nGRAPH STATISTICS")

    print(

        json.dumps(

            kg.statistics(),

            indent=4
        )
    )

    print("\nWEAKLY CONNECTED COMPONENTS")

    print(

        nx.number_weakly_connected_components(
            graph
        )
    )

    print("\nISOLATED ENTITIES")

    print(
        nx.number_of_isolates(graph)
    )

    print("\nTOP 10 ENTITIES BY DEGREE")

    ranked = sorted(

        graph.degree(),

        key=lambda item: item[1],

        reverse=True
    )

    for entity, degree in ranked[:10]:

        print(

            f"{entity}: "

            f"degree={degree}, "

            f"in={graph.in_degree(entity)}, "

            f"out={graph.out_degree(entity)}"
        )

    print("\nSAMPLE RELATIONSHIPS")

    for index, (subject, object_id, data) in enumerate(

        graph.edges(data=True)
    ):

        if index >= 10:
            break

        print(

            f"\n{subject}"

            f" --{data['predicate']}--> "

            f"{object_id}"
        )

        print(
            "Negated:",
            data["negated"]
        )

        print(
            "Modality:",
            data["modality"]
        )

        print(
            "Source:",
            data["source"]
        )

        print(
            "Evidence:",
            data["evidence"]
        )

    print("\nENTITY SEARCH")

    print("Example: PARAMETER:phosphorus")

    while True:

        entity_id = input(
            "\nEnter entity ID: "
        ).strip()

        if entity_id.lower() == "exit":
            break

        entity = kg.get_entity(
            entity_id
        )

        if entity is None:

            print("Entity not found.")

            continue

        print("\nENTITY INFORMATION")

        print(
            "Type:",
            entity["entity_type"]
        )

        print(
            "Aliases:",
            entity["aliases"]
        )

        print(
            "Mentions:",
            len(entity["mentions"])
        )

        print("\nOUTGOING RELATIONSHIPS")

        print(

            json.dumps(

                kg.get_relationships(entity_id),

                indent=4,

                ensure_ascii=False
            )
        )


if __name__ == "__main__":

    main()
