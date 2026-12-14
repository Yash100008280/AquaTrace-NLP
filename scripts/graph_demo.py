
import json

from src.knowledge_graph.graph import (
    KnowledgeGraph
)


def main():

    kg = KnowledgeGraph()

    kg.add_entity(
        "agricultural_runoff",
        "PHENOMENON"
    )

    kg.add_entity(
        "phosphorus",
        "PARAMETER"
    )

    kg.add_entity(
        "harmful_algal_bloom",
        "PHENOMENON"
    )

    kg.add_entity(
        "microcystin",
        "PARAMETER"
    )

    kg.add_relationship(

        "agricultural_runoff",

        "INCREASES_LOADING_OF",

        "phosphorus",

        evidence=(
            "Agricultural runoff increases "
            "phosphorus loading."
        ),

        source="synthetic_document_a"
    )

    kg.add_relationship(

        "phosphorus",

        "PROMOTES",

        "harmful_algal_bloom",

        evidence=(
            "Excess phosphorus promotes "
            "harmful algal blooms."
        ),

        source="synthetic_document_b"
    )

    kg.add_relationship(

        "harmful_algal_bloom",

        "CAN_PRODUCE",

        "microcystin",

        evidence=(
            "Harmful algal blooms can "
            "produce microcystin."
        ),

        source="synthetic_document_c"
    )

    print("\nGRAPH STATISTICS")

    print(
        json.dumps(
            kg.statistics(),
            indent=4
        )
    )

    print("\nPHOSPHORUS RELATIONSHIPS")

    print(
        json.dumps(
            kg.get_relationships("phosphorus"),
            indent=4
        )
    )

    print("\nBREADTH-FIRST SEARCH")

    print(
        json.dumps(

            kg.bfs(
                "agricultural_runoff",
                max_depth=3
            ),

            indent=4
        )
    )

    print("\nSHORTEST PATH")

    path = kg.shortest_path(

        "agricultural_runoff",

        "microcystin"
    )

    if path:

        print(" -> ".join(path))

    else:

        print("No path found.")


if __name__ == "__main__":

    main()
