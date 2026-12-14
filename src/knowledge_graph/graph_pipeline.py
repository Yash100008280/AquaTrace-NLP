
import json
import time
import argparse

from pathlib import Path
from collections import Counter

from src.knowledge_graph.graph_builder import (
    GraphBuilder
)

from src.knowledge_graph.graph_storage import (
    save_graph
)


ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (

    ROOT

    / "data"

    / "processed"

    / "chunks.jsonl"
)

OUTPUT_FILE = (

    ROOT

    / "data"

    / "processed"

    / "knowledge_graph.json"
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--transformer",

        action="store_true",

        help="Enable transformer NER."
    )

    args = parser.parse_args()

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Missing chunks: {INPUT_FILE}"
        )

    builder = GraphBuilder(

        use_transformer=args.transformer
    )

    processed_chunks = 0

    entity_mentions = 0

    relationships_added = 0

    start = time.perf_counter()

    print("\nBuilding AquaTrace knowledge graph...")

    print(

        "NER mode:",

        "Hybrid"
        if args.transformer
        else "Dictionary"
    )

    with INPUT_FILE.open(

        "r",

        encoding="utf-8"

    ) as file:

        for line in file:

            if not line.strip():
                continue

            chunk = json.loads(line)

            result = builder.add_chunk(
                chunk
            )

            processed_chunks += 1

            entity_mentions += result[
                "entity_mentions"
            ]

            relationships_added += result[
                "relationships_added"
            ]

            if processed_chunks % 100 == 0:

                print(

                    f"Processed "
                    f"{processed_chunks} chunks"
                )

    save_graph(

        builder.kg,

        OUTPUT_FILE
    )

    elapsed = time.perf_counter() - start

    graph = builder.kg.graph

    entity_types = Counter(

        data["entity_type"]

        for _, data in graph.nodes(
            data=True
        )
    )

    predicates = Counter(

        data["predicate"]

        for _, _, data in graph.edges(
            data=True
        )
    )

    print("\nGRAPH CONSTRUCTION SUMMARY")

    print("=" * 50)

    print(
        "Processed chunks:",
        processed_chunks
    )

    print(
        "Entity mentions:",
        entity_mentions
    )

    print(
        "Unique nodes:",
        graph.number_of_nodes()
    )

    print(
        "Relationships:",
        graph.number_of_edges()
    )

    print(
        "New relationships added:",
        relationships_added
    )

    print(
        "Construction time:",
        round(elapsed, 3),
        "seconds"
    )

    print("\nENTITY TYPES")

    for name, count in entity_types.most_common():

        print(f"{name}: {count}")

    print("\nRELATIONSHIP TYPES")

    for name, count in predicates.most_common():

        print(f"{name}: {count}")

    print("\nGraph saved to:")

    print(OUTPUT_FILE)

    print(

        "File size:",

        round(
            OUTPUT_FILE.stat().st_size / 1024,
            2
        ),

        "KB"
    )


if __name__ == "__main__":

    main()
