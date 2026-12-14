
import csv
import json
import random

from pathlib import Path
from collections import Counter

import networkx as nx

from src.knowledge_graph.graph_storage import (
    load_graph
)


ROOT = Path(__file__).resolve().parents[2]

OUTPUT = (
    ROOT / "evaluation" / "knowledge_graph"
)


def evaluate_graph(kg):

    graph = kg.graph

    nodes = graph.number_of_nodes()

    edges = graph.number_of_edges()

    isolates = nx.number_of_isolates(
        graph
    )

    components = list(
        nx.weakly_connected_components(
            graph
        )
    )

    entity_types = Counter(

        data.get("entity_type", "UNKNOWN")

        for _, data in graph.nodes(
            data=True
        )
    )

    predicates = Counter(

        data.get("predicate", "UNKNOWN")

        for _, _, data in graph.edges(
            data=True
        )
    )

    missing_provenance = sum(

        1

        for _, _, data in graph.edges(
            data=True
        )

        if not data.get("source")
        or not data.get("evidence")
        or not data.get("chunk_id")
    )

    return {

        "nodes": nodes,

        "edges": edges,

        "density": nx.density(graph),

        "average_degree": (
            2 * edges / nodes
            if nodes else 0
        ),

        "isolated_nodes": isolates,

        "isolated_ratio": (
            isolates / nodes
            if nodes else 0
        ),

        "weak_components": len(components),

        "largest_component": max(

            (len(c) for c in components),

            default=0
        ),

        "entity_types": dict(entity_types),

        "relationship_types": dict(predicates),

        "edges_missing_provenance": (
            missing_provenance
        ),

        "self_loops": nx.number_of_selfloops(
            graph
        )
    }


def export_relationship_review(
    kg,
    output_path,
    sample_size=50,
    seed=42
):

    if sample_size <= 0:
        raise ValueError(
            "sample_size must be positive."
        )

    edges = list(

        kg.graph.edges(
            keys=True,
            data=True
        )
    )

    # Reproducible random sampling.
    rng = random.Random(seed)

    sample = rng.sample(

        edges,

        min(sample_size, len(edges))
    )

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Avoid overwriting completed annotations.
    if output_path.exists():

        raise FileExistsError(
            f"Review file already exists: {output_path}"
        )

    fields = [

        "subject",

        "predicate",

        "object",

        "edge_key",

        "source",

        "chunk_id",

        "evidence",

        "negated",

        "modality",

        "correct",

        "error_type",

        "notes"
    ]

    with output_path.open(

        "w",

        newline="",

        encoding="utf-8-sig"

    ) as file:

        writer = csv.DictWriter(

            file,

            fieldnames=fields
        )

        writer.writeheader()

        for subject, object_id, key, data in sample:

            writer.writerow({

                "subject": subject,

                "predicate": data.get("predicate"),

                "object": object_id,

                "edge_key": key,

                "source": data.get("source"),

                "chunk_id": data.get("chunk_id"),

                "evidence": data.get("evidence"),

                "negated": data.get("negated"),

                "modality": data.get("modality"),

                "correct": "",

                "error_type": "",

                "notes": ""
            })

    return len(sample)


def main():

    kg = load_graph(

        ROOT

        / "data"

        / "processed"

        / "knowledge_graph_enriched.json"
    )

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    metrics = evaluate_graph(kg)

    print(
        json.dumps(metrics, indent=4)
    )

    with (OUTPUT / "graph_metrics.json").open(

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            metrics,

            file,

            indent=4
        )

    try:

        count = export_relationship_review(

            kg,

            OUTPUT / "relationship_review.csv"
        )

        print(
            f"\nExported {count} relationships for review."
        )

    except FileExistsError as error:

        print(error)


if __name__ == "__main__":

    main()
