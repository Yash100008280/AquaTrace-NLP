
import json
from pathlib import Path

import networkx as nx

from src.knowledge_graph.graph import KnowledgeGraph


def save_graph(kg, output_path):

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    data = nx.node_link_data(
        kg.graph,
        source="_source_node",
        target="_target_node",
        edges="edges"
    )

    temporary_path = output_path.with_suffix(
        ".json.tmp"
    )

    with temporary_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False
        )

    temporary_path.replace(output_path)


def load_graph(input_path):

    input_path = Path(input_path)

    if not input_path.exists():

        raise FileNotFoundError(
            f"Graph not found: {input_path}"
        )

    with input_path.open(
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    graph = nx.node_link_graph(
        data,
        source="_source_node",
        target="_target_node",
        edges="edges"
    )

    if not isinstance(graph, nx.MultiDiGraph):

        raise ValueError(
            "Expected a directed multigraph."
        )

    kg = KnowledgeGraph()

    kg.graph = graph

    return kg
