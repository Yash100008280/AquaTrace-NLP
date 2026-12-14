
import argparse

from pathlib import Path

from src.knowledge_graph.graph_storage import (
    load_graph
)

from src.knowledge_graph.graph_visualizer import (
    visualize_graph
)


ROOT = Path(__file__).resolve().parents[1]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--max-nodes",
        type=int,
        default=150
    )

    parser.add_argument(
        "--include-isolates",
        action="store_true"
    )

    args = parser.parse_args()

    kg = load_graph(

        ROOT

        / "data"

        / "processed"

        / "knowledge_graph_enriched.json"
    )

    result = visualize_graph(

        kg,

        ROOT / "outputs" / "knowledge_graph.html",

        max_nodes=args.max_nodes,

        include_isolates=args.include_isolates
    )

    print("\nVisualization generated")

    for key, value in result.items():

        print(f"{key}: {value}")


if __name__ == "__main__":

    main()
