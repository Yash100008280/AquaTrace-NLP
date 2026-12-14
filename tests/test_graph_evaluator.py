
import pytest

from src.knowledge_graph.graph import (
    KnowledgeGraph
)

from src.knowledge_graph.graph_evaluator import (
    evaluate_graph,
    export_relationship_review
)


@pytest.fixture
def kg():

    graph = KnowledgeGraph()

    graph.add_entity("a", "PARAMETER")

    graph.add_entity("b", "PHENOMENON")

    graph.add_entity("c", "LOCATION")

    graph.add_relationship(

        "a",

        "PROMOTES",

        "b",

        evidence="Synthetic evidence.",

        source="test.pdf",

        chunk_id="chunk_1"
    )

    return graph


def test_node_count(kg):

    assert evaluate_graph(kg)["nodes"] == 3


def test_edge_count(kg):

    assert evaluate_graph(kg)["edges"] == 1


def test_isolated_nodes(kg):

    assert evaluate_graph(kg)["isolated_nodes"] == 1


def test_components(kg):

    assert evaluate_graph(kg)["weak_components"] == 2


def test_density(kg):

    assert evaluate_graph(kg)["density"] == (
        pytest.approx(1 / 6)
    )


def test_average_degree(kg):

    assert evaluate_graph(kg)["average_degree"] == (
        pytest.approx(2 / 3)
    )


def test_provenance(kg):

    assert evaluate_graph(kg)[
        "edges_missing_provenance"
    ] == 0


def test_empty_graph():

    metrics = evaluate_graph(
        KnowledgeGraph()
    )

    assert metrics["nodes"] == 0

    assert metrics["average_degree"] == 0


def test_review_export(kg, tmp_path):

    path = tmp_path / "review.csv"

    count = export_relationship_review(
        kg,
        path
    )

    assert count == 1

    assert path.exists()


def test_preserve_annotations(kg, tmp_path):

    path = tmp_path / "review.csv"

    export_relationship_review(
        kg,
        path
    )

    with pytest.raises(FileExistsError):

        export_relationship_review(
            kg,
            path
        )
