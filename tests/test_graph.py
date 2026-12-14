
import pytest

from src.knowledge_graph.graph import (
    KnowledgeGraph
)


@pytest.fixture
def kg():

    graph = KnowledgeGraph()

    graph.add_entity("a", "PHENOMENON")

    graph.add_entity("b", "PARAMETER")

    graph.add_entity("c", "PHENOMENON")

    graph.add_relationship(
        "a", "INCREASES", "b",
        evidence="A increases B.",
        source="test_a"
    )

    graph.add_relationship(
        "b", "PROMOTES", "c",
        evidence="B promotes C.",
        source="test_b"
    )

    return graph


def test_add_entity(kg):

    assert kg.statistics()["nodes"] == 3


def test_add_relationship(kg):

    assert kg.statistics()["edges"] == 2


def test_get_entity(kg):

    assert kg.get_entity("b")[
        "entity_type"
    ] == "PARAMETER"


def test_shortest_path(kg):

    assert kg.shortest_path(
        "a", "c"
    ) == ["a", "b", "c"]


def test_directed_relationship(kg):

    assert kg.shortest_path(
        "c", "a"
    ) is None


def test_bfs_depth(kg):

    results = kg.bfs(
        "a",
        max_depth=1
    )

    assert [
        item["entity"]
        for item in results
    ] == ["a", "b"]


def test_parallel_edges(kg):

    kg.add_relationship(

        "a", "INCREASES", "b",

        evidence="Additional evidence.",

        source="test_c"
    )

    assert kg.statistics()["edges"] == 3

    assert len(
        kg.get_relationships("a")
    ) == 2


def test_missing_entity(kg):

    assert kg.get_entity("unknown") is None


def test_unknown_relationship_endpoint(kg):

    with pytest.raises(ValueError):

        kg.add_relationship(

            "a", "PROMOTES", "unknown",

            evidence="Example evidence.",

            source="test"
        )


def test_cycle(kg):

    kg.add_relationship(

        "c", "RELATED_TO", "a",

        evidence="Example cyclic relationship.",

        source="test_cycle"
    )

    results = kg.bfs(
        "a",
        max_depth=10
    )

    assert len(results) == 3


def test_missing_evidence(kg):

    with pytest.raises(ValueError):

        kg.add_relationship(

            "a", "PROMOTES", "b",

            evidence="",

            source="test"
        )


def test_conflicting_entity_type(kg):

    with pytest.raises(ValueError):

        kg.add_entity(
            "b",
            "LOCATION"
        )
