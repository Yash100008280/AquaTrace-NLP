
import pytest

from src.knowledge_graph.graph import (
    KnowledgeGraph
)

from src.knowledge_graph.graph_retriever import (
    GraphRetriever
)


@pytest.fixture
def retriever():

    kg = KnowledgeGraph()

    kg.add_entity(
        "PHENOMENON:agricultural_runoff",
        "PHENOMENON"
    )

    kg.add_entity(
        "PARAMETER:phosphorus",
        "PARAMETER"
    )

    kg.add_entity(
        "PHENOMENON:harmful_algal_bloom",
        "PHENOMENON"
    )

    kg.add_relationship(

        "PHENOMENON:agricultural_runoff",

        "INCREASES",

        "PARAMETER:phosphorus",

        evidence="Agricultural runoff increases phosphorus.",

        source="document_a.pdf",

        chunk_id="chunk_a",

        negated=False
    )

    kg.add_relationship(

        "PARAMETER:phosphorus",

        "PROMOTES",

        "PHENOMENON:harmful_algal_bloom",

        evidence="Phosphorus promotes harmful algal blooms.",

        source="document_b.pdf",

        chunk_id="chunk_b",

        negated=False
    )

    chunks = [

        {

            "chunk_id": "chunk_a",

            "text": "Agricultural runoff increases phosphorus.",

            "source_path": "document_a.pdf",

            "locator": "page 1"
        },

        {

            "chunk_id": "chunk_b",

            "text": "Phosphorus promotes harmful algal blooms.",

            "source_path": "document_b.pdf",

            "locator": "page 2"
        }
    ]

    return GraphRetriever(

        kg=kg,

        chunks=chunks,

        use_transformer=False
    )


def test_entity_linking(retriever):

    assert retriever.link_query_entities(
        "Phosphorus"
    ) == ["PARAMETER:phosphorus"]


def test_unknown_entity(retriever):

    assert retriever.search(
        "Quantum computing"
    ) == []


def test_empty_query(retriever):

    assert retriever.search("") == []


def test_graph_retrieval(retriever):

    results = retriever.search(
        "Phosphorus"
    )

    assert len(results) == 2


def test_incoming_relationship(retriever):

    results = retriever.search(
        "Harmful algal blooms",
        max_depth=1
    )

    assert len(results) == 1

    assert results[0]["chunk_id"] == "chunk_b"


def test_multi_hop_retrieval(retriever):

    results = retriever.search(
        "Agricultural runoff",
        max_depth=2
    )

    assert len(results) == 2


def test_depth_limit(retriever):

    results = retriever.search(
        "Agricultural runoff",
        max_depth=1
    )

    assert len(results) == 1


def test_ranking_score():

    score = GraphRetriever.calculate_score(

        matched_entities=1,

        total_entities=2,

        distance=1
    )

    assert score == pytest.approx(0.5)


def test_top_k(retriever):

    results = retriever.search(
        "Phosphorus",
        top_k=1
    )

    assert len(results) == 1


def test_source_provenance(retriever):

    results = retriever.search(
        "Phosphorus"
    )

    assert results[0]["source_path"]

    assert results[0]["relationships"][0]["evidence"]


def test_no_duplicate_chunks(retriever):

    results = retriever.search(
        "Phosphorus and harmful algal blooms"
    )

    ids = [
        result["chunk_id"]
        for result in results
    ]

    assert len(ids) == len(set(ids))


def test_invalid_depth(retriever):

    with pytest.raises(ValueError):

        retriever.search(
            "Phosphorus",
            max_depth=-1
        )
