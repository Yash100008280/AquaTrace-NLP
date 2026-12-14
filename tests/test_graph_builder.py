
import pytest

from src.knowledge_graph.graph_builder import (
    GraphBuilder,
    create_entity_id
)

from src.knowledge_graph.graph_storage import (
    save_graph,
    load_graph
)


@pytest.fixture
def builder():

    return GraphBuilder(
        use_transformer=False
    )


def make_chunk(text, chunk_id="chunk_1"):

    return {

        "chunk_id": chunk_id,

        "document_id": "document_1",

        "source_path": "synthetic.pdf",

        "locator": "page 1",

        "text": text
    }


def test_entity_id():

    assert create_entity_id(

        "PARAMETER",

        "phosphorus"

    ) == "PARAMETER:phosphorus"


def test_automatic_graph_construction(builder):

    chunk = make_chunk(

        "Phosphorus promotes harmful algal blooms."
    )

    builder.add_chunk(chunk)

    assert builder.kg.statistics()["nodes"] == 2

    assert builder.kg.statistics()["edges"] == 1


def test_entity_merging(builder):

    builder.add_chunk(

        make_chunk(
            "NOAA monitors harmful algal blooms.",
            "chunk_1"
        )
    )

    builder.add_chunk(

        make_chunk(
            "NOAA monitors harmful algal blooms.",
            "chunk_2"
        )
    )

    entity = builder.kg.get_entity(
        "ORGANIZATION:noaa"
    )

    assert len(entity["mentions"]) == 2

    assert builder.kg.statistics()["nodes"] == 2

    assert builder.kg.statistics()["edges"] == 2


def test_duplicate_chunk(builder):

    chunk = make_chunk(

        "Phosphorus promotes harmful algal blooms."
    )

    builder.add_chunk(chunk)

    builder.add_chunk(chunk)

    assert builder.kg.statistics()["edges"] == 1

    entity = builder.kg.get_entity(
        "PARAMETER:phosphorus"
    )

    assert len(entity["mentions"]) == 1


def test_preserve_negation(builder):

    builder.add_chunk(

        make_chunk(

            "Phosphorus does not promote "
            "harmful algal blooms."
        )
    )

    relationships = builder.kg.get_relationships(
        "PARAMETER:phosphorus"
    )

    assert relationships[0]["negated"] is True


def test_preserve_source(builder):

    builder.add_chunk(

        make_chunk(
            "Phosphorus promotes harmful algal blooms."
        )
    )

    relationships = builder.kg.get_relationships(
        "PARAMETER:phosphorus"
    )

    assert relationships[0]["source"] == "synthetic.pdf"

    assert relationships[0]["chunk_id"] == "chunk_1"


def test_isolated_entity(builder):

    builder.add_chunk(

        make_chunk("Phosphorus and nitrogen.")
    )

    assert builder.kg.statistics()["nodes"] == 2

    assert builder.kg.statistics()["edges"] == 0


def test_graph_serialization(builder, tmp_path):

    builder.add_chunk(

        make_chunk(

            "Phosphorus promotes harmful algal blooms."
        )
    )

    path = tmp_path / "graph.json"

    save_graph(
        builder.kg,
        path
    )

    restored = load_graph(path)

    assert restored.statistics() == (
        builder.kg.statistics()
    )

    entity_id = "PARAMETER:phosphorus"

    assert restored.get_relationships(entity_id) == (
        builder.kg.get_relationships(entity_id)
    )

    assert restored.get_entity(entity_id) == (
        builder.kg.get_entity(entity_id)
    )
