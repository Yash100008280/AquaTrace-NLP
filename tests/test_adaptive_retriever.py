
import pytest

from src.retrieval.adaptive_retriever import (
    AdaptiveRetriever
)

from src.retrieval.routing_policy import (
    RetrievalRouter
)


class FakeRetriever:

    def __init__(self, results=None):

        self.results = (
            results
            if results is not None
            else [
                {
                    "chunk_id": "chunk_1",
                    "text": "Synthetic evidence",
                    "score": 0.8,
                    "source_path": "test.pdf",
                    "locator": "page 1"
                }
            ]
        )

    def search(self, query, top_k=5):

        return self.results[:top_k]


@pytest.fixture
def retriever():

    return AdaptiveRetriever(

        engine_factories={

            "bm25": FakeRetriever,

            "semantic": FakeRetriever,

            "graph": FakeRetriever
        }
    )


def test_exact_routing(retriever):

    result = retriever.search(
        "Microcystin"
    )

    assert result["selected_engines"] == [
        "bm25"
    ]


def test_semantic_routing(retriever):

    result = retriever.search(
        "Explain why lakes turn green"
    )

    assert result["selected_engines"] == [
        "semantic"
    ]


def test_relationship_routing(retriever):

    result = retriever.search(
        "How does phosphorus affect HABs?"
    )

    assert set(result["selected_engines"]) == {
        "semantic",
        "graph"
    }


def test_temporal_routing(retriever):

    result = retriever.search(
        "Phosphorus in Lake Erie in 2023"
    )

    assert set(result["selected_engines"]) == {
        "bm25",
        "semantic",
        "graph"
    }


def test_lazy_loading(retriever):

    assert retriever.engines == {}

    retriever.search("Microcystin")

    assert list(retriever.engines) == [
        "bm25"
    ]


def test_engine_reuse(retriever):

    first = retriever.get_engine("bm25")

    second = retriever.get_engine("bm25")

    assert first is second


def test_all_mode(retriever):

    result = retriever.search(

        "Microcystin",

        mode="all"
    )

    assert len(result["executions"]) == 3


def test_manual_mode(retriever):

    result = retriever.search(

        "Microcystin",

        mode="graph"
    )

    assert result["selected_engines"] == [
        "graph"
    ]


def test_fallback():

    retriever = AdaptiveRetriever(

        engine_factories={

            "bm25": lambda: FakeRetriever([]),

            "semantic": FakeRetriever,

            "graph": FakeRetriever
        }
    )

    result = retriever.search(
        "Microcystin"
    )

    assert result["fallback_used"]

    assert "semantic" in result["executions"]


def test_engine_failure():

    def broken_engine():

        raise RuntimeError(
            "Engine unavailable"
        )

    retriever = AdaptiveRetriever(

        engine_factories={

            "bm25": broken_engine,

            "semantic": FakeRetriever,

            "graph": FakeRetriever
        }
    )

    result = retriever.search(
        "Microcystin"
    )

    assert "bm25" in result["errors"]

    assert result["fallback_used"]

    assert "semantic" in result["executions"]


def test_invalid_mode(retriever):

    with pytest.raises(ValueError):

        retriever.search(
            "Phosphorus",
            mode="invalid"
        )


def test_invalid_top_k(retriever):

    with pytest.raises(ValueError):

        retriever.search(
            "Phosphorus",
            top_k=0
        )


def test_result_metadata(retriever):

    response = retriever.search(
        "Microcystin"
    )

    result = response["executions"][
        "bm25"
    ]["results"][0]

    assert result["retrieval_method"] == "bm25"

    assert result["retrieval_rank"] == 1


def test_no_duplicate_engines():

    router = RetrievalRouter()

    result = router.route({

        "primary_intent": "TEMPORAL",

        "intents": ["EXACT", "TEMPORAL"],

        "requires_graph": True,

        "requires_temporal_filter": True
    })

    engines = result["engines"]

    assert len(engines) == len(set(engines))
