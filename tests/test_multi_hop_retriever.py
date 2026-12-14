
import pytest

from src.reasoning.multi_hop_retriever import (
    MultiHopRetriever
)


class FakeRetriever:

    def __init__(self, empty=False):

        self.empty = empty

        self.calls = []

    def search(self, query, **kwargs):

        self.calls.append(query)

        results = [] if self.empty else [

            {
                "chunk_id": "C001",

                "text": "Example scientific evidence.",

                "source_path": "example.pdf",

                "score": 0.8
            }
        ]

        return {

            "textual_results": results,

            "structured_response": None,

            "errors": []
        }


@pytest.fixture
def retriever():

    return MultiHopRetriever(

        retriever=FakeRetriever()
    )


def test_direct_query(retriever):

    result = retriever.search(
        "What is microcystin?"
    )

    assert result["total_steps"] == 1


def test_causal_query(retriever):

    result = retriever.search(
        "How does agricultural runoff "
        "lead to oxygen depletion?"
    )

    assert result["total_steps"] == 3


def test_all_steps_executed(retriever):

    retriever.search(
        "How does agricultural runoff "
        "lead to oxygen depletion?"
    )

    assert len(
        retriever.retriever.calls
    ) == 3


def test_evidence_deduplication(retriever):

    result = retriever.search(
        "How does agricultural runoff "
        "lead to oxygen depletion?"
    )

    assert result["total_retrieved"] == 3

    assert result["unique_evidence_count"] == 1

    assert result["duplicate_count"] == 2


def test_supporting_steps(retriever):

    result = retriever.search(
        "How does agricultural runoff "
        "lead to oxygen depletion?"
    )

    assert result["evidence"][0][
        "supporting_steps"
    ] == ["S1", "S2", "S3"]


def test_candidate_coverage(retriever):

    result = retriever.search(
        "What is microcystin?"
    )

    assert result["candidate_coverage"] == 1.0


def test_missing_evidence():

    retriever = MultiHopRetriever(

        retriever=FakeRetriever(empty=True)
    )

    result = retriever.search(
        "What is microcystin?"
    )

    assert result["candidate_coverage"] == 0.0

    assert result["missing_steps"] == ["S1"]


def test_unresolved_dependencies():

    retriever = MultiHopRetriever(

        retriever=FakeRetriever(empty=True)
    )

    result = retriever.search(
        "How does agricultural runoff "
        "lead to oxygen depletion?"
    )

    assert result["step_results"][1][
        "unresolved_dependencies"
    ] == ["S1"]


def test_temporal_constraints(retriever):

    result = retriever.search(
        "Compare phosphorus measurements "
        "in 2022 and 2023."
    )

    first = result["step_results"][0][
        "executed_query"
    ]

    second = result["step_results"][1][
        "executed_query"
    ]

    assert "2022" in first

    assert "2023" not in first

    assert "2023" in second

    assert "2022" not in second


def test_location_propagation(retriever):

    result = retriever.search(
        "How does agricultural runoff "
        "lead to oxygen depletion in Lake Erie?"
    )

    for step in result["step_results"]:

        assert "lake erie" in step[
            "executed_query"
        ].casefold()


def test_verification_status(retriever):

    result = retriever.search(
        "What is microcystin?"
    )

    assert result[
        "verification_status"
    ] == "unverified"


def test_invalid_top_k(retriever):

    with pytest.raises(ValueError):

        retriever.search(
            "What is microcystin?",
            top_k_per_hop=0
        )
