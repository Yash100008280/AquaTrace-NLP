
import pytest

from src.reasoning.evidence_scorer import (
    EvidenceScorer
)

from src.reasoning.evidence_aggregator import (
    EvidenceAggregator
)


def document(chunk_id, source):

    return {

        "chunk_id": chunk_id,

        "source_path": source,

        "locator": {"page": 1},

        "text": "Example scientific evidence.",

        "retrieval_methods": [
            "bm25",
            "semantic"
        ]
    }


@pytest.fixture
def investigation():

    return {

        "query": "Example investigation",

        "step_results": [

            {
                "step_id": "S1",

                "textual_results": [

                    document("D1", "epa.pdf"),

                    document("D2", "epa.pdf")
                ]
            },

            {
                "step_id": "S2",

                "textual_results": [

                    document("D1", "epa.pdf"),

                    document("D3", "noaa.html")
                ]
            },

            {
                "step_id": "S3",

                "textual_results": [

                    document("D4", "usgs.pdf")
                ]
            }
        ]
    }


def test_relevance_score():

    assert EvidenceScorer.relevance_score(
        [2, 4]
    ) == 0.5


def test_empty_ranks():

    assert EvidenceScorer.relevance_score(
        []
    ) == 0.0


def test_coverage_score():

    assert EvidenceScorer.coverage_score(
        ["S1", "S2"], 3
    ) == pytest.approx(2 / 3)


def test_duplicate_steps():

    assert EvidenceScorer.coverage_score(
        ["S1", "S1"], 2
    ) == 0.5


def test_method_agreement():

    scorer = EvidenceScorer()

    assert scorer.agreement_score(

        ["bm25", "semantic"]

    ) == pytest.approx(2 / 3)


def test_reranker_excluded():

    scorer = EvidenceScorer()

    assert scorer.agreement_score(

        ["cross_encoder"]

    ) == 0.0


def test_provenance():

    assert EvidenceScorer.provenance_score(

        document("D1", "epa.pdf")

    ) == 1.0


def test_missing_provenance():

    assert EvidenceScorer.provenance_score(
        {}
    ) == 0.0


def test_invalid_weights():

    with pytest.raises(ValueError):

        EvidenceScorer(
            weights={"relevance": 1.0}
        )


def test_deduplication(investigation):

    result = EvidenceAggregator().aggregate(
        investigation
    )

    assert result["candidate_count"] == 4


def test_step_coverage(investigation):

    result = EvidenceAggregator().aggregate(
        investigation
    )

    assert result[
        "selected_step_coverage"
    ] == 1.0


def test_source_count(investigation):

    result = EvidenceAggregator().aggregate(
        investigation
    )

    assert result["unique_source_count"] == 3


def test_evidence_budget(investigation):

    result = EvidenceAggregator().aggregate(

        investigation,

        top_k=2
    )

    assert result["selected_count"] == 2


def test_citation_ids(investigation):

    result = EvidenceAggregator().aggregate(
        investigation
    )

    citations = [

        item["citation_id"]

        for item in result["evidence"]
    ]

    assert len(citations) == len(set(citations))


def test_unverified_status(investigation):

    result = EvidenceAggregator().aggregate(
        investigation
    )

    assert result[
        "verification_status"
    ] == "unverified"


def test_invalid_budget(investigation):

    with pytest.raises(ValueError):

        EvidenceAggregator().aggregate(

            investigation,

            top_k=0
        )


def test_empty_investigation():

    result = EvidenceAggregator().aggregate({

        "query": "Example",

        "step_results": []
    })

    assert result["selected_count"] == 0

    assert result["selected_step_coverage"] == 0.0


def test_structured_evidence():

    investigation = {

        "query": "Phosphorus measurements",

        "step_results": [

            {
                "step_id": "S1",

                "textual_results": [],

                "structured_response": {

                    "results": [

                        {
                            "fact_id": "F1",

                            "parameter": "phosphorus",

                            "constraint_status": "matched"
                        }
                    ]
                }
            }
        ]
    }

    result = EvidenceAggregator().aggregate(
        investigation
    )

    assert len(
        result["structured_evidence"]
    ) == 1

    assert result["structured_evidence"][0][
        "verification_status"
    ] == "unverified"


def test_diversity_selection():

    candidates = [

        {
            "chunk_id": "D1",
            "source_path": "epa.pdf",
            "evidence_score": 0.9,
            "retrieved_steps": ["S1"]
        },

        {
            "chunk_id": "D2",
            "source_path": "epa.pdf",
            "evidence_score": 0.85,
            "retrieved_steps": ["S1"]
        },

        {
            "chunk_id": "D3",
            "source_path": "noaa.html",
            "evidence_score": 0.8,
            "retrieved_steps": ["S1"]
        }
    ]

    aggregator = EvidenceAggregator(

        diversity_penalty=0.5,

        coverage_bonus=0
    )

    selected = aggregator.select_evidence(

        candidates,

        top_k=2
    )

    assert [
        item["chunk_id"]
        for item in selected
    ] == ["D1", "D3"]
