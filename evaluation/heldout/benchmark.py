import json
import time
import hashlib
import pandas as pd
from pathlib import Path

from src.retrieval.investigation_retriever import (
    InvestigationRetriever
)

BASE = Path("evaluation/heldout")

TOP_K = 5
CANDIDATE_K = 30
RERANK_K = 20

EXPERIMENTS = [
    ("R1_BM25", "bm25", False),
    ("R2_SEMANTIC", "semantic", False),
    ("R3_GRAPH", "graph", False),
    ("R4_HYBRID", "all", False),
    ("R5_ADAPTIVE", "adaptive", False),
    ("R6_HYBRID_RERANK", "all", True),
    ("R7_ADAPTIVE_RERANK", "adaptive", True),
]


def validate_snapshot():

    manifest = json.loads(
        (BASE / "heldout_manifest.json")
        .read_text(encoding="utf-8")
    )

    for filename, metadata in manifest["files"].items():

        actual = hashlib.sha256(
            Path(filename).read_bytes()
        ).hexdigest()

        assert actual == metadata["sha256"], (
            f"Dataset changed: {filename}"
        )

    for filename, expected in manifest["source_files"].items():

        actual = hashlib.sha256(
            Path(filename).read_bytes()
        ).hexdigest()

        assert actual == expected, (
            f"Source changed: {filename}"
        )

    print("Snapshot validation: PASSED")


def evaluate(retrieved_ids, expected_ids):

    hits = [
        int(cid in expected_ids)
        for cid in retrieved_ids
    ]

    count = sum(hits)

    reciprocal_rank = next(
        (
            1 / rank
            for rank, hit in enumerate(hits, 1)
            if hit
        ),
        0.0
    )

    return {
        "known_evidence_hits": count,
        "known_evidence_recall": (
            count / len(expected_ids)
        ),
        "known_evidence_precision": count / TOP_K,
        "known_evidence_mrr": reciprocal_rank,
        "hit_rate": int(count > 0),
        "complete_evidence_rate": int(
            expected_ids.issubset(retrieved_ids)
        )
    }


def main():

    validate_snapshot()

    questions = pd.read_csv(
        BASE / "heldout_questions.csv",
        dtype=str
    ).fillna("")

    assert len(questions) == 60

    retriever = InvestigationRetriever()

    print("\nWarming up retrieval models...")

    retriever.search(
        query="Lake Erie water quality",
        top_k=TOP_K,
        candidate_k=CANDIDATE_K,
        rerank_k=RERANK_K,
        mode="all",
        use_reranker=True,
        use_structured=False
    )

    rows = []

    for experiment, mode, rerank in EXPERIMENTS:

        print(f"\n{'=' * 60}")
        print(experiment)
        print("=" * 60)

        for _, question in questions.iterrows():

            expected_ids = set(
                question["expected_chunk_ids"].split("|")
            )

            start = time.perf_counter()

            response = retriever.search(
                query=question["query"],
                top_k=TOP_K,
                candidate_k=CANDIDATE_K,
                rerank_k=RERANK_K,
                mode=mode,
                use_reranker=rerank,
                use_structured=False
            )

            latency = (
                time.perf_counter() - start
            ) * 1000

            results = response["textual_results"]

            retrieved_ids = list(dict.fromkeys(
                result["chunk_id"]
                for result in results
            ))[:TOP_K]

            metrics = evaluate(
                retrieved_ids,
                expected_ids
            )

            rows.append({
                "experiment": experiment,
                "query_id": question["query_id"],
                "category": question["category"],
                "query": question["query"],
                "expected_count": len(expected_ids),
                "retrieved_count": len(retrieved_ids),
                **metrics,
                "latency_ms": latency,
                "expected_ids": "|".join(
                    sorted(expected_ids)
                ),
                "retrieved_ids": "|".join(retrieved_ids),
                "retrieval_errors": json.dumps(
                    response.get("errors", {}),
                    default=str
                ),
                "evaluation_status": "heldout_ai_reviewed"
            })

            print(
                f"{question['query_id']} | "
                f"hits={metrics['known_evidence_hits']} | "
                f"recall={metrics['known_evidence_recall']:.2f} | "
                f"{latency:.2f} ms"
            )

    details = pd.DataFrame(rows)

    assert len(details) == 420

    metric_columns = [
        "known_evidence_precision",
        "known_evidence_recall",
        "known_evidence_mrr",
        "hit_rate",
        "complete_evidence_rate",
        "latency_ms"
    ]

    summary = (
        details.groupby("experiment")[metric_columns]
        .mean()
        .reset_index()
    )

    category = (
        details.groupby(
            ["experiment", "category"]
        )[metric_columns]
        .mean()
        .reset_index()
    )

    details.to_csv(
        BASE / "benchmark_details_k5.csv",
        index=False
    )

    summary.to_csv(
        BASE / "benchmark_summary_k5.csv",
        index=False
    )

    category.to_csv(
        BASE / "benchmark_category_k5.csv",
        index=False
    )

    print("\nFINAL HELDOUT RESULTS")
    print(summary.round(4).to_string(index=False))

    print("\nTotal retrieval calls:", len(details))
    print("HELDOUT BENCHMARK COMPLETE")


if __name__ == "__main__":
    main()