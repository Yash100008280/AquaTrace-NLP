import json
import time
from pathlib import Path

import pandas as pd

from evaluation.retrieval.metrics import (
    evaluate_query,
    ndcg_at_k
)

from src.retrieval.investigation_retriever import (
    InvestigationRetriever
)

BASE = Path("evaluation/retrieval_v2")

K = 5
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


def load_data():

    queries = json.loads(
        (BASE / "queries.json").read_text(
            encoding="utf-8-sig"
        )
    )

    df = pd.read_csv(
        BASE / "relevance_preliminary.csv"
    )

    assert len(queries) == 60
    assert len(df) == 2638

    assert not df.duplicated(
        ["query_id", "chunk_id"]
    ).any()

    assert df["relevance"].isin([0, 1, 2, 3]).all()

    judgments = {}

    for row in df.itertuples():

        judgments.setdefault(
            row.query_id, {}
        )[row.chunk_id] = int(row.relevance)

    assert set(judgments) == {
        q["query_id"] for q in queries
    }

    return queries, judgments


def main():

    queries, judgments = load_data()

    retriever = InvestigationRetriever()

    print("PRELIMINARY DEVELOPMENT BENCHMARK")
    print("Annotations are not independently verified.")

    # Warm up retrieval engines.

    warmup = retriever.search(
        "harmful algal blooms",
        mode="all",
        top_k=K,
        candidate_k=CANDIDATE_K,
        rerank_k=RERANK_K,
        use_reranker=True,
        use_structured=False
    )

    if warmup["errors"]:
        raise RuntimeError(warmup["errors"])

    results = []

    for name, mode, rerank in EXPERIMENTS:

        print("\n" + "=" * 70)
        print("EXPERIMENT:", name)
        print("=" * 70)

        for query in queries:

            query_id = query["query_id"]
            grades = judgments[query_id]

            binary_grades = {
                chunk_id: int(grade >= 2)
                for chunk_id, grade in grades.items()
            }

            relevant_count = sum(
                binary_grades.values()
            )

            start = time.perf_counter()

            response = retriever.search(
                query["query"],
                mode=mode,
                top_k=K,
                candidate_k=CANDIDATE_K,
                rerank_k=RERANK_K,
                use_reranker=rerank,
                use_structured=False
            )

            latency_ms = (
                time.perf_counter() - start
            ) * 1000

            if response["errors"]:
                raise RuntimeError(
                    f"{name}: {response['errors']}"
                )

            retrieved_ids = list(dict.fromkeys(
                item["chunk_id"]
                for item in response["textual_results"]
            ))[:K]

            metrics = evaluate_query(
                retrieved_ids,
                binary_grades,
                k=K
            )

            metrics["ndcg"] = ndcg_at_k(
                retrieved_ids,
                grades,
                k=K
            )

            judged_count = sum(
                chunk_id in grades
                for chunk_id in retrieved_ids
            )

            row = {
                "experiment": name,
                "query_id": query_id,
                "category": query["category"],
                "query": query["query"],
                "evaluation_status": "preliminary",
                "relevance_threshold": 2,
                "k": K,
                "relevant_count": relevant_count,
                "has_positive_judgment": relevant_count > 0,
                "retrieved_count": len(retrieved_ids),
                "judged_count": judged_count,
                "unjudged_count": (
                    len(retrieved_ids) - judged_count
                ),
                **metrics,
                "latency_ms": latency_ms,
                "retrieved_ids": retrieved_ids,
                "reranking_used": response["reranking_used"]
            }

            results.append(row)

            print(
                query_id,
                "P@5:", round(metrics["precision"], 3),
                "R@5:", round(metrics["recall"], 3),
                "nDCG:", round(metrics["ndcg"], 3),
                "Unjudged:", row["unjudged_count"],
                "ms:", round(latency_ms, 2)
            )

    df = pd.DataFrame(results)

    assert len(df) == 420

    df.to_csv(
        BASE / "preliminary_details_k5.csv",
        index=False,
        encoding="utf-8-sig"
    )

    with (BASE / "preliminary_details_k5.json").open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=2,
            ensure_ascii=False
        )

    summary = []

    for name, group in df.groupby(
        "experiment", sort=False
    ):

        eligible = group[
            group["has_positive_judgment"]
        ]

        summary.append({
            "experiment": name,
            "evaluation_status": "preliminary",
            "total_queries": len(group),
            "scored_queries": len(eligible),
            "queries_without_positive_judgments": (
                len(group) - len(eligible)
            ),
            "precision": eligible["precision"].mean(),
            "recall": eligible["recall"].mean(),
            "f1": eligible["f1"].mean(),
            "mrr": eligible["reciprocal_rank"].mean(),
            "map": eligible["average_precision"].mean(),
            "ndcg": eligible["ndcg"].mean(),
            "hit_rate": eligible["hit_rate"].mean(),
            "ndcg_all_queries": group["ndcg"].mean(),
            "hit_rate_all_queries": group["hit_rate"].mean(),
            "mean_latency_ms": group["latency_ms"].mean(),
            "median_latency_ms": group["latency_ms"].median(),
            "p95_latency_ms": group["latency_ms"].quantile(0.95),
            "retrieved_count": group["retrieved_count"].sum(),
            "unjudged_count": group["unjudged_count"].sum(),
            "judgment_coverage": (
                group["judged_count"].sum()
                / max(1, group["retrieved_count"].sum())
            )
        })

    summary_df = pd.DataFrame(summary)

    summary_df.to_csv(
        BASE / "preliminary_summary_k5.csv",
        index=False,
        encoding="utf-8-sig"
    )

    category_summary = (
        df[df["has_positive_judgment"]]
        .groupby(["experiment", "category"])
        .agg(
            queries=("query_id", "count"),
            precision=("precision", "mean"),
            recall=("recall", "mean"),
            f1=("f1", "mean"),
            mrr=("reciprocal_rank", "mean"),
            ndcg=("ndcg", "mean"),
            hit_rate=("hit_rate", "mean"),
            latency_ms=("latency_ms", "mean")
        )
        .reset_index()
    )

    category_summary.to_csv(
        BASE / "preliminary_category_k5.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nPRELIMINARY BENCHMARK SUMMARY")

    print(
        summary_df.round(4).to_string(index=False)
    )

    print("\nTotal evaluation searches:", len(df))

    print(
        "Total unjudged results:",
        df["unjudged_count"].sum()
    )

    print("\nBENCHMARK COMPLETE")


if __name__ == "__main__":
    main()