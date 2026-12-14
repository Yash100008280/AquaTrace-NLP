import argparse
import csv
import json
import time
from pathlib import Path
from statistics import mean

from evaluation.retrieval.metrics import evaluate_query
from src.retrieval.investigation_retriever import InvestigationRetriever

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "evaluation" / "retrieval"

EXPERIMENTS = [
    ("R1_BM25", "bm25", False),
    ("R2_SEMANTIC", "semantic", False),
    ("R3_GRAPH", "graph", False),
    ("R4_HYBRID", "all", False),
    ("R5_ADAPTIVE", "adaptive", False),
    ("R6_HYBRID_RERANK", "all", True),
    ("R7_ADAPTIVE_RERANK", "adaptive", True),
]


def load_ground_truth():
    with (OUTPUT / "queries.json").open(encoding="utf-8") as file:
        queries = json.load(file)

    verified = [
        query
        for query in queries
        if query["review_status"] == "verified"
    ]

    verified_ids = {
        query["query_id"]
        for query in verified
    }

    judgments = {}

    with (OUTPUT / "relevance_annotations.csv").open(encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        for row in reader:
            query_id = row["query_id"]

            if query_id not in verified_ids:
                continue

            relevance = row["relevance"].strip()

            if relevance not in {"0", "1", "2", "3"}:
                raise ValueError(f"Incomplete annotation: {query_id}")

            judgments.setdefault(query_id, {})[row["chunk_id"]] = int(relevance)

    for query in verified:
        query_id = query["query_id"]

        if not any(judgments.get(query_id, {}).values()):
            raise ValueError(f"No relevant evidence: {query_id}")

    return verified, judgments


def main():
    parser = argparse.ArgumentParser(description="Run retrieval benchmark experiments.")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--candidate-k", type=int, default=30)
    parser.add_argument("--rerank-k", type=int, default=20)
    args = parser.parse_args()

    queries, judgments = load_ground_truth()

    if not queries:
        raise ValueError("No verified evaluation questions.")

    retriever = InvestigationRetriever()

    # Warm up all engines before timing.
    warmup = retriever.search(
        "harmful algal blooms",
        mode="all",
        use_reranker=True,
        use_structured=False,
        top_k=args.k,
        candidate_k=args.candidate_k,
        rerank_k=args.rerank_k,
    )

    if warmup["errors"]:
        raise RuntimeError(warmup["errors"])

    all_results = []
    summary = []

    for name, mode, use_reranker in EXPERIMENTS:
        print("\nExperiment:", name)
        experiment_results = []

        for query in queries:
            start = time.perf_counter()

            response = retriever.search(
                query["query"],
                mode=mode,
                top_k=args.k,
                candidate_k=args.candidate_k,
                rerank_k=args.rerank_k,
                use_reranker=use_reranker,
                use_structured=False,
            )

            latency_ms = (time.perf_counter() - start) * 1000

            if response["errors"]:
                raise RuntimeError(f"{name}: {response['errors']}")

            retrieved_ids = [
                result["chunk_id"]
                for result in response["textual_results"]
            ]

            metrics = evaluate_query(
                retrieved_ids,
                judgments[query["query_id"]],
                k=args.k,
            )

            row = {
                "experiment": name,
                "query_id": query["query_id"],
                "category": query["category"],
                "query": query["query"],
                **metrics,
                "latency_ms": latency_ms,
                "retrieved_ids": retrieved_ids,
                "reranking_used": response["reranking_used"],
            }

            experiment_results.append(row)
            all_results.append(row)

            print(
                query["query_id"],
                "Recall:", round(metrics["recall"], 3),
                "nDCG:", round(metrics["ndcg"], 3),
                "Latency:", round(latency_ms, 2),
            )

        summary.append({
            "experiment": name,
            "queries": len(experiment_results),
            "k": args.k,
            "precision": mean(row["precision"] for row in experiment_results),
            "recall": mean(row["recall"] for row in experiment_results),
            "f1": mean(row["f1"] for row in experiment_results),
            "mrr": mean(row["reciprocal_rank"] for row in experiment_results),
            "map": mean(row["average_precision"] for row in experiment_results),
            "ndcg": mean(row["ndcg"] for row in experiment_results),
            "hit_rate": mean(row["hit_rate"] for row in experiment_results),
            "mean_latency_ms": mean(row["latency_ms"] for row in experiment_results),
        })

    details_path = OUTPUT / f"benchmark_details_k{args.k}.json"
    summary_path = OUTPUT / f"benchmark_summary_k{args.k}.csv"

    with details_path.open("w", encoding="utf-8") as file:
        json.dump(all_results, file, indent=2, ensure_ascii=False)

    with summary_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    print("\nBENCHMARK SUMMARY")

    for row in summary:
        print(
            row["experiment"],
            "Precision:", round(row["precision"], 4),
            "Recall:", round(row["recall"], 4),
            "MRR:", round(row["mrr"], 4),
            "MAP:", round(row["map"], 4),
            "nDCG:", round(row["ndcg"], 4),
            "Latency:", round(row["mean_latency_ms"], 2),
        )

    print("\nSaved:", details_path)
    print("Saved:", summary_path)


if __name__ == "__main__":
    main()