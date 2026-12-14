import json
import time
import pandas as pd
import psutil
import torch

from pathlib import Path
from src.reasoning.investigation_engine import InvestigationEngine
from evaluation.heldout.benchmark import validate_snapshot

BASE = Path("evaluation/heldout")

DETAILS = BASE / "answer_details.jsonl"
SUMMARY = BASE / "answer_summary.csv"
REVIEW = BASE / "answer_review.csv"

SETTINGS = {
    "top_k_per_hop": 5,
    "evidence_budget": 10,
    "max_claims": 3,
    "verification_top_k": 5,
    "exclude_original_sources": True
}


def main():

    validate_snapshot()

    questions = pd.read_csv(
        BASE / "heldout_questions.csv",
        dtype=str
    ).fillna("")

    process = psutil.Process()
    cuda = torch.cuda.is_available()

    print("CUDA available:", cuda)

    engine = InvestigationEngine()

    print("\nWarming up investigation engine...")

    engine.investigate(
        "Explain Lake Erie water quality.",
        **SETTINGS
    )

    rows = []

    with DETAILS.open("w", encoding="utf-8") as output:

        for i, question in questions.iterrows():

            qid = question["query_id"]
            query = question["query"]

            expected_ids = set(
                question["expected_chunk_ids"].split("|")
            )

            if cuda:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()

            start = time.perf_counter()
            error = ""

            try:

                result = engine.investigate(
                    query,
                    **SETTINGS
                )

            except Exception as exc:

                error = str(exc)
                result = {}

            if cuda:
                torch.cuda.synchronize()

            latency = (
                time.perf_counter() - start
            ) * 1000

            citations = result.get("citations", [])

            if isinstance(citations, dict):
                citations = list(citations.values())

            cited_ids = {
                c["chunk_id"]
                for c in citations
                if isinstance(c, dict)
                and c.get("chunk_id")
            }

            known_hits = expected_ids & cited_ids

            verified = result.get("verified_claims", [])

            verdicts = [
                claim.get("verdict", "")
                for claim in verified
            ]

            row = {
                "query_id": qid,
                "category": question["category"],
                "query": query,
                "reference_answer": question["reference_answer"],
                "generated_answer": result.get("answer", ""),
                "answer_type": result.get("answer_type", "unknown"),
                "answerable": question["answerable"],
                "abstained": result.get("abstained"),
                "citation_count": len(citations),
                "known_citation_hits": len(known_hits),
                "known_citation_recall": (
                    len(known_hits) / len(expected_ids)
                ),
                "candidate_claims": len(
                    result.get("candidate_claims", [])
                ),
                "supported_claims": verdicts.count("SUPPORTED"),
                "refuted_claims": verdicts.count("REFUTED"),
                "conflicting_claims": verdicts.count("CONFLICTING"),
                "insufficient_claims": verdicts.count(
                    "INSUFFICIENT_EVIDENCE"
                ),
                "measurement_count": result.get(
                    "measurement_count", 0
                ),
                "fallback_count": result.get(
                    "fallback_count", 0
                ),
                "latency_ms": latency,
                "ram_snapshot_mb": (
                    process.memory_info().rss / 1024**2
                ),
                "gpu_peak_allocated_mb": (
                    torch.cuda.max_memory_allocated() / 1024**2
                    if cuda else 0
                ),
                "error": error,
                "evaluation_status": "heldout_ai_reviewed"
            }

            rows.append(row)

            output.write(
                json.dumps(
                    {
                        **row,
                        "settings": SETTINGS,
                        "expected_chunk_ids": sorted(expected_ids),
                        "result": result
                    },
                    ensure_ascii=False,
                    default=str
                ) + "\n"
            )

            output.flush()

            print(
                f"[{i+1}/{len(questions)}] "
                f"{qid} | "
                f"type={row['answer_type']} | "
                f"supported={row['supported_claims']} | "
                f"citations={row['citation_count']} | "
                f"abstained={row['abstained']} | "
                f"{latency:.2f} ms"
            )

            if error:
                print("ERROR:", error)

    df = pd.DataFrame(rows)

    df.to_csv(
        SUMMARY,
        index=False,
        encoding="utf-8-sig"
    )

    review = df[[
        "query_id",
        "category",
        "query",
        "reference_answer",
        "generated_answer",
        "answer_type",
        "abstained",
        "citation_count",
        "error"
    ]].copy()

    for column in [
        "answer_correctness",
        "answer_completeness",
        "faithfulness",
        "citation_accuracy",
        "abstention_appropriate",
        "reviewer",
        "review_notes"
    ]:
        review[column] = ""

    review.to_csv(
        REVIEW,
        index=False,
        encoding="utf-8-sig"
    )

    successful = df[df["error"].eq("")]

    print("\nEND-TO-END RESULTS")
    print("Total questions:", len(df))
    print("Successful executions:", len(successful))
    print("Execution errors:", df["error"].ne("").sum())

    print("\nANSWER TYPES")
    print(successful["answer_type"].value_counts())

    print("\nABSTENTION")
    print(successful["abstained"].value_counts())

    print("\nRESOURCE METRICS")
    print("Mean latency (ms):", successful["latency_ms"].mean())
    print("Median latency (ms):", successful["latency_ms"].median())
    print("P95 latency (ms):", successful["latency_ms"].quantile(0.95))
    print("Max RAM snapshot (MB):", successful["ram_snapshot_mb"].max())
    print("Peak GPU allocated (MB):", successful["gpu_peak_allocated_mb"].max())

    print("\nMean known citation recall:",
          successful["known_citation_recall"].mean())

    print("\nEND-TO-END BENCHMARK COMPLETE")


if __name__ == "__main__":
    main()