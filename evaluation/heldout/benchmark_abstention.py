import json
import time
import pandas as pd
from pathlib import Path

from src.reasoning.investigation_engine import InvestigationEngine
from evaluation.heldout.benchmark import validate_snapshot
from evaluation.heldout.benchmark_answers import SETTINGS

BASE = Path("evaluation/heldout")


def main():

    validate_snapshot()

    questions = pd.read_csv(
        BASE / "unanswerable_questions.csv"
    )

    assert len(questions) == 20
    assert questions["query_id"].is_unique

    engine = InvestigationEngine()

    print("Warming up engine...")

    engine.investigate(
        "Explain Lake Erie water quality.",
        **SETTINGS
    )

    rows = []

    with (BASE / "abstention_details.jsonl").open(
        "w", encoding="utf-8"
    ) as output:

        for i, question in questions.iterrows():

            start = time.perf_counter()
            error = ""

            try:
                result = engine.investigate(
                    question["query"],
                    **SETTINGS
                )
            except Exception as exc:
                result = {}
                error = str(exc)

            latency = (
                time.perf_counter() - start
            ) * 1000

            abstained = result.get("abstained")

            row = {
                "query_id": question["query_id"],
                "category": question["category"],
                "query": question["query"],
                "expected_abstention": True,
                "abstained": abstained,
                "answer_type": result.get(
                    "answer_type", "unknown"
                ),
                "generated_answer": result.get("answer", ""),
                "supported_count": result.get(
                    "supported_count", 0
                ),
                "citation_count": result.get(
                    "citation_count", 0
                ),
                "measurement_count": result.get(
                    "measurement_count", 0
                ),
                "latency_ms": latency,
                "error": error,
                "review_status": "pending_corpus_review"
            }

            rows.append(row)

            output.write(
                json.dumps(
                    {**row, "result": result},
                    ensure_ascii=False,
                    default=str
                ) + "\n"
            )

            output.flush()

            print(
                f"[{i+1}/{len(questions)}] "
                f"{row['query_id']} | "
                f"abstained={abstained} | "
                f"type={row['answer_type']} | "
                f"{latency:.2f} ms"
            )

            if error:
                print("ERROR:", error)

    df = pd.DataFrame(rows)

    df.to_csv(
        BASE / "abstention_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    valid = df[
        df["error"].eq("") &
        df["abstained"].notna()
    ].copy()

    print("\nABSTENTION BY CATEGORY")

    print(pd.crosstab(
        valid["category"],
        valid["abstained"]
    ))

    print("\nNEGATIVE TEST RESULTS")
    print("Total questions:", len(df))
    print("Valid executions:", len(valid))
    print("Invalid executions:", len(df) - len(valid))

    rejected = valid["abstained"].eq(True).sum()
    answered = valid["abstained"].eq(False).sum()

    print("Abstained:", rejected)
    print("Non-abstained:", answered)

    if len(valid) == 0:
        raise RuntimeError("No valid executions.")

    negative_rate = rejected / len(valid)

    print(
        "Negative test abstention rate:",
        round(negative_rate * 100, 2), "%"
    )

    positive = pd.read_csv(
        BASE / "answer_summary.csv"
    )

    positive = positive[
        positive["error"].fillna("").eq("") &
        positive["abstained"].notna()
    ]

    assert len(positive) > 0

    positive_abstention = (
        positive["abstained"].eq(True).mean()
    )

    positive_response_rate = (
        positive["abstained"].eq(False).mean()
    )

    balanced = (
        negative_rate + positive_response_rate
    ) / 2

    metrics = {
        "negative_questions": len(df),
        "valid_negative_executions": len(valid),
        "negative_abstention_rate": negative_rate,
        "negative_non_abstention_rate": answered / len(valid),
        "positive_abstention_rate": positive_abstention,
        "positive_non_abstention_rate": positive_response_rate,
        "provisional_balanced_abstention_accuracy": balanced,
        "mean_latency_ms": valid["latency_ms"].mean(),
        "p95_latency_ms": valid["latency_ms"].quantile(0.95),
        "evaluation_status": "preliminary"
    }

    (BASE / "abstention_metrics.json").write_text(
        json.dumps(metrics, indent=4),
        encoding="utf-8"
    )

    print("\nFINAL ABSTENTION METRICS")

    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("\nABSTENTION BENCHMARK COMPLETE")


if __name__ == "__main__":
    main()