import json
import pandas as pd

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


ROOT = Path(__file__).resolve().parents[1]

NLI_FILE = (
    ROOT / "data/labeled/scientific_annotations.csv"
)

SEMANTIC_FILE = (
    ROOT / "data/labeled/scientific_semantic_pilot.csv"
)

REVIEW_FILE = (
    ROOT / "data/labeled/scientific_pilot_review_proposed.csv"
)

OUTPUT = ROOT / "outputs/evaluation/annotation"

LABELS = [
    "CAUSES_DRIVERS",
    "HEALTH_IMPACTS",
    "MONITORING_FORECASTING",
    "MITIGATION_POLICY",
    "WATER_QUALITY",
    "GENERAL_BACKGROUND"
]


def evaluate_model(name, actual, predicted):

    metrics = {
        "model": name,

        "samples": len(actual),

        "accuracy": accuracy_score(
            actual, predicted
        ),

        "precision_macro": precision_score(
            actual,
            predicted,
            labels=LABELS,
            average="macro",
            zero_division=0
        ),

        "recall_macro": recall_score(
            actual,
            predicted,
            labels=LABELS,
            average="macro",
            zero_division=0
        ),

        "f1_macro": f1_score(
            actual,
            predicted,
            labels=LABELS,
            average="macro",
            zero_division=0
        )
    }

    print("\n" + "=" * 60)

    print("MODEL:", name)

    print("=" * 60)

    for key, value in metrics.items():
        print(key, ":", value)

    print("\nCLASSIFICATION REPORT")

    print(
        classification_report(
            actual,
            predicted,
            labels=LABELS,
            zero_division=0
        )
    )

    matrix = confusion_matrix(
        actual,
        predicted,
        labels=LABELS
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=LABELS,
        columns=LABELS
    )

    matrix_df.to_csv(
        OUTPUT / f"{name}_confusion_matrix.csv"
    )

    return metrics


def main():

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    nli = pd.read_csv(NLI_FILE)

    semantic = pd.read_csv(SEMANTIC_FILE)

    review = pd.read_csv(REVIEW_FILE)

    nli = nli[
        ["chunk_id", "predicted_label"]
    ].rename(
        columns={
            "predicted_label": "nli_prediction"
        }
    )

    semantic = semantic[
        [
            "chunk_id",
            "predicted_label",
            "similarity",
            "margin",
            "annotation_status"
        ]
    ].rename(
        columns={
            "predicted_label": "semantic_prediction"
        }
    )

    merged = review.merge(
        nli,
        on="chunk_id",
        validate="one_to_one"
    )

    merged = merged.merge(
        semantic,
        on="chunk_id",
        validate="one_to_one"
    )

    if len(merged) != len(review):
        raise ValueError(
            "Some review samples are missing predictions."
        )

    valid = merged[
        merged["label"].isin(LABELS)
    ].copy()

    print("Total samples:", len(merged))

    print("Evaluation samples:", len(valid))

    print(
        "Excluded:",
        (merged["label"] == "EXCLUDE").sum()
    )

    print(
        "Uncertain:",
        (merged["label"] == "UNCERTAIN").sum()
    )

    if valid.empty:
        raise ValueError("No valid evaluation samples")

    results = []

    results.append(
        evaluate_model(
            "NLI",
            valid["label"],
            valid["nli_prediction"]
        )
    )

    results.append(
        evaluate_model(
            "SEMANTIC",
            valid["label"],
            valid["semantic_prediction"]
        )
    )

    merged["nli_correct"] = (
        merged["label"] == merged["nli_prediction"]
    ).where(
        merged["label"].isin(LABELS)
    )

    merged["semantic_correct"] = (
        merged["label"] == merged["semantic_prediction"]
    ).where(
        merged["label"].isin(LABELS)
    )

    merged.to_csv(
        OUTPUT / "prediction_comparison.csv",
        index=False,
        encoding="utf-8-sig"
    )

    comparison = pd.DataFrame(results)

    comparison.to_csv(
        OUTPUT / "model_comparison.csv",
        index=False
    )

    with (
        OUTPUT / "metrics.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            results,
            file,
            indent=4
        )

    print("\nMODEL COMPARISON")

    print(comparison.to_string(index=False))

    print("\nSEMANTIC STATUS VS REVIEW LABEL")

    print(
        pd.crosstab(
            merged["annotation_status"],
            merged["label"]
        ).to_string()
    )

    candidates = valid[
        valid["annotation_status"] == "CANDIDATE_LABEL"
    ]

    print("\nCANDIDATE LABEL EVALUATION")

    print("Candidates:", len(candidates))

    if not candidates.empty:

        print(
            "Candidate accuracy:",
            accuracy_score(
                candidates["label"],
                candidates["semantic_prediction"]
            )
        )

    print("\nSaved results to:", OUTPUT)


if __name__ == "__main__":
    main()