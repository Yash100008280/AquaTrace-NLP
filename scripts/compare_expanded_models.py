
from pathlib import Path
import json

import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

BASE = ROOT / "outputs/evaluation/expanded"

OUTPUT = BASE / "comparison"

OUTPUT.mkdir(parents=True, exist_ok=True)

MODELS = {
    "TF-IDF": BASE / "tfidf",
    "DistilBERT": BASE / "distilbert",
}

METRICS = [
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "f1_weighted",
]


def main():

    records = []
    predictions = {}

    for name, folder in MODELS.items():

        with open(
            folder / "metrics.json",
            encoding="utf-8",
        ) as file:
            metrics = json.load(file)

        for split in ["validation", "test"]:

            record = {
                "model": name,
                "split": split,
                "samples": metrics[split]["samples"],
                "training_time_seconds":
                    metrics["training_time_seconds"],
                "inference_time_seconds":
                    metrics[split]["inference_time_seconds"],
            }

            for metric in METRICS:
                record[metric] = metrics[split][metric]

            records.append(record)

        predictions[name] = pd.read_csv(
            folder / "test_predictions.csv"
        )

    comparison = pd.DataFrame(records)

    comparison.to_csv(
        OUTPUT / "model_comparison.csv",
        index=False,
    )

    # Verify identical test samples and labels
    first = predictions["TF-IDF"]
    second = predictions["DistilBERT"]

    paired = first.merge(
        second,
        on="chunk_id",
        suffixes=("_tfidf", "_distilbert"),
        validate="one_to_one",
    )

    if len(paired) != len(first) or len(paired) != len(second):
        raise ValueError("Different test samples")

    for column in ["label", "document_id", "text"]:

        if not paired[f"{column}_tfidf"].eq(
            paired[f"{column}_distilbert"]
        ).all():
            raise ValueError(
                f"Test data mismatch: {column}"
            )

    tfidf_correct = paired["label_tfidf"].eq(
        paired["predicted_label_tfidf"]
    )

    distilbert_correct = paired["label_distilbert"].eq(
        paired["predicted_label_distilbert"]
    )

    summary = {
        "test_samples": len(paired),
        "both_correct": int(
            (tfidf_correct & distilbert_correct).sum()
        ),
        "only_tfidf_correct": int(
            (tfidf_correct & ~distilbert_correct).sum()
        ),
        "only_distilbert_correct": int(
            (~tfidf_correct & distilbert_correct).sum()
        ),
        "both_wrong": int(
            (~tfidf_correct & ~distilbert_correct).sum()
        ),
        "identical_test_samples": True,
        "annotation_type": "AI_PROPOSED",
        "human_verified": False,
    }

    paired.to_csv(
        OUTPUT / "paired_test_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    with open(
        OUTPUT / "paired_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)

    # Model comparison chart
    test = comparison[
        comparison["split"] == "test"
    ].set_index("model")

    ax = test[METRICS].transpose().plot(
        kind="bar",
        figsize=(11, 6),
        rot=20,
    )

    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title(
        "Expanded Classification: Test Agreement"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT / "model_comparison.png",
        dpi=200,
    )

    plt.close()

    # DistilBERT training history
    history = pd.read_csv(
        MODELS["DistilBERT"] / "training_history.csv"
    )

    ax = history.plot(
        x="epoch",
        y=[
            "validation_accuracy",
            "validation_f1_macro",
        ],
        marker="o",
        figsize=(9, 5),
    )

    ax.set_ylim(0, 1)
    ax.set_title("DistilBERT Validation Performance")
    ax.set_ylabel("Score")

    plt.tight_layout()

    plt.savefig(
        OUTPUT / "distilbert_training_history.png",
        dpi=200,
    )

    plt.close()

    # Per-class comparison
    reports = {}

    for name, folder in MODELS.items():

        report = pd.read_csv(
            folder / "test_classification_report.csv",
            index_col=0,
        )

        reports[name] = report["f1-score"].drop(
            index=[
                "accuracy",
                "macro avg",
                "weighted avg",
            ],
            errors="ignore",
        )

    per_class = pd.DataFrame(reports)

    per_class.to_csv(
        OUTPUT / "per_class_f1.csv"
    )

    ax = per_class.plot(
        kind="barh",
        figsize=(10, 6),
    )

    ax.set_xlim(0, 1)
    ax.set_xlabel("F1 score")
    ax.set_title("Per-Class Test F1")

    plt.tight_layout()

    plt.savefig(
        OUTPUT / "per_class_f1.png",
        dpi=200,
    )

    plt.close()

    print("=" * 60)
    print("EXPANDED MODEL COMPARISON")
    print("=" * 60)

    print(
        comparison.round(4).to_string(index=False)
    )

    print("\nPER-CLASS TEST F1")
    print(per_class.round(4))

    print("\nPAIRED TEST SUMMARY")

    for key, value in summary.items():
        print(f"{key}: {value}")

    validation = comparison[
        comparison["split"] == "validation"
    ]

    best = validation.loc[
        validation["f1_macro"].idxmax()
    ]

    print(
        "\nSelected model by validation macro F1:",
        best["model"],
    )

    print(f"\nResults saved to: {OUTPUT}")
    print("Comparison completed successfully.")


if __name__ == "__main__":
    main()
