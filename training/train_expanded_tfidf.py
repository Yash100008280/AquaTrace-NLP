
from pathlib import Path
import json
import time

import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data/labeled/expanded"

OUTPUT = ROOT / "outputs/evaluation/expanded/tfidf"

MODEL_DIR = ROOT / "models/expanded/tfidf"

OUTPUT.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def evaluate(model, df, split, labels):

    start = time.perf_counter()

    predictions = model.predict(df["text"])

    inference_time = time.perf_counter() - start

    actual = df["label"]

    metrics = {
        "samples": len(df),
        "accuracy": accuracy_score(actual, predictions),
        "precision_macro": precision_score(
            actual, predictions,
            labels=labels,
            average="macro",
            zero_division=0,
        ),
        "recall_macro": recall_score(
            actual, predictions,
            labels=labels,
            average="macro",
            zero_division=0,
        ),
        "f1_macro": f1_score(
            actual, predictions,
            labels=labels,
            average="macro",
            zero_division=0,
        ),
        "f1_weighted": f1_score(
            actual, predictions,
            average="weighted",
            zero_division=0,
        ),
        "inference_time_seconds": inference_time,
    }

    report = classification_report(
        actual,
        predictions,
        labels=labels,
        zero_division=0,
        output_dict=True,
    )

    pd.DataFrame(report).transpose().to_csv(
        OUTPUT / f"{split}_classification_report.csv"
    )

    matrix = confusion_matrix(
        actual,
        predictions,
        labels=labels,
    )

    pd.DataFrame(
        matrix,
        index=labels,
        columns=labels,
    ).to_csv(
        OUTPUT / f"{split}_confusion_matrix.csv"
    )

    results = df[
        ["chunk_id", "document_id", "text", "label"]
    ].copy()

    results["predicted_label"] = predictions

    results["correct"] = (
        results["label"] == results["predicted_label"]
    )

    results["confidence"] = (
        model.predict_proba(df["text"]).max(axis=1)
    )

    results.to_csv(
        OUTPUT / f"{split}_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print(f"\n{split.upper()} RESULTS")

    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")

    print(
        classification_report(
            actual,
            predictions,
            labels=labels,
            zero_division=0,
        )
    )

    return metrics


def main():

    train = pd.read_csv(DATA / "train.csv")
    val = pd.read_csv(DATA / "val.csv")
    test = pd.read_csv(DATA / "test.csv")

    with open(
        DATA / "dataset_metadata.json",
        encoding="utf-8",
    ) as file:
        metadata = json.load(file)

    labels = list(metadata["label2id"])

    class_weights = metadata["class_weights"]

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.95,
                max_features=30000,
                sublinear_tf=True,
            ),
        ),
        (
            "classifier",
            LogisticRegression(
                C=1.0,
                max_iter=2000,
                class_weight=class_weights,
                random_state=42,
            ),
        ),
    ])

    print("=" * 60)
    print("EXPANDED TF-IDF CLASSIFICATION")
    print("=" * 60)

    print(f"Training samples: {len(train)}")
    print(f"Validation samples: {len(val)}")
    print(f"Testing samples: {len(test)}")

    start = time.perf_counter()

    model.fit(
        train["text"],
        train["label"],
    )

    training_time = time.perf_counter() - start

    vocabulary_size = len(
        model.named_steps["tfidf"].vocabulary_
    )

    print(f"\nTraining time: {training_time:.4f} seconds")
    print(f"Vocabulary size: {vocabulary_size}")

    val_metrics = evaluate(
        model, val, "validation", labels
    )

    test_metrics = evaluate(
        model, test, "test", labels
    )

    metrics = {
        "model": "TF-IDF + Logistic Regression",
        "annotation_type": "AI_PROPOSED",
        "human_verified": False,
        "training_samples": len(train),
        "training_time_seconds": training_time,
        "vocabulary_size": vocabulary_size,
        "validation": val_metrics,
        "test": test_metrics,
    }

    with open(
        OUTPUT / "metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metrics, file, indent=4)

    joblib.dump(
        model,
        MODEL_DIR / "model.joblib",
    )

    print("\n" + "=" * 60)
    print("TRAINING COMPLETED")
    print("=" * 60)

    print(f"Model saved to: {MODEL_DIR}")
    print(f"Evaluation saved to: {OUTPUT}")


if __name__ == "__main__":
    main()
