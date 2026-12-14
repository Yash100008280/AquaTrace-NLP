
import json
import time
import joblib
import pandas as pd

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from src.preprocessing.tokenizer import tokenize
from src.language_understanding.labels import LABEL2ID


ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "labeled"

MODELS = ROOT / "models"

EVALUATION = (
    ROOT / "evaluation" / "classification"
)

CLASSES = list(LABEL2ID)


def main():

    MODELS.mkdir(parents=True, exist_ok=True)

    EVALUATION.mkdir(
        parents=True,
        exist_ok=True
    )

    train = pd.read_csv(DATA / "train.csv")

    validation = pd.read_csv(
        DATA / "validation.csv"
    )

    print("Training examples:", len(train))

    print(
        "Validation examples:",
        len(validation)
    )

    X_train = train["text"].tolist()

    y_train = train["label"].tolist()

    X_val = validation["text"].tolist()

    y_val = validation["label"].tolist()

    # Build the classification pipeline

    model = Pipeline([

        (
            "tfidf",
            TfidfVectorizer(
                tokenizer=tokenize,
                token_pattern=None,
                lowercase=False,
                ngram_range=(1, 2),
                sublinear_tf=True
            )
        ),

        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42
            )
        )

    ])

    print("\nTraining baseline model...")

    start = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = (
        time.perf_counter() - start
    )

    print(
        "Training time:",
        round(training_time, 4),
        "seconds"
    )

    # Validation predictions

    start = time.perf_counter()

    predictions = model.predict(X_val)

    inference_time = (
        time.perf_counter() - start
    )

    metrics = {

        "model": "TF-IDF + Logistic Regression",

        "training_examples": len(train),

        "validation_examples": len(validation),

        "accuracy": accuracy_score(
            y_val, predictions
        ),

        "precision_macro": precision_score(
            y_val,
            predictions,
            labels=CLASSES,
            average="macro",
            zero_division=0
        ),

        "recall_macro": recall_score(
            y_val,
            predictions,
            labels=CLASSES,
            average="macro",
            zero_division=0
        ),

        "f1_macro": f1_score(
            y_val,
            predictions,
            labels=CLASSES,
            average="macro",
            zero_division=0
        ),

        "training_time_seconds": training_time,

        "inference_time_seconds": inference_time,

        "classification_report":
            classification_report(
                y_val,
                predictions,
                labels=CLASSES,
                output_dict=True,
                zero_division=0
            ),

        "confusion_matrix":
            confusion_matrix(
                y_val,
                predictions,
                labels=CLASSES
            ).tolist(),

        "class_order": CLASSES
    }

    print("\nValidation classification report:")

    print(
        classification_report(
            y_val,
            predictions,
            labels=CLASSES,
            zero_division=0
        )
    )

    print(
        "Accuracy:",
        round(metrics["accuracy"], 4)
    )

    print(
        "Macro F1:",
        round(metrics["f1_macro"], 4)
    )

    # Save the trained pipeline

    model_path = MODELS / "baseline.joblib"

    joblib.dump(model, model_path)

    # Save evaluation results

    metrics_path = (
        EVALUATION / "baseline_validation.json"
    )

    with metrics_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    print("\nModel saved:", model_path)

    print("Metrics saved:", metrics_path)


if __name__ == "__main__":

    main()
