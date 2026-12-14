
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "baseline.joblib"

DATA = ROOT / "data" / "labeled"


def main():

    model = joblib.load(MODEL_PATH)

    vectorizer = model.named_steps["tfidf"]

    classifier = model.named_steps["classifier"]

    features = vectorizer.get_feature_names_out()

    print("Vocabulary size:", len(features))

    print("\nTraining class distribution:")

    train = pd.read_csv(DATA / "train.csv")

    print(train["label"].value_counts())

    print("\nAverage training words per class:")

    train["word_count"] = train["text"].str.split().str.len()

    print(
        train.groupby("label")["word_count"].mean()
    )

    for i, label in enumerate(classifier.classes_):

        weights = classifier.coef_[i]

        top_indices = np.argsort(weights)[-10:][::-1]

        print("\n" + "=" * 50)

        print("CATEGORY:", label)

        print("Bias:", classifier.intercept_[i])

        print("Top 10 positive features:")

        for index in top_indices:

            print(
                f"{features[index]:25s}"
                f"{weights[index]:.4f}"
            )

    examples = [
        "Agricultural fertilizer runoff increases "
        "phosphorus loading into Lake Erie.",

        "The dissolved oxygen concentration "
        "was measured at 7.5 mg/L."
    ]

    for text in examples:

        vector = vectorizer.transform([text])

        print("\n" + "=" * 50)

        print("INPUT:", text)

        print("\nRecognized features:")

        for index, value in zip(
            vector.indices,
            vector.data
        ):

            print(
                f"{features[index]:25s}"
                f"{value:.4f}"
            )

        print("\nFeature contributions per category:")

        for i, label in enumerate(classifier.classes_):

            contributions = (
                classifier.coef_[i, vector.indices]
                * vector.data
            )

            score = (
                contributions.sum()
                + classifier.intercept_[i]
            )

            print(f"\n{label}: logit={score:.4f}")

            for j in np.argsort(
                np.abs(contributions)
            )[::-1][:5]:

                print(
                    features[vector.indices[j]],
                    round(contributions[j], 4)
                )


if __name__ == "__main__":

    main()
