from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data/labeled/scientific_review_merged.csv"

OUTPUT = ROOT / "data/labeled/scientific_human_review.csv"

SAMPLES_PER_CLASS = 20
RANDOM_STATE = 42

LABELS = [
    "CAUSES_DRIVERS",
    "HEALTH_IMPACTS",
    "MONITORING_FORECASTING",
    "MITIGATION_POLICY",
    "WATER_QUALITY",
    "GENERAL_BACKGROUND",
]


def main():

    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)

    df = pd.read_csv(
        INPUT,
        keep_default_na=False,
    )

    selected = []

    # Stratified random sampling
    for label in LABELS:

        group = df[df["label"] == label]

        sample = group.sample(
            n=min(SAMPLES_PER_CLASS, len(group)),
            random_state=RANDOM_STATE,
        )

        selected.append(sample)

    # Include all uncertain passages
    uncertain = df[
        df["label"] == "UNCERTAIN"
    ].copy()

    selected.append(uncertain)

    review = pd.concat(
        selected,
        ignore_index=True,
    )

    # Randomize review order
    review = review.sample(
        frac=1,
        random_state=RANDOM_STATE,
    ).reset_index(drop=True)

    # Preserve AI-generated annotations
    review = review.rename(
        columns={
            "label": "ai_label",
            "review_notes": "ai_review_notes",
        }
    )

    # Add human annotation fields
    review["human_label"] = ""
    review["human_notes"] = ""
    review["human_review_status"] = "PENDING"

    if review["chunk_id"].duplicated().any():
        raise ValueError("Duplicate chunks found")

    review.to_csv(
        OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    print("=" * 50)
    print("HUMAN REVIEW PREPARATION")
    print("=" * 50)

    print(f"Total source passages: {len(df)}")
    print(f"Selected passages: {len(review)}")

    print("\nAI label distribution:")
    print(review["ai_label"].value_counts())

    print(
        "\nUnique documents:",
        review["document_id"].nunique(),
    )

    print("\nHuman review status:")
    print(review["human_review_status"].value_counts())

    print(f"\nSaved to: {OUTPUT}")


if __name__ == "__main__":
    main()