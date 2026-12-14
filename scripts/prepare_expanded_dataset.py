
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.utils.class_weight import compute_class_weight


ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data/labeled/scientific_training_candidates.csv"

OUTPUT = ROOT / "data/labeled/expanded"

LABELS = [
    "CAUSES_DRIVERS",
    "HEALTH_IMPACTS",
    "MONITORING_FORECASTING",
    "MITIGATION_POLICY",
    "WATER_QUALITY",
    "GENERAL_BACKGROUND",
]

LABEL2ID = {
    label: i for i, label in enumerate(LABELS)
}

RANDOM_STATE = 42


def find_best_split(df):

    overall_distribution = (
        df["label"]
        .value_counts(normalize=True)
        .reindex(LABELS, fill_value=0)
    )

    best_score = float("inf")
    best_split = None

    outer = GroupShuffleSplit(
        n_splits=200,
        test_size=0.30,
        random_state=RANDOM_STATE,
    )

    for train_idx, temp_idx in outer.split(
        df,
        groups=df["document_id"],
    ):

        train = df.iloc[train_idx]
        temp = df.iloc[temp_idx]

        if set(train["label"]) != set(LABELS):
            continue

        inner = GroupShuffleSplit(
            n_splits=20,
            test_size=0.50,
            random_state=RANDOM_STATE,
        )

        for val_idx, test_idx in inner.split(
            temp,
            groups=temp["document_id"],
        ):

            val = temp.iloc[val_idx]
            test = temp.iloc[test_idx]

            splits = [train, val, test]

            if any(
                set(part["label"]) != set(LABELS)
                for part in splits
            ):
                continue

            score = 0.0

            for part, target in zip(
                splits, [0.70, 0.15, 0.15]
            ):

                size_error = abs(
                    len(part) / len(df) - target
                )

                distribution = (
                    part["label"]
                    .value_counts(normalize=True)
                    .reindex(LABELS, fill_value=0)
                )

                distribution_error = (
                    distribution - overall_distribution
                ).abs().sum()

                score += (
                    3 * size_error
                    + distribution_error
                )

            if score < best_score:

                best_score = score

                best_split = (
                    train.copy(),
                    val.copy(),
                    test.copy(),
                )

    if best_split is None:
        raise ValueError(
            "No valid document-level split found."
        )

    return best_split


def main():

    df = pd.read_csv(
        INPUT,
        keep_default_na=False,
    )

    if df["chunk_id"].duplicated().any():
        raise ValueError("Duplicate chunk IDs")

    if df["text"].str.strip().eq("").any():
        raise ValueError("Empty passages")

    if df["document_id"].str.strip().eq("").any():
        raise ValueError("Missing document IDs")

    if set(df["label"]) != set(LABELS):
        raise ValueError("Unexpected category labels")

    if not df["review_status"].eq("AI_PROPOSED").all():
        raise ValueError("Unexpected annotation status")

    df["labels"] = df["label"].map(LABEL2ID)

    train, val, test = find_best_split(df)

    splits = {
        "train": train,
        "val": val,
        "test": test,
    }

    # Check document and chunk leakage
    for first, second in [
        ("train", "val"),
        ("train", "test"),
        ("val", "test"),
    ]:

        for column in ["document_id", "chunk_id"]:

            overlap = (
                set(splits[first][column])
                & set(splits[second][column])
            )

            if overlap:
                raise ValueError(
                    f"Leakage: {first}/{second}: {column}"
                )

    if sum(map(len, splits.values())) != len(df):
        raise ValueError("Missing split records")

    # Compute class weights using training data only
    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(LABELS)),
        y=train["labels"].to_numpy(),
    )

    class_weights = {
        label: float(weights[i])
        for i, label in enumerate(LABELS)
    }

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 60)
    print("EXPANDED DATASET SUMMARY")
    print("=" * 60)

    print(f"Total samples: {len(df)}")
    print(f"Unique documents: {df['document_id'].nunique()}")

    for name, part in splits.items():

        part.to_csv(
            OUTPUT / f"{name}.csv",
            index=False,
            encoding="utf-8-sig",
        )

        print(f"\n{name.upper()}")
        print(f"Samples: {len(part)}")
        print(f"Documents: {part['document_id'].nunique()}")
        print(part["label"].value_counts().to_string())

    print("\nCLASS WEIGHTS")

    for label, weight in class_weights.items():
        print(f"{label}: {weight:.4f}")

    metadata = {
        "total_samples": len(df),
        "unique_documents": int(
            df["document_id"].nunique()
        ),
        "label2id": LABEL2ID,
        "class_weights": class_weights,
        "class_weights_array": weights.tolist(),
        "split_sizes": {
            name: len(part)
            for name, part in splits.items()
        },
        "annotation_type": "AI_PROPOSED",
        "human_verified": False,
        "random_state": RANDOM_STATE,
        "document_leakage": 0,
        "chunk_leakage": 0,
    }

    with open(
        OUTPUT / "dataset_metadata.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(metadata, file, indent=4)

    print("\nDocument leakage: 0")
    print("Chunk leakage: 0")
    print("All six classes present in every split: True")
    print(f"Saved to: {OUTPUT}")
    print("Dataset preparation completed.")


if __name__ == "__main__":
    main()
