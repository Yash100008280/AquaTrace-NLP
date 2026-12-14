
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.optimize import (
    milp,
    Bounds,
    LinearConstraint,
)

from src.language_understanding.labels import LABEL2ID


ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "data" / "labeled"

INPUT = DIRECTORY / "classification_v3_sampled.csv"

SPLIT_NAMES = ["train", "validation", "test"]

RATIOS = np.array([0.70, 0.15, 0.15])


def optimize_group_split(df):

    classes = list(LABEL2ID)

    # Count examples of each class per source
    counts = pd.crosstab(
        df["source_path"],
        df["label"]
    ).reindex(
        columns=classes,
        fill_value=0
    )

    groups = counts.index.tolist()

    matrix = counts.to_numpy(dtype=float)

    n_groups = len(groups)
    n_classes = len(classes)
    n_splits = len(SPLIT_NAMES)

    print("\nSource coverage per class:")

    coverage = (counts > 0).sum(axis=0)

    print(coverage)

    if (coverage < 3).any():

        raise ValueError(
            "Each class requires at least "
            "three independent source groups."
        )

    # Binary variables for source assignments
    n_binary = n_groups * n_splits

    # Additional variables for balance deviations
    n_deviation = n_splits * (n_classes + 1)

    n_variables = n_binary + n_deviation

    objective = np.zeros(n_variables)

    integrality = np.zeros(n_variables)

    integrality[:n_binary] = 1

    lower_bounds = np.zeros(n_variables)

    upper_bounds = np.full(
        n_variables,
        np.inf
    )

    upper_bounds[:n_binary] = 1

    rows = []
    lower = []
    upper = []

    def assignment_index(group, split):

        return group * n_splits + split

    def add_constraint(row, low, high):

        rows.append(row)
        lower.append(low)
        upper.append(high)

    # Constraint 1:
    # Each source belongs to exactly one split

    for g in range(n_groups):

        row = np.zeros(n_variables)

        for s in range(n_splits):

            row[assignment_index(g, s)] = 1

        add_constraint(row, 1, 1)

    # Constraint 2:
    # Every class must appear in every split

    for s in range(n_splits):

        for c in range(n_classes):

            row = np.zeros(n_variables)

            for g in range(n_groups):

                row[assignment_index(g, s)] = (
                    matrix[g, c]
                )

            add_constraint(row, 1, np.inf)

    # Constraint 3:
    # Minimize deviations from target distributions

    group_sizes = matrix.sum(axis=1)

    class_totals = matrix.sum(axis=0)

    deviation_index = n_binary

    for s in range(n_splits):

        metrics = [
            (group_sizes, len(df))
        ]

        metrics.extend(
            (matrix[:, c], class_totals[c])
            for c in range(n_classes)
        )

        for values, total in metrics:

            target = RATIOS[s] * total

            row = np.zeros(n_variables)

            for g in range(n_groups):

                row[assignment_index(g, s)] = (
                    values[g]
                )

            # Actual count - target <= deviation

            positive = row.copy()

            positive[deviation_index] = -1

            add_constraint(
                positive,
                -np.inf,
                target
            )

            # Target - actual count <= deviation

            negative = -row

            negative[deviation_index] = -1

            add_constraint(
                negative,
                -np.inf,
                -target
            )

            objective[deviation_index] = (
                1.0 / max(total, 1)
            )

            deviation_index += 1

    print("\nOptimizing source assignments...")

    result = milp(
        c=objective,
        integrality=integrality,
        bounds=Bounds(
            lower_bounds,
            upper_bounds
        ),
        constraints=LinearConstraint(
            np.vstack(rows),
            np.array(lower),
            np.array(upper)
        ),
        options={"time_limit": 60}
    )

    if not result.success:

        raise ValueError(
            "Could not obtain an optimal grouped split. "
            f"Solver status: {result.message}"
        )

    assignments = result.x[:n_binary].reshape(
        n_groups,
        n_splits
    )

    splits = {}

    for s, name in enumerate(SPLIT_NAMES):

        selected_groups = [
            groups[g]
            for g in range(n_groups)
            if assignments[g, s] > 0.5
        ]

        splits[name] = df[
            df["source_path"].isin(selected_groups)
        ].copy().reset_index(drop=True)

    return splits


def validate_splits(splits, original_size):

    expected_classes = set(LABEL2ID)

    seen_sources = set()
    seen_texts = set()

    total = 0

    for name, split in splits.items():

        missing = expected_classes - set(
            split["label"]
        )

        if missing:

            raise ValueError(
                f"{name} missing classes: {missing}"
            )

        sources = set(split["source_path"])

        texts = set(split["text"])

        if seen_sources.intersection(sources):

            raise ValueError(
                f"Source leakage detected in {name}"
            )

        if seen_texts.intersection(texts):

            raise ValueError(
                f"Text leakage detected in {name}"
            )

        seen_sources.update(sources)

        seen_texts.update(texts)

        total += len(split)

    if total != original_size:

        raise ValueError(
            "Some examples were lost during splitting."
        )

    print("\nAll split validation checks passed.")


def main():

    if not INPUT.exists():

        raise FileNotFoundError(INPUT)

    df = pd.read_csv(
        INPUT,
        dtype={
            "label": "string",
            "text": "string",
            "source_path": "string"
        }
    )

    print("Total examples:", len(df))

    df["label"] = (
        df["label"]
        .fillna("")
        .str.strip()
    )

    df = df.dropna(
        subset=["text", "source_path"]
    )

    df = df[df["text"].str.strip() != ""]

    df = df[df["source_path"].str.strip() != ""]

    df = df[df["label"].isin(LABEL2ID)]

    df = df.drop_duplicates(
        subset=["text"]
    ).reset_index(drop=True)

    if df.empty:

        raise ValueError(
            "No valid labeled examples found."
        )

    df["labels"] = (
        df["label"]
        .map(LABEL2ID)
        .astype(int)
    )

    print("Valid labeled examples:", len(df))

    print("\nClass distribution:")

    print(df["label"].value_counts())

    splits = optimize_group_split(df)

    validate_splits(splits, len(df))

    for name, split in splits.items():

        output = DIRECTORY / f"{name}.csv"

        split.to_csv(
            output,
            index=False
        )

        print(f"\n{'=' * 40}")

        print(name.upper())

        print("Examples:", len(split))

        print(
            "Percentage:",
            round(len(split) / len(df) * 100, 2)
        )

        print(
            "Independent sources:",
            split["source_path"].nunique()
        )

        print("\nClass distribution:")

        print(split["label"].value_counts())

        print("\nSource documents:")

        print(
            split["source_path"].unique()
        )

        print("\nSaved:", output)

    print("\nDataset splitting completed.")


if __name__ == "__main__":

    main()
