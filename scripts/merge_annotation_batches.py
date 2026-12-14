from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

BATCH_DIR = ROOT / "data/labeled/annotation_batches"

ORIGINAL = ROOT / "data/labeled/scientific_balanced_review.csv"

OUTPUT_DIR = ROOT / "data/labeled"

EXPECTED_BATCHES = 12
EXPECTED_ROWS = 600
BATCH_SIZE = 50

VALID_LABELS = {
    "CAUSES_DRIVERS",
    "HEALTH_IMPACTS",
    "MONITORING_FORECASTING",
    "MITIGATION_POLICY",
    "WATER_QUALITY",
    "GENERAL_BACKGROUND",
}

ALLOWED_LABELS = VALID_LABELS | {
    "UNCERTAIN",
    "EXCLUDE",
}

ANNOTATION_COLUMNS = {
    "label",
    "review_notes",
    "review_status",
}


def main():

    files = sorted(
        BATCH_DIR.glob("batch_*_annotated.csv")
    )

    if len(files) != EXPECTED_BATCHES:
        raise ValueError(
            f"Expected 12 batches, found {len(files)}"
        )

    batches = []

    for file in files:

        df = pd.read_csv(
            file,
            keep_default_na=False,
        )

        if len(df) != BATCH_SIZE:
            raise ValueError(
                f"Incorrect row count: {file.name}"
            )

        print(f"Loaded {file.name}: {len(df)} rows")

        batches.append(df)

    merged = pd.concat(
        batches,
        ignore_index=True,
    )

    merged = merged.sort_values(
        "sample_id"
    ).reset_index(drop=True)

    # Validate total number of rows
    if len(merged) != EXPECTED_ROWS:
        raise ValueError("Incorrect total row count")

    # Validate unique identifiers
    if merged["chunk_id"].duplicated().any():
        raise ValueError("Duplicate chunk IDs found")

    if merged["sample_id"].duplicated().any():
        raise ValueError("Duplicate sample IDs found")

    if merged["sample_id"].tolist() != list(
        range(1, EXPECTED_ROWS + 1)
    ):
        raise ValueError("Missing or invalid sample IDs")

    # Validate category labels
    invalid_labels = (
        set(merged["label"]) - ALLOWED_LABELS
    )

    if invalid_labels:
        raise ValueError(
            f"Invalid labels: {invalid_labels}"
        )

    # Validate review notes
    if merged["review_notes"].str.strip().eq("").any():
        raise ValueError("Missing review notes")

    # Validate annotation status
    if not merged["review_status"].eq(
        "AI_PROPOSED"
    ).all():
        raise ValueError("Unexpected review status")

    # Compare against original dataset
    original = pd.read_csv(
        ORIGINAL,
        keep_default_na=False,
    )

    original = original.sort_values(
        "sample_id"
    ).reset_index(drop=True)

    preserved_columns = [
        column
        for column in original.columns
        if column not in ANNOTATION_COLUMNS
    ]

    if not merged[preserved_columns].equals(
        original[preserved_columns]
    ):
        raise ValueError(
            "Original text or metadata was modified"
        )

    # Separate annotation groups
    candidates = merged[
        merged["label"].isin(VALID_LABELS)
    ].copy()

    uncertain = merged[
        merged["label"] == "UNCERTAIN"
    ].copy()

    excluded = merged[
        merged["label"] == "EXCLUDE"
    ].copy()

    # Output datasets
    outputs = {
        "scientific_review_merged.csv": merged,
        "scientific_training_candidates.csv": candidates,
        "scientific_uncertain.csv": uncertain,
        "scientific_excluded.csv": excluded,
    }

    # Prevent accidental overwrite
    for filename in outputs:
        if (OUTPUT_DIR / filename).exists():
            raise FileExistsError(filename)

    for filename, dataframe in outputs.items():

        dataframe.to_csv(
            OUTPUT_DIR / filename,
            index=False,
            encoding="utf-8-sig",
        )

    print("\n" + "=" * 50)
    print("ANNOTATION MERGE SUMMARY")
    print("=" * 50)

    print(f"Total batches: {len(files)}")
    print(f"Total passages: {len(merged)}")
    print(f"Training candidates: {len(candidates)}")
    print(f"Uncertain passages: {len(uncertain)}")
    print(f"Excluded passages: {len(excluded)}")

    print("\nCandidate class distribution:")

    print(candidates["label"].value_counts())

    print(
        "\nUnique scientific documents:",
        candidates["document_id"].nunique(),
    )

    print("\nDuplicate chunk IDs: 0")
    print("Original text and metadata preserved: True")
    print("All annotations remain AI_PROPOSED")
    print("\nMerge completed successfully.")


if __name__ == "__main__":
    main()
