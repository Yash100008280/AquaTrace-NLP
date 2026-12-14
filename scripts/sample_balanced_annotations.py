import pandas as pd

from pathlib import Path


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

INPUT = (
    ROOT / "data/labeled/scientific_bulk_annotations.csv"
)

PILOT = (
    ROOT / "data/labeled/scientific_pilot_review_proposed.csv"
)

OUTPUT = (
    ROOT / "data/labeled/scientific_balanced_review.csv"
)

AUDIT = (
    ROOT / "data/labeled/scientific_balanced_sampling_audit.csv"
)

SAMPLES_PER_CLASS = 100

MAX_PER_DOCUMENT = 10

RANDOM_STATE = 42

LABELS = [
    "CAUSES_DRIVERS",
    "HEALTH_IMPACTS",
    "MONITORING_FORECASTING",
    "MITIGATION_POLICY",
    "WATER_QUALITY",
    "GENERAL_BACKGROUND"
]


# ==========================================
# SAMPLE ONE CATEGORY
# ==========================================

def sample_category(group):

    selected = []

    document_counts = {}

    priorities = [
        "CANDIDATE_LABEL",
        "AMBIGUOUS",
        "LOW_RELEVANCE"
    ]

    for status in priorities:

        candidates = group[
            group["annotation_status"] == status
        ].sample(
            frac=1,
            random_state=RANDOM_STATE
        )

        for _, row in candidates.iterrows():

            document_id = row["document_id"]

            count = document_counts.get(
                document_id, 0
            )

            # Limit samples from the same document
            if count >= MAX_PER_DOCUMENT:
                continue

            selected.append(row.to_dict())

            document_counts[document_id] = (
                count + 1
            )

            # Stop when the category target is reached
            if len(selected) >= SAMPLES_PER_CLASS:

                return pd.DataFrame(selected)

    return pd.DataFrame(selected)


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    # Check input files
    if not INPUT.exists():
        raise FileNotFoundError(INPUT)

    if not PILOT.exists():
        raise FileNotFoundError(PILOT)

    # Prevent accidental overwriting
    if OUTPUT.exists() or AUDIT.exists():

        raise FileExistsError(
            "Review or audit file already exists"
        )

    # Load datasets
    df = pd.read_csv(INPUT)

    pilot = pd.read_csv(PILOT)

    print("Original chunks:", len(df))

    # Remove duplicate chunks
    df = df.drop_duplicates(
        subset=["chunk_id"]
    )

    # Keep pilot samples separate
    df = df[
        ~df["chunk_id"].isin(pilot["chunk_id"])
    ].copy()

    print("Available chunks:", len(df))

    selected_groups = []

    # Sample each category
    print("\nCATEGORY SAMPLING")

    for label in LABELS:

        group = df[
            df["predicted_label"] == label
        ]

        sampled = sample_category(group)

        print(
            label,
            "Available:", len(group),
            "Selected:", len(sampled)
        )

        if not sampled.empty:

            selected_groups.append(sampled)

    if not selected_groups:

        raise ValueError(
            "No samples selected"
        )

    # Combine all categories
    balanced = pd.concat(
        selected_groups,
        ignore_index=True
    )

    # Shuffle to hide category ordering
    balanced = balanced.sample(
        frac=1,
        random_state=RANDOM_STATE
    ).reset_index(drop=True)

    # Add sample IDs
    balanced.insert(
        0,
        "sample_id",
        range(1, len(balanced) + 1)
    )

    # ======================================
    # DATASET ANALYSIS
    # ======================================

    print("\nSAMPLED CATEGORY DISTRIBUTION")

    print(
        balanced["predicted_label"]
        .value_counts()
    )

    print("\nANNOTATION STATUS")

    print(
        balanced["annotation_status"]
        .value_counts()
    )

    print("\nUNIQUE DOCUMENTS")

    print(
        balanced["document_id"].nunique()
    )

    print("\nCATEGORY VS ANNOTATION STATUS")

    print(
        pd.crosstab(
            balanced["predicted_label"],
            balanced["annotation_status"]
        ).to_string()
    )

    # ======================================
    # CREATE INDEPENDENT REVIEW DATASET
    # ======================================

    review_fields = [
        "sample_id",
        "chunk_id",
        "document_id",
        "source_path",
        "source_url",
        "title",
        "section",
        "text",
        "license"
    ]

    review = balanced[
        review_fields
    ].copy()

    # Keep labels empty until verification
    review["label"] = ""

    review["review_notes"] = ""

    review["review_status"] = "PENDING"

    # ======================================
    # VALIDATION
    # ======================================

    if review["chunk_id"].duplicated().any():

        raise ValueError(
            "Duplicate chunk IDs detected"
        )

    pilot_overlap = set(
        review["chunk_id"]
    ).intersection(
        set(pilot["chunk_id"])
    )

    if pilot_overlap:

        raise ValueError(
            "Pilot chunk overlap detected"
        )

    # ======================================
    # SAVE OUTPUT FILES
    # ======================================

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    balanced.to_csv(
        AUDIT,
        index=False,
        encoding="utf-8-sig"
    )

    review.to_csv(
        OUTPUT,
        index=False,
        encoding="utf-8-sig"
    )

    # ======================================
    # FINAL SUMMARY
    # ======================================

    print("\n" + "=" * 60)

    print("SAMPLING SUMMARY")

    print("=" * 60)

    print("Target samples:", SAMPLES_PER_CLASS * len(LABELS))

    print("Total selected:", len(review))

    print(
        "Unique chunks:",
        review["chunk_id"].nunique()
    )

    print(
        "Unique documents:",
        review["document_id"].nunique()
    )

    print(
        "Duplicate chunks:",
        review["chunk_id"].duplicated().sum()
    )

    print(
        "Pilot overlap:",
        len(pilot_overlap)
    )

    print("\nReview file:", OUTPUT)

    print("Audit file:", AUDIT)

    print("\nBalanced sampling completed successfully!")


if __name__ == "__main__":
    main()