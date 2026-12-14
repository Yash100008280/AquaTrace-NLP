import pandas as pd

from pathlib import Path
from math import ceil


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

INPUT = (
    ROOT / "data/labeled/scientific_balanced_review.csv"
)

OUTPUT = (
    ROOT / "data/labeled/annotation_batches"
)

BATCH_SIZE = 50


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    if not INPUT.exists():
        raise FileNotFoundError(INPUT)

    df = pd.read_csv(
        INPUT,
        keep_default_na=False
    )

    if df.empty:
        raise ValueError("Review dataset is empty")

    if df["chunk_id"].duplicated().any():
        raise ValueError("Duplicate chunk IDs detected")

    total_samples = len(df)

    total_batches = ceil(
        total_samples / BATCH_SIZE
    )

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    # Prevent overwriting existing annotations
    if list(OUTPUT.glob("batch_*.csv")):
        raise FileExistsError(
            "Annotation batches already exist"
        )

    print("Total samples:", total_samples)
    print("Batch size:", BATCH_SIZE)
    print("Total batches:", total_batches)

    manifest = []

    # ======================================
    # CREATE BATCHES
    # ======================================

    for index in range(total_batches):

        start = index * BATCH_SIZE

        end = min(
            start + BATCH_SIZE,
            total_samples
        )

        batch = df.iloc[start:end].copy()

        batch_number = index + 1

        filename = (
            f"batch_{batch_number:02d}.csv"
        )

        destination = OUTPUT / filename

        batch.to_csv(
            destination,
            index=False,
            encoding="utf-8-sig"
        )

        manifest.append({
            "batch_id": batch_number,
            "filename": filename,
            "samples": len(batch),
            "first_sample_id": batch["sample_id"].iloc[0],
            "last_sample_id": batch["sample_id"].iloc[-1],
            "status": "PENDING"
        })

        print(
            filename,
            "Samples:", len(batch)
        )

    # ======================================
    # SAVE MANIFEST
    # ======================================

    manifest_df = pd.DataFrame(manifest)

    manifest_df.to_csv(
        OUTPUT / "manifest.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # ======================================
    # VALIDATION
    # ======================================

    reconstructed = pd.concat(
        [
            pd.read_csv(
                OUTPUT / item["filename"],
                keep_default_na=False
            )
            for item in manifest
        ],
        ignore_index=True
    )

    if len(reconstructed) != total_samples:
        raise ValueError("Sample count mismatch")

    if reconstructed["chunk_id"].duplicated().any():
        raise ValueError("Duplicate batch samples")

    if not reconstructed.equals(
        df.reset_index(drop=True)
    ):
        raise ValueError("Batch reconstruction mismatch")

    print("\n" + "=" * 50)

    print("BATCH PREPARATION SUMMARY")

    print("=" * 50)

    print("Total batches:", total_batches)

    print("Total samples:", len(reconstructed))

    print(
        "Unique chunks:",
        reconstructed["chunk_id"].nunique()
    )

    print("Reconstruction verified: True")

    print("Saved to:", OUTPUT)

    print("\nBatch preparation completed!")


if __name__ == "__main__":
    main()