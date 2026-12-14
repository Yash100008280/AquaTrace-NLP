import csv
import json
import time

from pathlib import Path
from collections import Counter

from sentence_transformers import SentenceTransformer

from scripts.annotate_semantic import (
    MODEL_NAME,
    DEVICE,
    build_prototypes,
    classify_chunk
)


ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data/processed/scientific_chunks.jsonl"

OUTPUT = ROOT / "data/labeled/scientific_bulk_annotations.csv"

MAX_CHUNKS = None

FIELDS = [
    "chunk_id",
    "document_id",
    "source_path",
    "source_url",
    "title",
    "section",
    "text",
    "license",
    "suggested_category",
    "predicted_label",
    "similarity",
    "second_label",
    "second_similarity",
    "margin",
    "annotation_status",
    "scores",
    "label"
]


def load_processed_ids():

    if not OUTPUT.exists():
        return set()

    with OUTPUT.open(
        "r",
        encoding="utf-8-sig"
    ) as file:

        return {
            row["chunk_id"]
            for row in csv.DictReader(file)
        }


def main():

    start_time = time.perf_counter()

    print("Device:", DEVICE)

    model = SentenceTransformer(
        MODEL_NAME,
        device=DEVICE,
        local_files_only=True
    )

    labels, prototypes = build_prototypes(model)

    print("Prototype shape:", prototypes.shape)

    with INPUT.open(
        "r",
        encoding="utf-8"
    ) as file:

        chunks = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    processed_ids = load_processed_ids()

    pending = [
        chunk
        for chunk in chunks
        if chunk["chunk_id"] not in processed_ids
    ]

    if MAX_CHUNKS is not None:

        pending = pending[:MAX_CHUNKS]

    print("Total chunks:", len(chunks))

    print("Already processed:", len(processed_ids))

    print("Pending:", len(pending))

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    new_file = (
        not OUTPUT.exists()
        or OUTPUT.stat().st_size == 0
    )

    with OUTPUT.open(
        "a",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=FIELDS
        )

        if new_file:
            writer.writeheader()

        for index, chunk in enumerate(
            pending,
            1
        ):

            result = classify_chunk(
                model,
                chunk["text"],
                labels,
                prototypes
            )

            record = {
                key: chunk[key]
                for key in FIELDS
                if key in chunk
            }

            record.update(result)

            record["label"] = ""

            writer.writerow(record)

            file.flush()

            if index % 100 == 0 or index == len(pending):

                elapsed = (
                    time.perf_counter() - start_time
                )

                print(
                    f"[{index}/{len(pending)}]",
                    f"Elapsed: {elapsed:.1f}s"
                )

    with OUTPUT.open(
        "r",
        encoding="utf-8-sig"
    ) as file:

        rows = list(csv.DictReader(file))

    category_counts = Counter(
        row["predicted_label"]
        for row in rows
    )

    status_counts = Counter(
        row["annotation_status"]
        for row in rows
    )

    print("\nCATEGORY DISTRIBUTION")

    for label, count in category_counts.most_common():

        print(label, count)

    print("\nANNOTATION STATUS")

    for status, count in status_counts.most_common():

        print(status, count)

    elapsed = time.perf_counter() - start_time

    print("\nBULK ANNOTATION SUMMARY")

    print("Total annotated:", len(rows))

    print("Execution time:", round(elapsed, 2), "seconds")

    print("Saved to:", OUTPUT)


if __name__ == "__main__":
    main()