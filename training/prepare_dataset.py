import csv
import json
import random

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data/processed/chunks.jsonl"

OUTPUT = ROOT / "data/labeled/classification_v3.csv"

OLD_ANNOTATIONS = (
    ROOT / "data/labeled/classification_v2_sampled.csv"
)

MAX_CHUNKS_PER_SOURCE = 15

RANDOM_SEED = 42


def main():

    if OUTPUT.exists():
        raise FileExistsError(
            "Annotation file already exists. "
            "Avoid overwriting existing labels."
        )

    with INPUT.open(encoding="utf-8") as file:

        chunks = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    random.Random(42).shuffle(chunks)

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fields = [
        "chunk_id",
        "document_id",
        "source_path",
        "text",
        "label"
    ]

    with OUTPUT.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()

        for chunk in chunks[:600]:

            writer.writerow({
                "chunk_id": chunk["chunk_id"],
                "document_id": chunk["document_id"],
                "source_path": chunk["source_path"],
                "text": chunk["text"],
                "label": ""
            })

    print("Annotation dataset created:", OUTPUT)


if __name__ == "__main__":
    main()