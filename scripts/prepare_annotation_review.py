import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

INPUT = (
    ROOT / "data/labeled/scientific_semantic_pilot.csv"
)

OUTPUT = (
    ROOT / "data/labeled/scientific_pilot_review.csv"
)


def main():

    with INPUT.open(
        "r",
        encoding="utf-8-sig"
    ) as file:

        rows = list(csv.DictReader(file))

    fields = [
        "sample_id",
        "chunk_id",
        "document_id",
        "title",
        "section",
        "text",
        "label",
        "review_notes"
    ]

    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)

    with OUTPUT.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()

        for index, row in enumerate(rows, 1):

            writer.writerow({
                "sample_id": index,
                "chunk_id": row["chunk_id"],
                "document_id": row["document_id"],
                "title": row["title"],
                "section": row["section"],
                "text": row["text"],
                "label": "",
                "review_notes": ""
            })

    print("Review samples:", len(rows))
    print("Saved to:", OUTPUT)


if __name__ == "__main__":
    main()