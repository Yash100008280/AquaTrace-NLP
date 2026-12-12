
from pathlib import Path
import hashlib
import json

from src.ingestion.loader import (
    load_document,
    PARSERS
)


ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = ROOT / "data" / "raw"

OUTPUT_FILE = (
    ROOT / "data" / "processed" / "documents.jsonl"
)


def get_existing_ids() -> set[str]:

    existing_ids = set()

    if OUTPUT_FILE.exists():

        with OUTPUT_FILE.open(
            encoding="utf-8"
        ) as file:

            for line in file:

                if line.strip():
                    record = json.loads(line)

                    existing_ids.add(
                        record["document_id"]
                    )

    return existing_ids


def ingest_documents():

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    existing_ids = get_existing_ids()

    added = 0
    duplicates = 0
    failed = 0

    with OUTPUT_FILE.open(
        "a",
        encoding="utf-8"
    ) as output:

        for path in sorted(RAW_DIR.rglob("*")):

            if not path.is_file():
                continue

            if path.suffix.lower() not in PARSERS:
                continue

            try:

                documents = load_document(str(path))

                if not documents:
                    print(f"WARNING: No text in {path.name}")

                for doc in documents:

                    if doc.document_id in existing_ids:

                        duplicates += 1
                        continue

                    doc.source_path = (
                        path.relative_to(ROOT).as_posix()
                    )

                    output.write(
                        json.dumps(
                            doc.to_dict(),
                            ensure_ascii=False
                        ) + "\n"
                    )

                    existing_ids.add(doc.document_id)

                    added += 1

                print(f"Processed: {path.name}")

            except Exception as error:

                failed += 1

                print(
                    f"FAILED: {path.name} — {error}"
                )

    print("\nIngestion summary")
    print(f"New segments: {added}")
    print(f"Duplicate segments skipped: {duplicates}")
    print(f"Failed files: {failed}")


if __name__ == "__main__":

    ingest_documents()
