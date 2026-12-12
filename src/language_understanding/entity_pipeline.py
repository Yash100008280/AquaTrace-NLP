
import json
import hashlib
import time

from pathlib import Path
from collections import Counter

from src.language_understanding.entity_extractor import (
    HybridEntityExtractor
)


ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    ROOT / "data" / "processed" / "chunks.jsonl"
)

OUTPUT_FILE = (
    ROOT / "data" / "processed" / "entities.jsonl"
)


def create_mention_id(chunk_id, entity):

    identity = json.dumps(

        [
            chunk_id,
            entity["type"],
            entity["canonical"],
            entity["start"],
            entity["end"]
        ],

        ensure_ascii=False
    )

    return hashlib.sha256(
        identity.encode("utf-8")
    ).hexdigest()


def extract_dataset_entities():

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Missing chunks file: {INPUT_FILE}"
        )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    extractor = HybridEntityExtractor()

    type_counts = Counter()

    unique_entities = set()

    processed_chunks = 0

    total_mentions = 0

    start_time = time.perf_counter()

    temporary_file = OUTPUT_FILE.with_suffix(
        ".jsonl.tmp"
    )

    with INPUT_FILE.open(
        "r",
        encoding="utf-8"
    ) as input_file, temporary_file.open(
        "w",
        encoding="utf-8"
    ) as output_file:

        for line in input_file:

            if not line.strip():
                continue

            chunk = json.loads(line)

            text = chunk["text"]

            entities = extractor.extract(text)

            for entity in entities:

                entity["mention_id"] = (
                    create_mention_id(
                        chunk["chunk_id"],
                        entity
                    )
                )

                entity["chunk_id"] = (
                    chunk["chunk_id"]
                )

                entity["document_id"] = (
                    chunk["document_id"]
                )

                entity["source_path"] = (
                    chunk["source_path"]
                )

                entity["locator"] = (
                    chunk.get("locator")
                )

                entity["source_type"] = (
                    chunk.get("source_type")
                )

                output_file.write(

                    json.dumps(
                        entity,
                        ensure_ascii=False
                    )

                    + "\n"
                )

                type_counts[entity["type"]] += 1

                unique_entities.add(
                    (
                        entity["type"],
                        entity["canonical"]
                    )
                )

                total_mentions += 1

            processed_chunks += 1

            if processed_chunks % 25 == 0:

                print(
                    "Processed chunks:",
                    processed_chunks
                )

    temporary_file.replace(OUTPUT_FILE)

    elapsed = (
        time.perf_counter() - start_time
    )

    print("\n" + "=" * 60)

    print("ENTITY EXTRACTION SUMMARY")

    print("=" * 60)

    print("Processed chunks:", processed_chunks)

    print("Entity mentions:", total_mentions)

    print(
        "Unique canonical entities:",
        len(unique_entities)
    )

    print(
        "Processing time:",
        round(elapsed, 2),
        "seconds"
    )

    print("\nEntity type distribution:")

    for entity_type, count in (
        type_counts.most_common()
    ):

        print(f"{entity_type:20s}{count}")

    print("\nOutput:", OUTPUT_FILE)


if __name__ == "__main__":

    extract_dataset_entities()
