
import json
import hashlib
import time

from pathlib import Path
from collections import Counter

from src.language_understanding.fact_extractor import (
    ScientificFactExtractor
)
from src.language_understanding.csv_fact_extractor import (
    extract_csv_facts
)


ROOT = Path(__file__).resolve().parents[2]


INPUT_FILE = (
    ROOT / "data" / "processed" / "chunks.jsonl"
)


OUTPUT_FILE = (
    ROOT / "data" / "processed" / "facts.jsonl"
)


def create_fact_id(chunk_id, fact):

    identity = json.dumps(

        [

            chunk_id,

            fact["parameter"],

            fact["start"],

            fact["end"]
        ],

        ensure_ascii=False
    )

    return hashlib.sha256(
        identity.encode("utf-8")
    ).hexdigest()


def main():

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Missing input: {INPUT_FILE}"
        )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    extractor = ScientificFactExtractor(
        use_transformer=False
    )

    parameter_counts = Counter()

    context_counts = Counter()

    source_counts = Counter()

    processed_chunks = 0

    total_facts = 0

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

            if chunk.get("source_type") == "csv":
                facts = extract_csv_facts(chunk)
            else:
                facts = extractor.extract(chunk["text"])

            for fact in facts:

                fact["fact_id"] = create_fact_id(
                    chunk["chunk_id"],
                    fact
                )

                fact["chunk_id"] = chunk["chunk_id"]

                fact["document_id"] = (
                    chunk["document_id"]
                )

                fact["source_path"] = (
                    chunk["source_path"]
                )

                fact["source_type"] = (
                    chunk.get("source_type")
                )

                fact["locator"] = (
                    chunk.get("locator")
                )

                output_file.write(

                    json.dumps(
                        fact,
                        ensure_ascii=False
                    )

                    + "\n"
                )

                parameter_counts[
                    fact["parameter"]
                ] += 1

                source_counts[
                    fact["source_type"]
                ] += 1

                context_counts[
                    "location_" + fact["location_status"]
                ] += 1

                context_counts[
                    "date_" + fact["date_status"]
                ] += 1

                total_facts += 1

            processed_chunks += 1

            if processed_chunks % 100 == 0:

                print(
                    "Processed chunks:",
                    processed_chunks
                )

    temporary_file.replace(OUTPUT_FILE)

    elapsed = time.perf_counter() - start_time

    print("\nSCIENTIFIC EXTRACTION SUMMARY")

    print("Processed chunks:", processed_chunks)

    print("Measurement candidates:", total_facts)

    print(
        "Processing time:",
        round(elapsed, 2),
        "seconds"
    )

    print("\nParameter distribution:")

    for parameter, count in (
        parameter_counts.most_common()
    ):

        print(f"{parameter:25s}{count}")

    print("\nSource distribution:")

    for source, count in (
        source_counts.most_common()
    ):

        print(source, count)

    print("\nContext completeness:")

    for status, count in (
        context_counts.most_common()
    ):

        print(status, count)

    print("\nOutput:", OUTPUT_FILE)


if __name__ == "__main__":

    main()
