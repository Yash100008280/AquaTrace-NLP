
import json

from pathlib import Path

from src.preprocessing.normalizer import normalize_text
from src.preprocessing.chunker import chunk_text


ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    ROOT / "data" / "processed" / "documents.jsonl"
)

OUTPUT_FILE = (
    ROOT / "data" / "processed" / "chunks.jsonl"
)


def preprocess_documents():

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            "Run Phase 2 ingestion first."
        )

    total_chunks = 0

    temp_file = OUTPUT_FILE.with_suffix(".tmp")

    with INPUT_FILE.open(
        encoding="utf-8"
    ) as source, temp_file.open(
        "w", encoding="utf-8"
    ) as output:

        for line in source:

            if not line.strip():
                continue

            document = json.loads(line)

            original_text = document["text"]

            text = normalize_text(original_text)

            if not text:
                continue

            if document["source_type"] == "csv":

                chunks = [{
                    "text": text,
                    "start_word": 0,
                    "end_word": len(text.split())
                }]

            else:

                chunks = chunk_text(
                    text,
                    chunk_size=256,
                    overlap=40
                )

            for index, chunk in enumerate(chunks):

                record = {
                    "chunk_id": (
                        f"{document['document_id']}"
                        f":chunk:{index}"
                    ),
                    "document_id": document["document_id"],
                    "text": chunk["text"],
                    "source_type": document["source_type"],
                    "source_path": document["source_path"],
                    "locator": document["locator"],
                    "metadata": document["metadata"],
                    "start_word": chunk["start_word"],
                    "end_word": chunk["end_word"]
                }

                output.write(
                    json.dumps(
                        record,
                        ensure_ascii=False
                    ) + "\n"
                )

                total_chunks += 1

    temp_file.replace(OUTPUT_FILE)

    print(f"Generated {total_chunks} chunks")


if __name__ == "__main__":

    preprocess_documents()
