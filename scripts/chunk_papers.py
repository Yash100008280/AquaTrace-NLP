import json
import hashlib
import re

from pathlib import Path
from collections import Counter


ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data/processed/scientific_sections.jsonl"

OUTPUT = ROOT / "data/processed/scientific_chunks.jsonl"

CHUNK_SIZE = 250
OVERLAP = 50
MIN_WORDS = 30

STRIDE = CHUNK_SIZE - OVERLAP

def chunk_text(text):

    words = text.split()

    chunks = []

    for start in range(0, len(words), STRIDE):

        end = min(
            start + CHUNK_SIZE,
            len(words)
        )

        chunk_words = words[start:end]

        if len(chunk_words) < MIN_WORDS:
            break

        chunks.append({
            "text": " ".join(chunk_words),
            "start_word": start,
            "end_word": end,
            "word_count": len(chunk_words)
        })

        if end == len(words):
            break

    return chunks

def generate_chunk_id(
    document_id,
    section_id,
    start_word,
    text
):

    content = (
        f"{document_id}|"
        f"{section_id}|"
        f"{start_word}|"
        f"{text}"
    )

    return hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()

def generate_text_hash(text):

    normalized = re.sub(
        r"\s+",
        " ",
        text.lower()
    ).strip()

    return hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()

def main():

    seen = set()

    category_counts = Counter()
    document_counts = Counter()

    total_sections = 0
    total_chunks = 0
    total_words = 0
    duplicates = 0

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with INPUT.open(
        "r",
        encoding="utf-8"
    ) as source, OUTPUT.open(
        "w",
        encoding="utf-8"
    ) as destination:

        for line in source:

            if not line.strip():
                continue

            section = json.loads(line)

            total_sections += 1

            chunks = chunk_text(
                section["text"]
            )

            for chunk in chunks:

                text = chunk["text"]

                text_hash = generate_text_hash(
                    text
                )

                if text_hash in seen:

                    duplicates += 1

                    continue

                seen.add(text_hash)

                chunk_id = generate_chunk_id(
                    section["document_id"],
                    section["section_id"],
                    chunk["start_word"],
                    text
                )

                record = {
                    "chunk_id": chunk_id,

                    "document_id": section[
                        "document_id"
                    ],

                    "section_id": section[
                        "section_id"
                    ],

                    "title": section["title"],

                    "section": section["section"],

                    "text": text,

                    "source_path": section[
                        "source_path"
                    ],

                    "source_url": section[
                        "source_url"
                    ],

                    "source_type": "xml",

                    "doi": section["doi"],

                    "license": section["license"],

                    "suggested_category": section[
                        "suggested_category"
                    ],

                    "start_word": chunk[
                        "start_word"
                    ],

                    "end_word": chunk[
                        "end_word"
                    ],

                    "word_count": chunk[
                        "word_count"
                    ],

                    "text_hash": text_hash
                }

                destination.write(
                    json.dumps(
                        record,
                        ensure_ascii=False
                    ) + "\n"
                )

                total_chunks += 1

                total_words += chunk[
                    "word_count"
                ]

                document_counts[
                    section["document_id"]
                ] += 1

                categories = section[
                    "suggested_category"
                ].split("|")

                category_counts.update(
                    categories
                )

    print("\nCHUNKING SUMMARY")

    print("Sections processed:", total_sections)
    print("Unique documents:", len(document_counts))
    print("Total chunks:", total_chunks)
    print("Duplicates removed:", duplicates)
    print("Total chunk words:", total_words)

    if total_chunks:

        print(
            "Average chunk words:",
            round(total_words / total_chunks, 2)
        )

    print("\nCATEGORY MATCH DISTRIBUTION")

    for category, count in category_counts.most_common():

        print(category, count)

    print("\nTOP 10 DOCUMENTS")

    for document, count in document_counts.most_common(10):

        print(document, count)

    print("\nSaved to:", OUTPUT)


if __name__ == "__main__":
    main()