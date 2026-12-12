
import pytest

from src.preprocessing.normalizer import normalize_text
from src.preprocessing.tokenizer import tokenize
from src.preprocessing.chunker import chunk_text
from src.preprocessing.deduplication import (
    find_near_duplicates
)


def test_normalization():

    assert normalize_text("  Lake \n Erie  ") == "Lake Erie"


def test_scientific_tokenization():

    tokens = tokenize(
        "0.08 mg/L chlorophyll-a 2025-07-01"
    )

    assert "0.08" in tokens
    assert "mg/l" in tokens
    assert "chlorophyll-a" in tokens
    assert "2025-07-01" in tokens


def test_negation_preserved():

    assert "not" in tokenize("Water is not toxic")


def test_chunk_overlap():

    chunks = chunk_text(
        "one two three four five six",
        chunk_size=4,
        overlap=2
    )

    assert len(chunks) == 2

    assert chunks[0]["text"] == "one two three four"

    assert chunks[1]["text"] == "three four five six"


def test_invalid_overlap():

    with pytest.raises(ValueError):

        chunk_text(
            "Lake Erie",
            chunk_size=4,
            overlap=4
        )


def test_near_duplicate_detection():

    documents = [
        {
            "document_id": "a",
            "text": "Phosphorus causes algal blooms."
        },
        {
            "document_id": "b",
            "text": "Phosphorus causes algal blooms."
        }
    ]

    results = find_near_duplicates(documents)

    assert len(results) == 1

    assert results[0]["similarity"] == pytest.approx(1.0)
