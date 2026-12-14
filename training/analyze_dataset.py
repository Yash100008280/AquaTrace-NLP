import json
import pandas as pd

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data/processed/chunks.jsonl"


def main():

    with INPUT.open(encoding="utf-8") as file:

        chunks = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    df = pd.DataFrame(chunks)

    print("\nTOTAL CHUNKS")

    print(len(df))

    print("\nUNIQUE SOURCE FILES")

    print(df["source_path"].nunique())

    print("\nSOURCE TYPE DISTRIBUTION")

    print(df["source_type"].value_counts())

    print("\nCHUNKS PER SOURCE")

    print(df["source_path"].value_counts())

    print("\nAVERAGE WORD COUNT")

    print(
        df["text"].str.split().str.len().mean()
    )

    print("\nEXACT DUPLICATE CHUNKS")

    print(df["text"].duplicated().sum())


if __name__ == "__main__":

    main()