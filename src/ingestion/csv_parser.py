
from pathlib import Path
import hashlib
import pandas as pd

from src.ingestion.schema import Document


def parse_csv(file_path: str) -> list[Document]:

    path = Path(file_path)
    documents = []

    file_hash = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    row_number = 0

    for batch in pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        chunksize=1000
    ):

        for row in batch.to_dict(
            orient="records"
        ):

            row_number += 1

            clean_row = {
                str(key): str(value).strip()
                for key, value in row.items()
                if str(value).strip()
            }

            if not clean_row:
                continue

            text = "; ".join(
                f"{key}: {value}"
                for key, value in clean_row.items()
            )

            document = Document(
                document_id=f"{file_hash}:row:{row_number}",
                text=text,
                source_type="csv",
                source_path=str(path),
                locator=f"row:{row_number}",
                metadata={
                    "row_number": row_number,
                    "file_hash": file_hash,
                    "original_record": row
                }
            )

            documents.append(document)

    return documents
