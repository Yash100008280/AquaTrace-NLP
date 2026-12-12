
from pathlib import Path
import hashlib
import pymupdf

from src.ingestion.schema import Document


def parse_pdf(file_path: str) -> list[Document]:

    path = Path(file_path)
    documents = []

    file_hash = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    with pymupdf.open(path) as pdf:

        metadata = pdf.metadata or {}

        for page_number, page in enumerate(pdf, start=1):

            text = page.get_text(
                "text",
                sort=True
            ).strip()

            if not text:
                continue

            document = Document(
                document_id=f"{file_hash}:page:{page_number}",
                text=text,
                source_type="pdf",
                source_path=str(path),
                locator=f"page:{page_number}",
                metadata={
                    "title": metadata.get("title"),
                    "author": metadata.get("author"),
                    "creation_date": metadata.get(
                        "creationDate"
                    ),
                    "page_number": page_number,
                    "file_hash": file_hash
                }
            )

            documents.append(document)

    return documents
