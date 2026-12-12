
from pathlib import Path

from src.ingestion.schema import Document
from src.ingestion.pdf_parser import parse_pdf
from src.ingestion.html_parser import parse_html
from src.ingestion.csv_parser import parse_csv


PARSERS = {
    ".pdf": parse_pdf,
    ".html": parse_html,
    ".htm": parse_html,
    ".csv": parse_csv
}


def load_document(
    file_path: str
) -> list[Document]:

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"File not found: {path}"
        )

    extension = path.suffix.lower()

    parser = PARSERS.get(extension)

    if parser is None:
        raise ValueError(
            f"Unsupported file format: {extension}"
        )

    return parser(str(path))
