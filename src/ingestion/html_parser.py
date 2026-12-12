
from pathlib import Path
import hashlib

from bs4 import BeautifulSoup

from src.ingestion.schema import Document


def parse_html(file_path: str) -> list[Document]:

    path = Path(file_path)
    raw_content = path.read_bytes()

    file_hash = hashlib.sha256(
        raw_content
    ).hexdigest()

    soup = BeautifulSoup(
        raw_content,
        "lxml"
    )

    title = (
        soup.title.get_text(strip=True)
        if soup.title
        else path.stem
    )

    for tag in soup([
        "script",
        "style",
        "nav",
        "footer",
        "aside",
        "noscript"
    ]):
        tag.decompose()

    main_content = (
        soup.find("main")
        or soup.find("article")
        or soup.body
        or soup
    )

    text = main_content.get_text(
        separator="\n",
        strip=True
    )

    if not text:
        return []

    document = Document(
        document_id=f"{file_hash}:html:1",
        text=text,
        source_type="html",
        source_path=str(path),
        locator="main-content",
        metadata={
            "title": title,
            "file_hash": file_hash
        }
    )

    return [document]
