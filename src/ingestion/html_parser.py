from pathlib import Path
import hashlib
from bs4 import BeautifulSoup

from src.ingestion.schema import Document


NOISE_TAGS = [
    "script",
    "style",
    "nav",
    "footer",
    "header",
    "aside",
    "noscript",
    "iframe",
]


def extract_main_text(html: str | bytes, parser: str = "lxml") -> tuple[str, str | None]:
    """Extract the page title and cleaned main text from raw HTML."""
    soup = BeautifulSoup(html, parser)

    title = soup.title.get_text(strip=True) if soup.title else None

    for element in soup.find_all(NOISE_TAGS):
        element.decompose()

    main_content = (
        soup.select_one("main")
        or soup.select_one('[role="main"]')
        or soup.select_one("article")
        or soup.body
        or soup
    )

    raw_text = main_content.get_text(separator="\n", strip=True)
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]

    return "\n".join(lines), title


def parse_html(file_path: str) -> list[Document]:
    """Read an HTML file and return a single cleaned Document."""
    path = Path(file_path)
    raw_content = path.read_bytes()

    file_hash = hashlib.sha256(raw_content).hexdigest()
    text, title = extract_main_text(raw_content, parser="lxml")

    if not text:
        return []

    document = Document(
        document_id=f"{file_hash}:html:1",
        text=text,
        source_type="html",
        source_path=str(path),
        locator="main-content",
        metadata={
            "title": title or path.stem,
            "file_hash": file_hash,
        },
    )

    return [document]