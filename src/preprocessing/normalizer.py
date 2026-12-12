
import re
import unicodedata


def normalize_text(text: str) -> str:

    # Normalize Unicode characters
    text = unicodedata.normalize("NFC", text)

    # Standardize selected characters
    text = text.replace("\u00a0", " ")
    text = text.replace("−", "-")
    text = text.replace("μ", "µ")

    # Remove invisible soft hyphens
    text = text.replace("\u00ad", "")

    # Collapse repeated whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()
