
import re

from src.preprocessing.normalizer import normalize_text


TOKEN_PATTERN = re.compile(
    r"\d{4}-\d{2}-\d{2}"
    r"|[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?"
    r"|[^\W\d_][^\W_]*(?:[-/][^\W_]+)*",
    re.UNICODE
)


def tokenize(text: str) -> list[str]:

    text = normalize_text(text)

    return TOKEN_PATTERN.findall(text.lower())
