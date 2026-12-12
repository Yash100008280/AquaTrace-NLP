
import re

from datetime import datetime


MONTHS = (
    r"January|February|March|April|May|June|"
    r"July|August|September|October|November|December"
)


DATE_PATTERNS = [

    (
        r"\b\d{4}-\d{2}-\d{2}\b",
        "%Y-%m-%d",
        "day"
    ),

    (
        rf"\b(?:{MONTHS})\s+\d{{1,2}},?\s+\d{{4}}\b",
        "%B %d %Y",
        "day"
    ),

    (
        rf"\b(?:{MONTHS})\s+\d{{4}}\b",
        "%B %Y",
        "month"
    ),

    (
        r"\b(?:19|20)\d{2}\b",
        "%Y",
        "year"
    )
]


def extract_dates(text):

    candidates = []

    for pattern, date_format, precision in DATE_PATTERNS:

        for match in re.finditer(
            pattern,
            text,
            flags=re.IGNORECASE
        ):

            surface = match.group()

            cleaned = surface.replace(",", "")

            cleaned = re.sub(
                r"\s+",
                " ",
                cleaned
            )

            try:

                parsed = datetime.strptime(
                    cleaned,
                    date_format
                )

            except ValueError:
                continue

            if precision == "day":

                normalized = parsed.strftime(
                    "%Y-%m-%d"
                )

            elif precision == "month":

                normalized = parsed.strftime(
                    "%Y-%m"
                )

            else:

                normalized = parsed.strftime(
                    "%Y"
                )

            candidates.append({

                "text": surface,

                "date": normalized,

                "precision": precision,

                "start": match.start(),

                "end": match.end()
            })

    # Prefer the most complete date.
    candidates.sort(

        key=lambda item: (

            -(item["end"] - item["start"]),

            item["start"]
        )
    )

    selected = []

    for candidate in candidates:

        overlaps = any(

            candidate["start"] < existing["end"]

            and

            candidate["end"] > existing["start"]

            for existing in selected
        )

        if not overlaps:
            selected.append(candidate)

    return sorted(
        selected,
        key=lambda item: item["start"]
    )
