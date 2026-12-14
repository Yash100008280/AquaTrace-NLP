
import re

from src.language_understanding.measurements import (
    extract_measurements
)

from src.language_understanding.temporal_extractor import (
    extract_dates
)

from src.language_understanding.entity_extractor import (
    HybridEntityExtractor
)


SENTENCE_BOUNDARY = re.compile(
    r"(?<=[.!?])\s+(?=[A-Z])|\n+"
)


NON_OBSERVATION_CUES = re.compile(

    r"\b(?:"

    r"threshold|limit|guideline|target|"

    r"standard|forecast|predicted|"

    r"expected|recommended|"

    r"not|never|hypothetical"

    r")\b",

    flags=re.IGNORECASE
)


def split_sentences(text):

    sentences = []

    start = 0

    for boundary in SENTENCE_BOUNDARY.finditer(text):

        end = boundary.start()

        if text[start:end].strip():

            sentences.append(
                (text[start:end], start)
            )

        start = boundary.end()

    if text[start:].strip():

        sentences.append(
            (text[start:], start)
        )

    return sentences


def unique_context(candidates):

    values = list(
        dict.fromkeys(candidates)
    )

    if len(values) == 1:

        return values[0], "single_candidate"

    if not values:

        return None, "missing"

    return None, "ambiguous"

def classify_claim_type(sentence):

    text = sentence.lower()

    patterns = {

        "target": (
            r"\b(objective|target|goal)\b"
        ),

        "requirement": (
            r"\b(require|requires|required|requirement)\b"
        ),

        "threshold": (
            r"\b(threshold|limit|guideline|standard)\b"
        ),

        "forecast": (
            r"\b(forecast|predicted|expected|projected)\b"
        )
    }

    matches = [
        claim_type
        for claim_type, pattern in patterns.items()
        if re.search(pattern, text)
    ]

    if len(matches) > 1:
        return "requires_review"

    if matches:
        return matches[0]

    if NON_OBSERVATION_CUES.search(sentence):
        return "requires_review"

    return "measurement_candidate"


class ScientificFactExtractor:

    def __init__(self, use_transformer=False):

        self.entity_extractor = (
            HybridEntityExtractor(
                use_transformer=use_transformer
            )
        )

    def extract(self, text):

        facts = []

        for sentence, offset in split_sentences(text):

            measurements = extract_measurements(
                sentence
            )

            if not measurements:
                continue

            entities = self.entity_extractor.extract(
                sentence
            )

            dates = extract_dates(sentence)

            locations = [

                entity["canonical"]

                for entity in entities

                if entity["type"] == "LOCATION"
            ]

            location, location_status = (
                unique_context(locations)
            )

            date_candidates = [

                (date["date"], date["precision"])

                for date in dates
            ]

            temporal, date_status = (
                unique_context(date_candidates)
            )

            date = None

            date_precision = None

            if temporal is not None:

                date, date_precision = temporal

            if NON_OBSERVATION_CUES.search(sentence):

                claim_type = "requires_review"

            else:

                claim_type = classify_claim_type(sentence)

            for measurement in measurements:

                fact = dict(measurement)

                fact.update({

                    "location": location,

                    "location_status": location_status,

                    "location_candidates": list(
                        dict.fromkeys(locations)
                    ),

                    "date": date,

                    "date_precision": date_precision,

                    "date_status": date_status,

                    "date_candidates": dates,

                    "claim_type": claim_type,

                    "verification_status": "unverified",

                    "sentence": sentence,

                    "sentence_start": offset,

                    "start":
                        offset + measurement["start"],

                    "end":
                        offset + measurement["end"]
                })

                facts.append(fact)

        return facts
