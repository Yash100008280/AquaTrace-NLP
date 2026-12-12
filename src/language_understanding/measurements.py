
import re
import math

from src.language_understanding.entity_dictionary import (
    ENTITY_DICTIONARY
)

from src.language_understanding.unit_normalizer import (
    normalize_unit,
    convert_to_canonical
)


PARAMETERS = ENTITY_DICTIONARY["PARAMETER"]


NUMBER = (
    r"[+-]?"
    r"(?:\d+(?:\.\d+)?|\.\d+)"
    r"(?:[eE][+-]?\d+)?"
)


UNIT = (
    r"(?:"
    r"(?:mg|[µμu]g|ng|g)\s*/\s*L"
    r"|NTU"
    r"|°\s*[CF]"
    r"|K"
    r"|%"
    r")"
)


QUALIFIERS = {

    "greater than": ">",

    "above": ">",

    "more than": ">",

    "less than": "<",

    "below": "<",

    "under": "<",

    "at least": ">=",

    "at most": "<=",

    "approximately": "~",

    "about": "~",

    "around": "~",

    "≥": ">=",

    "≤": "<=",

    ">=": ">=",

    "<=": "<=",

    ">": ">",

    "<": "<",

    "~": "~",

    "=": "="
}


PARAMETER_PATTERN = "|".join(

    re.escape(alias).replace(r"\ ", r"\s+")

    for alias in sorted(
        PARAMETERS,
        key=len,
        reverse=True
    )
)


QUALIFIER_PATTERN = "|".join(

    re.escape(qualifier)

    for qualifier in sorted(
        QUALIFIERS,
        key=len,
        reverse=True
    )
)


MEASUREMENT_PATTERN = re.compile(

    rf"(?<!\w)"
    rf"(?P<parameter>{PARAMETER_PATTERN})"
    rf"(?!\w)"

    r"(?:\s+(?:concentration|level|value|reading))?"

    r"(?:\s+(?:was|is|were|are))?"

    r"(?:\s+(?:measured|recorded|reported))?"

    r"(?:\s+(?:at|of|as))?"

    r"\s*[:=]?\s*"

    rf"(?P<qualifier>{QUALIFIER_PATTERN})?"

    r"\s*"

    rf"(?P<value>{NUMBER})"

    rf"(?:\s*(?:–|—|-|\bto\b)\s*"
    rf"(?P<upper_value>{NUMBER}))?"

    rf"\s*(?P<unit>{UNIT})?"

    r"(?![\w/]|\.\d)",

    flags=re.IGNORECASE
)


CONCENTRATION_PARAMETERS = {

    "total_phosphorus",

    "dissolved_phosphorus",

    "phosphorus",

    "phosphate",

    "total_nitrogen",

    "nitrogen",

    "nitrate",

    "ammonium",

    "chlorophyll_a",

    "dissolved_oxygen",

    "microcystin"
}


def is_valid_unit(parameter, unit):

    if parameter in CONCENTRATION_PARAMETERS:

        return unit in {
            "g/L",
            "mg/L",
            "µg/L",
            "ng/L"
        }

    if parameter == "ph":
        return unit == "unitless"

    if parameter == "water_temperature":

        return unit in {
            "°C",
            "°F",
            "K"
        }

    if parameter == "turbidity":
        return unit == "NTU"

    return False


def canonical_parameter(surface):

    normalized = re.sub(
        r"\s+",
        " ",
        surface
    ).casefold()

    for alias, canonical in PARAMETERS.items():

        if alias.casefold() == normalized:

            return canonical

    return None


def extract_measurements(text):

    results = []

    for match in MEASUREMENT_PATTERN.finditer(text):

        parameter = canonical_parameter(
            match.group("parameter")
        )

        if parameter is None:
            continue

        raw_unit = match.group("unit")

        if raw_unit is None:

            if parameter == "ph":
                raw_unit = "unitless"

            else:
                continue

        unit = normalize_unit(raw_unit)

        if not is_valid_unit(parameter, unit):
            continue

        value = float(
            match.group("value")
        )

        upper_text = match.group(
            "upper_value"
        )

        upper_value = (

            float(upper_text)

            if upper_text is not None

            else None
        )

        if not math.isfinite(value):
            continue

        if upper_value is not None:

            if not math.isfinite(upper_value):
                continue

            if upper_value < value:
                continue

        qualifier = match.group(
            "qualifier"
        )

        operator = QUALIFIERS.get(

            qualifier.casefold()
            if qualifier else "",

            "="
        )

        if upper_value is not None:

            if operator != "=":
                continue

            operator = "range"

        normalized_value, normalized_unit = (
            convert_to_canonical(
                value,
                unit
            )
        )

        normalized_upper_value = None

        if upper_value is not None:

            normalized_upper_value, _ = (
                convert_to_canonical(
                    upper_value,
                    unit
                )
            )

        results.append({

            "parameter": parameter,

            "value": value,

            "upper_value": upper_value,

            "unit": unit,

            "operator": operator,

            "normalized_value": normalized_value,

            "normalized_upper_value":
                normalized_upper_value,

            "normalized_unit": normalized_unit,

            "evidence": match.group().strip(),

            "start": match.start(),

            "end": match.end(),

            "method": "scientific_regex"
        })

    return results
