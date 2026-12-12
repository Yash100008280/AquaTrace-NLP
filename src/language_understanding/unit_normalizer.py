
import re
import math


UNIT_ALIASES = {

    "g/l": "g/L",

    "mg/l": "mg/L",

    "ug/l": "µg/L",

    "µg/l": "µg/L",

    "ng/l": "ng/L",

    "ntu": "NTU",

    "°c": "°C",

    "°f": "°F",

    "k": "K",

    "%": "%",

    "unitless": "unitless"
}


CONCENTRATION_FACTORS = {

    "g/L": 1000.0,

    "mg/L": 1.0,

    "µg/L": 0.001,

    "ng/L": 0.000001
}


def normalize_unit(unit):

    if unit is None:
        return None

    unit = unit.strip()

    # Normalize Greek mu and micro sign.
    unit = unit.replace("μ", "µ")

    # Remove whitespace within units.
    unit = re.sub(r"\s+", "", unit)

    unit = unit.casefold().replace("μ", "µ")

    return UNIT_ALIASES.get(unit)


def convert_to_canonical(value, unit):

    value = float(value)

    if not math.isfinite(value):
        raise ValueError("Non-finite measurement.")

    unit = normalize_unit(unit)

    if unit is None:
        raise ValueError("Unknown measurement unit.")

    if unit in CONCENTRATION_FACTORS:

        return (
            value * CONCENTRATION_FACTORS[unit],
            "mg/L"
        )

    if unit == "°F":

        return (
            (value - 32) * 5 / 9,
            "°C"
        )

    if unit == "K":

        return (
            value - 273.15,
            "°C"
        )

    return value, unit
