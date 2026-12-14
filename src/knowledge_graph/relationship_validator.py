
ALLOWED_TYPES = {

    "PROMOTES": {
        ("PARAMETER", "PHENOMENON"),
        ("PHENOMENON", "PHENOMENON")
    },

    "CAUSES": {
        ("PARAMETER", "PHENOMENON"),
        ("PHENOMENON", "PHENOMENON")
    },

    "INCREASES": {
        ("PHENOMENON", "PARAMETER"),
        ("PHENOMENON", "PHENOMENON"),
        ("PARAMETER", "PARAMETER")
    },

    "REDUCES": {
        ("PHENOMENON", "PARAMETER"),
        ("PHENOMENON", "PHENOMENON")
    },

    "MONITORS": {
        ("ORGANIZATION", "PARAMETER"),
        ("ORGANIZATION", "PHENOMENON"),
        ("ORGANIZATION", "LOCATION")
    },

    "MEASURES": {
        ("ORGANIZATION", "PARAMETER")
    },

    "PRODUCES": {
        ("SPECIES", "PARAMETER"),
        ("PHENOMENON", "PARAMETER")
    },

    "CAN_PRODUCE": {
        ("SPECIES", "PARAMETER"),
        ("PHENOMENON", "PARAMETER")
    },

    "OCCURS_IN": {
        ("PHENOMENON", "LOCATION"),
        ("SPECIES", "LOCATION")
    },

    "CONTRIBUTES_TO": {
        ("PARAMETER", "PHENOMENON"),
        ("PHENOMENON", "PHENOMENON")
    }
}


def validate_relationship(relation):

    predicate = relation["predicate"]

    causal_predicates = {
        "CAUSES",
        "PROMOTES",
        "INCREASES",
        "REDUCES",
        "CONTRIBUTES_TO"
    }

    # Reject causal self-loops.
    if predicate in causal_predicates:

        if (
            relation.get("subject") is not None
            and relation.get("subject") == relation.get("object")
            and relation["subject_type"] == relation["object_type"]
        ):
            return False

    pair = (
        relation["subject_type"],
        relation["object_type"]
    )

    allowed = ALLOWED_TYPES.get(
        predicate,
        set()
    )

    return pair in allowed
