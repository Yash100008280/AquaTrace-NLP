
import pytest
import torch

from src.language_understanding.nli import (
    validate_label_mapping,
    decode_logits
)


LABEL_MAPPING = {

    0: "contradiction",

    1: "entailment",

    2: "neutral"
}


def test_label_mapping():

    result = validate_label_mapping(
        LABEL_MAPPING
    )

    assert result == LABEL_MAPPING


def test_label_case_normalization():

    mapping = {

        0: "Contradiction",

        1: "Entailment",

        2: "Neutral"
    }

    assert validate_label_mapping(
        mapping
    ) == LABEL_MAPPING


def test_invalid_label_mapping():

    mapping = {

        0: "LABEL_0",

        1: "LABEL_1",

        2: "LABEL_2"
    }

    with pytest.raises(ValueError):

        validate_label_mapping(mapping)


def test_invalid_class_ids():

    mapping = {

        1: "contradiction",

        2: "entailment",

        3: "neutral"
    }

    with pytest.raises(ValueError):

        validate_label_mapping(mapping)


def test_entailment_prediction():

    logits = torch.tensor([

        [0.1, 5.0, 0.2]
    ])

    result = decode_logits(
        logits,
        LABEL_MAPPING
    )[0]

    assert result["label"] == "entailment"


def test_contradiction_prediction():

    logits = torch.tensor([

        [5.0, 0.1, 0.2]
    ])

    result = decode_logits(
        logits,
        LABEL_MAPPING
    )[0]

    assert result["label"] == "contradiction"


def test_neutral_prediction():

    logits = torch.tensor([

        [0.1, 0.2, 5.0]
    ])

    result = decode_logits(
        logits,
        LABEL_MAPPING
    )[0]

    assert result["label"] == "neutral"


def test_probability_sum():

    logits = torch.tensor([

        [1.0, 2.0, 3.0]
    ])

    result = decode_logits(
        logits,
        LABEL_MAPPING
    )[0]

    total = sum(
        result["scores"].values()
    )

    assert total == pytest.approx(1.0)


def test_batch_predictions():

    logits = torch.tensor([

        [5.0, 0.1, 0.2],

        [0.1, 5.0, 0.2],

        [0.1, 0.2, 5.0]
    ])

    results = decode_logits(
        logits,
        LABEL_MAPPING
    )

    assert len(results) == 3

    assert [

        result["label"]

        for result in results

    ] == [

        "contradiction",

        "entailment",

        "neutral"
    ]


def test_invalid_logits_shape():

    logits = torch.tensor([

        [1.0, 2.0]
    ])

    with pytest.raises(ValueError):

        decode_logits(
            logits,
            LABEL_MAPPING
        )
