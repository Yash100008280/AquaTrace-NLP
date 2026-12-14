import torch

from sentence_transformers import CrossEncoder

from scripts.annotate_papers import (
    HYPOTHESES,
    classify_chunk
)


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

model = CrossEncoder(
    "cross-encoder/nli-distilroberta-base",
    device=DEVICE,
    max_length=512
)

print("Device:", DEVICE)

print("Model labels:", model.model.config.id2label)

entailment_id = next(
    int(index)
    for index, label in model.model.config.id2label.items()
    if label.lower() == "entailment"
)


TEST_CASES = [

    (
        "Agricultural fertilizer runoff and rising water "
        "temperatures promote harmful algal blooms.",
        "CAUSES_DRIVERS"
    ),

    (
        "Microcystin exposure can cause liver damage, "
        "vomiting and serious illness in humans.",
        "HEALTH_IMPACTS"
    ),

    (
        "Satellite imagery and machine learning are used "
        "to detect and forecast harmful algal blooms.",
        "MONITORING_FORECASTING"
    ),

    (
        "Reducing agricultural nutrient runoff and "
        "implementing phosphorus control policies "
        "can prevent harmful algal blooms.",
        "MITIGATION_POLICY"
    ),

    (
        "Water samples contained 7.5 mg/L dissolved "
        "oxygen and had a pH of 8.2.",
        "WATER_QUALITY"
    ),

    (
        "Cyanobacteria are photosynthetic microorganisms "
        "commonly known as blue-green algae.",
        "GENERAL_BACKGROUND"
    )
]


correct = 0

for text, expected in TEST_CASES:

    result = classify_chunk(
        model,
        text,
        entailment_id
    )

    predicted = result["predicted_label"]

    passed = predicted == expected

    correct += int(passed)

    print("\nText:", text)

    print("Expected:", expected)

    print("Predicted:", predicted)

    print("Confidence:", result["confidence"])

    print("Margin:", result["margin"])

    print("Scores:", result["scores"])

    print("Result:", "PASS" if passed else "FAIL")


print("\nDIAGNOSTIC SUMMARY")

print("Correct:", correct)

print("Total:", len(TEST_CASES))

print("Accuracy:", correct / len(TEST_CASES))