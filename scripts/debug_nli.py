from src.language_understanding.nli import InferenceModel

model = InferenceModel()

examples = [
    (
        "Microcystins are toxins produced by cyanobacteria.",
        "Microcystins are toxins.",
        "entailment"
    ),
    (
        "Microcystins are toxins produced by cyanobacteria.",
        "Microcystins are harmless substances.",
        "contradiction"
    ),
    (
        "Microcystins are toxins produced by cyanobacteria.",
        "Lake Erie is located in North America.",
        "neutral"
    ),
    (
        "Microcystins are toxins produced by cyanobacteria.",
        "Microcystins are toxins produced by cyanobacteria.",
        "entailment"
    )
]

correct = 0

for premise, hypothesis, expected in examples:

    result = model.compare(premise, hypothesis)

    passed = result["label"] == expected

    correct += int(passed)

    print("\n" + "=" * 60)
    print("Premise:", premise)
    print("Hypothesis:", hypothesis)
    print("Expected:", expected)
    print("Predicted:", result["label"])
    print("Confidence:", result["confidence"])
    print("Scores:", result["scores"])
    print("Truncated:", result["truncated"])
    print("Status:", "PASS" if passed else "FAIL")

print(f"\nTotal passed: {correct}/{len(examples)}")