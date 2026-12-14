import csv
import json
import random
from pathlib import Path

import torch
from sentence_transformers import CrossEncoder

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/processed/scientific_chunks.jsonl"
OUTPUT = ROOT / "data/labeled/scientific_annotations.csv"

MODEL_NAME = "cross-encoder/nli-distilroberta-base"

MAX_CHUNKS = 30
BATCH_SIZE = 16
MIN_CONFIDENCE = 0.80
MIN_MARGIN = 0.15

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

HYPOTHESES = {
    "CAUSES_DRIVERS": (
        "The topic is the causes of algal blooms, "
        "including nutrients, temperature, sunlight, "
        "eutrophication and environmental drivers."
    ),
    "HEALTH_IMPACTS": (
        "The topic is cyanotoxin exposure, toxicity, "
        "disease and harmful effects on human "
        "or animal health."
    ),
    "MONITORING_FORECASTING": (
        "The topic is algal bloom detection, monitoring, "
        "remote sensing, prediction and forecasting."
    ),
    "MITIGATION_POLICY": (
        "The topic is algal bloom prevention, control, "
        "water treatment, toxin removal and management."
    ),
    "WATER_QUALITY": (
        "The topic is water quality measurements, "
        "nutrient concentrations, dissolved oxygen, "
        "pH and water chemistry."
    ),
    "GENERAL_BACKGROUND": (
        "The topic is the definition, biology, "
        "characteristics and ecology of algae "
        "and cyanobacteria."
    ),
}


def classify_chunk(model, text, entailment_id):
    labels = list(HYPOTHESES.keys())

    pairs = [
        (text, HYPOTHESES[label])
        for label in labels
    ]

    logits = model.predict(
        pairs,
        batch_size=BATCH_SIZE,
        show_progress_bar=False,
        activation_fn=torch.nn.Identity(),
    )

    probabilities = torch.softmax(
        torch.as_tensor(logits),
        dim=1,
    )

    for index, label in enumerate(labels):
        print(
            label,
            {
                model.model.config.id2label[j]: round(
                    float(probabilities[index][j]),
                    4,
                )
                for j in range(3)
            },
        )

    scores = {
        label: float(probabilities[index][entailment_id])
        for index, label in enumerate(labels)
    }

    ranked = sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    best_label, confidence = ranked[0]
    second_label, second_score = ranked[1]

    margin = confidence - second_score

    status = (
        "HIGH_CONFIDENCE"
        if confidence >= MIN_CONFIDENCE
        and margin >= MIN_MARGIN
        else "REVIEW_REQUIRED"
    )

    return {
        "predicted_label": best_label,
        "confidence": round(confidence, 4),
        "second_label": second_label,
        "second_score": round(second_score, 4),
        "margin": round(margin, 4),
        "annotation_status": status,
        "scores": json.dumps(scores),
    }


def main():
    print("Device:", DEVICE)

    model = CrossEncoder(
        MODEL_NAME,
        device=DEVICE,
        max_length=512,
    )

    id2label = model.model.config.id2label

    print("Model labels:", id2label)

    entailment_id = next(
        (
            int(index)
            for index, label in id2label.items()
            if label.lower() == "entailment"
        ),
        None,
    )

    if entailment_id is None:
        raise ValueError("Cannot identify entailment label.")

    print("Entailment ID:", entailment_id)

    with INPUT.open(
        "r",
        encoding="utf-8",
    ) as file:
        chunks = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    # Reproducible pilot sample
    random.Random(42).shuffle(chunks)

    chunks = chunks[:MAX_CHUNKS]

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fields = [
        "chunk_id",
        "document_id",
        "source_path",
        "source_url",
        "title",
        "section",
        "text",
        "license",
        "suggested_category",
        "predicted_label",
        "confidence",
        "second_label",
        "second_score",
        "margin",
        "annotation_status",
        "scores",
        "label",
    ]

    # Prevent overwriting existing annotations
    if OUTPUT.exists():
        raise FileExistsError(
            f"Annotation file already exists: {OUTPUT}"
        )

    with OUTPUT.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fields,
        )

        writer.writeheader()

        for index, chunk in enumerate(chunks, 1):
            result = classify_chunk(
                model,
                chunk["text"],
                entailment_id,
            )

            record = {
                key: chunk[key]
                for key in fields
                if key in chunk
            }

            record.update(result)

            # Reserved for human-verified label
            record["label"] = ""

            writer.writerow(record)

            file.flush()

            print(
                f"[{index}/{len(chunks)}]",
                result["predicted_label"],
                result["confidence"],
                result["annotation_status"],
            )

    print("\nAnnotation complete")
    print("Saved to:", OUTPUT)


if __name__ == "__main__":
    main()