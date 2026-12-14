import csv
import json
import numpy as np
import torch

from pathlib import Path
from collections import Counter
from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data/processed/scientific_chunks.jsonl"

PILOT = ROOT / "data/labeled/scientific_annotations.csv"

OUTPUT = ROOT / "data/labeled/scientific_semantic_pilot.csv"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BATCH_SIZE = 32

MIN_SIMILARITY = 0.35

MIN_MARGIN = 0.05

PROTOTYPES = {

    "CAUSES_DRIVERS": [
        "Agricultural fertilizer runoff promotes harmful algal blooms.",
        "Nitrogen and phosphorus enrichment causes eutrophication.",
        "Climate change and rising temperatures increase cyanobacterial growth.",
        "Environmental factors regulate algal bloom formation.",
        "Light availability and nutrient limitation influence phytoplankton growth."
    ],

    "HEALTH_IMPACTS": [
        "Cyanotoxin exposure causes adverse human health effects.",
        "Microcystins can damage the liver and other organs.",
        "Toxic algal blooms cause illness in humans and animals.",
        "Drinking contaminated water increases cyanotoxin exposure.",
        "Cyanobacteria produce toxins with harmful biological effects."
    ],

    "MONITORING_FORECASTING": [
        "Satellite imagery detects harmful algal blooms.",
        "Machine learning models predict future bloom occurrences.",
        "Remote sensing estimates cyanobacterial biomass.",
        "Early warning systems monitor algal bloom development.",
        "Sensors and sampling methods detect cyanobacteria."
    ],

    "MITIGATION_POLICY": [
        "Water treatment removes cyanotoxins from drinking water.",
        "Nutrient reduction strategies prevent harmful algal blooms.",
        "Environmental policies regulate phosphorus discharge.",
        "Biological degradation removes microcystins from water.",
        "Management interventions control cyanobacterial blooms."
    ],

    "WATER_QUALITY": [
        "Dissolved oxygen concentration was measured in water samples.",
        "Water chemistry measurements include pH and turbidity.",
        "Phosphorus and nitrogen concentrations were measured.",
        "Chlorophyll-a concentration indicates water quality.",
        "Water quality indicators describe the condition of aquatic ecosystems."
    ],

    "GENERAL_BACKGROUND": [
        "Cyanobacteria are photosynthetic microorganisms.",
        "Harmful algal blooms are excessive accumulations of algae.",
        "Phytoplankton are important primary producers in aquatic ecosystems.",
        "Blue-green algae occur naturally in freshwater environments.",
        "Cyanobacteria have diverse biological and ecological characteristics."
    ]
}

def build_prototypes(model):

    labels = list(PROTOTYPES.keys())

    vectors = []

    for label in labels:

        examples = PROTOTYPES[label]

        embeddings = model.encode(
            examples,
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        centroid = np.mean(
            embeddings,
            axis=0
        )

        centroid = centroid / max(
            np.linalg.norm(centroid),
            1e-12
        )

        vectors.append(centroid)

    return labels, np.stack(vectors)

def encode_text(model, text):

    tokenizer = model.tokenizer

    token_ids = tokenizer.encode(
        text,
        add_special_tokens=False,
        truncation=False,
        verbose=False
    )

    max_tokens = (
        model.max_seq_length
        - tokenizer.num_special_tokens_to_add(pair=False)
    )

    segments = []

    for start in range(
        0,
        len(token_ids),
        max_tokens
    ):

        segment_ids = token_ids[
            start:start + max_tokens
        ]

        segment = tokenizer.decode(
            segment_ids,
            skip_special_tokens=True
        )

        segments.append(segment)

    if not segments:
        raise ValueError("Empty scientific passage")

    embeddings = model.encode(
        segments,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    vector = np.mean(
        embeddings,
        axis=0
    )

    vector = vector / max(
        np.linalg.norm(vector),
        1e-12
    )

    return vector

def classify_chunk(
    model,
    text,
    labels,
    prototypes
):

    vector = encode_text(
        model,
        text
    )

    similarities = prototypes @ vector

    scores = {
        label: float(similarities[index])
        for index, label in enumerate(labels)
    }

    ranked = sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    best_label, best_score = ranked[0]

    second_label, second_score = ranked[1]

    margin = best_score - second_score

    if best_score < MIN_SIMILARITY:

        status = "LOW_RELEVANCE"

    elif margin < MIN_MARGIN:

        status = "AMBIGUOUS"

    else:

        status = "CANDIDATE_LABEL"

    return {
        "predicted_label": best_label,
        "similarity": round(best_score, 4),
        "second_label": second_label,
        "second_similarity": round(second_score, 4),
        "margin": round(margin, 4),
        "annotation_status": status,
        "scores": json.dumps(scores)
    }

def main():

    print("Device:", DEVICE)

    model = SentenceTransformer(
        MODEL_NAME,
        device=DEVICE,
        local_files_only=True
    )

    labels, prototypes = build_prototypes(model)

    print("Prototype shape:", prototypes.shape)

    with PILOT.open(
        "r",
        encoding="utf-8-sig"
    ) as file:

        pilot_rows = list(csv.DictReader(file))

    pilot_ids = {
        row["chunk_id"]
        for row in pilot_rows
    }

    with INPUT.open(
        "r",
        encoding="utf-8"
    ) as file:

        chunks = {
            chunk["chunk_id"]: chunk
            for line in file
            if line.strip()
            for chunk in [json.loads(line)]
        }

    missing = pilot_ids - chunks.keys()

    if missing:
        raise ValueError(
            f"Missing pilot chunks: {len(missing)}"
        )

    selected = [
        chunks[row["chunk_id"]]
        for row in pilot_rows
    ]

    print("Pilot chunks:", len(selected))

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
        "nli_prediction",
        "predicted_label",
        "similarity",
        "second_label",
        "second_similarity",
        "margin",
        "annotation_status",
        "scores",
        "label"
    ]

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)

    category_counts = Counter()

    status_counts = Counter()

    agreement = 0

    with OUTPUT.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()

        for index, (chunk, old) in enumerate(
            zip(selected, pilot_rows),
            1
        ):

            result = classify_chunk(
                model,
                chunk["text"],
                labels,
                prototypes
            )

            record = {
                key: chunk[key]
                for key in fields
                if key in chunk
            }

            record.update(result)

            record["nli_prediction"] = (
                old["predicted_label"]
            )

            record["label"] = old.get("label", "")

            writer.writerow(record)

            category_counts.update([
                result["predicted_label"]
            ])

            status_counts.update([
                result["annotation_status"]
            ])

            agreement += int(
                result["predicted_label"]
                == old["predicted_label"]
            )

            print(
                f"[{index}/{len(selected)}]",
                result["predicted_label"],
                result["similarity"],
                result["annotation_status"]
            )

    print("\nCATEGORY DISTRIBUTION")

    for label, count in category_counts.most_common():
        print(label, count)

    print("\nANNOTATION STATUS")

    for status, count in status_counts.items():
        print(status, count)

    print("\nMODEL AGREEMENT")

    print("Matching predictions:", agreement)

    print("Total:", len(selected))

    if selected:
        print(
            "Agreement rate:",
            round(agreement / len(selected), 4)
        )

    print("\nSaved to:", OUTPUT)


if __name__ == "__main__":
    main()