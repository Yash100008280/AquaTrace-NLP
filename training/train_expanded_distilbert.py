
from pathlib import Path
import json
import time
import random

import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader
from torch.nn import CrossEntropyLoss

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data/labeled/expanded"
OUTPUT = ROOT / "outputs/evaluation/expanded/distilbert"
MODEL_DIR = ROOT / "models/expanded/distilbert"

MODEL_NAME = "distilbert-base-uncased"

EPOCHS = 6
BATCH_SIZE = 8
MAX_LENGTH = 256
LEARNING_RATE = 2e-5
SEED = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

OUTPUT.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


class TextDataset(Dataset):

    def __init__(self, df, tokenizer):

        self.encodings = tokenizer(
            df["text"].tolist(),
            truncation=True,
            max_length=MAX_LENGTH,
        )

        self.labels = df["labels"].tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):

        item = {
            key: values[index]
            for key, values in self.encodings.items()
        }

        item["labels"] = self.labels[index]

        return item


@torch.no_grad()
def predict(model, loader):

    model.eval()

    predictions = []
    actual = []
    confidence = []

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()

    for batch in loader:

        batch = {
            key: value.to(DEVICE)
            for key, value in batch.items()
        }

        labels = batch.pop("labels")

        with torch.autocast(
            device_type=DEVICE.type,
            dtype=torch.float16,
            enabled=DEVICE.type == "cuda",
        ):

            logits = model(**batch).logits

        probabilities = torch.softmax(
            logits.float(), dim=1
        )

        scores, predicted = probabilities.max(dim=1)

        predictions.extend(predicted.cpu().tolist())
        actual.extend(labels.cpu().tolist())
        confidence.extend(scores.cpu().tolist())

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    return actual, predictions, confidence, elapsed


def calculate_metrics(actual, predictions, label_ids):

    return {
        "accuracy": accuracy_score(actual, predictions),
        "precision_macro": precision_score(
            actual, predictions,
            labels=label_ids,
            average="macro",
            zero_division=0,
        ),
        "recall_macro": recall_score(
            actual, predictions,
            labels=label_ids,
            average="macro",
            zero_division=0,
        ),
        "f1_macro": f1_score(
            actual, predictions,
            labels=label_ids,
            average="macro",
            zero_division=0,
        ),
        "f1_weighted": f1_score(
            actual, predictions,
            average="weighted",
            zero_division=0,
        ),
    }


def evaluate(model, loader, df, split, id2label):

    actual, predictions, confidence, elapsed = predict(
        model, loader
    )

    label_ids = list(range(len(id2label)))

    names = [id2label[i] for i in label_ids]

    metrics = calculate_metrics(
        actual, predictions, label_ids
    )

    metrics["samples"] = len(df)
    metrics["inference_time_seconds"] = elapsed

    report = classification_report(
        actual,
        predictions,
        labels=label_ids,
        target_names=names,
        zero_division=0,
        output_dict=True,
    )

    pd.DataFrame(report).transpose().to_csv(
        OUTPUT / f"{split}_classification_report.csv"
    )

    matrix = confusion_matrix(
        actual, predictions, labels=label_ids
    )

    pd.DataFrame(
        matrix,
        index=names,
        columns=names,
    ).to_csv(
        OUTPUT / f"{split}_confusion_matrix.csv"
    )

    results = df[
        ["chunk_id", "document_id", "text", "label"]
    ].copy()

    results["predicted_label"] = [
        id2label[i] for i in predictions
    ]

    results["confidence"] = confidence

    results["correct"] = (
        results["label"] == results["predicted_label"]
    )

    results.to_csv(
        OUTPUT / f"{split}_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print(f"\n{split.upper()} RESULTS")

    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")

    print(
        classification_report(
            actual,
            predictions,
            labels=label_ids,
            target_names=names,
            zero_division=0,
        )
    )

    return metrics


def main():

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    train = pd.read_csv(DATA / "train.csv")
    val = pd.read_csv(DATA / "val.csv")
    test = pd.read_csv(DATA / "test.csv")

    with open(
        DATA / "dataset_metadata.json",
        encoding="utf-8",
    ) as file:
        metadata = json.load(file)

    label2id = metadata["label2id"]

    id2label = {
        index: label
        for label, index in label2id.items()
    }

    num_labels = len(label2id)

    weights = torch.tensor(
        [
            metadata["class_weights"][id2label[i]]
            for i in range(num_labels)
        ],
        dtype=torch.float32,
        device=DEVICE,
    )

    print("=" * 60)
    print("EXPANDED DISTILBERT CLASSIFICATION")
    print("=" * 60)

    print(f"Device: {DEVICE}")
    print(f"Training samples: {len(train)}")
    print(f"Validation samples: {len(val)}")
    print(f"Testing samples: {len(test)}")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=num_labels,
        label2id=label2id,
        id2label=id2label,
    ).to(DEVICE)

    collator = DataCollatorWithPadding(
        tokenizer=tokenizer,
        pad_to_multiple_of=8,
    )

    train_loader = DataLoader(
        TextDataset(train, tokenizer),
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collator,
        num_workers=0,
    )

    val_loader = DataLoader(
        TextDataset(val, tokenizer),
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collator,
        num_workers=0,
    )

    test_loader = DataLoader(
        TextDataset(test, tokenizer),
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collator,
        num_workers=0,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.01,
    )

    total_steps = len(train_loader) * EPOCHS

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * 0.1),
        num_training_steps=total_steps,
    )

    criterion = CrossEntropyLoss(weight=weights)

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=DEVICE.type == "cuda",
    )

    best_f1 = -1.0
    best_epoch = 0
    history = []

    start = time.perf_counter()

    for epoch in range(EPOCHS):

        model.train()
        total_loss = 0.0

        for step, batch in enumerate(
            train_loader, start=1
        ):

            batch = {
                key: value.to(DEVICE)
                for key, value in batch.items()
            }

            labels = batch.pop("labels")

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=DEVICE.type,
                dtype=torch.float16,
                enabled=DEVICE.type == "cuda",
            ):

                logits = model(**batch).logits

                loss = criterion(
                    logits.float(), labels
                )

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")

            scaler.scale(loss).backward()

            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )

            old_scale = scaler.get_scale()

            scaler.step(optimizer)
            scaler.update()

            if scaler.get_scale() >= old_scale:
                scheduler.step()

            total_loss += loss.item()

            if step % 10 == 0:

                print(
                    f"Epoch {epoch + 1}/{EPOCHS} "
                    f"Step {step}/{len(train_loader)} "
                    f"Loss: {loss.item():.4f}",
                    flush=True,
                )

        average_loss = total_loss / len(train_loader)

        actual, predicted, _, _ = predict(
            model, val_loader
        )

        val_metrics = calculate_metrics(
            actual,
            predicted,
            list(range(num_labels)),
        )

        record = {
            "epoch": epoch + 1,
            "training_loss": average_loss,
            "validation_accuracy": val_metrics["accuracy"],
            "validation_f1_macro": val_metrics["f1_macro"],
        }

        history.append(record)

        print(f"\nEpoch {epoch + 1} completed")
        print(f"Training loss: {average_loss:.4f}")
        print(
            f"Validation accuracy: "
            f"{val_metrics['accuracy']:.4f}"
        )
        print(
            f"Validation macro F1: "
            f"{val_metrics['f1_macro']:.4f}"
        )

        if val_metrics["f1_macro"] > best_f1:

            best_f1 = val_metrics["f1_macro"]
            best_epoch = epoch + 1

            model.save_pretrained(MODEL_DIR)
            tokenizer.save_pretrained(MODEL_DIR)

            print("Best checkpoint saved.")

        pd.DataFrame(history).to_csv(
            OUTPUT / "training_history.csv",
            index=False,
        )

    training_time = time.perf_counter() - start

    del model, optimizer, scheduler

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_DIR
    ).to(DEVICE)

    print(f"\nBest epoch: {best_epoch}")
    print(f"Best validation macro F1: {best_f1:.4f}")

    val_metrics = evaluate(
        model, val_loader, val,
        "validation", id2label,
    )

    test_metrics = evaluate(
        model, test_loader, test,
        "test", id2label,
    )

    metrics = {
        "model": "DistilBERT",
        "base_model": MODEL_NAME,
        "annotation_type": "AI_PROPOSED",
        "human_verified": False,
        "training_samples": len(train),
        "training_time_seconds": training_time,
        "epochs": EPOCHS,
        "best_epoch": best_epoch,
        "batch_size": BATCH_SIZE,
        "max_length": MAX_LENGTH,
        "learning_rate": LEARNING_RATE,
        "device": str(DEVICE),
        "validation": val_metrics,
        "test": test_metrics,
    }

    with open(
        OUTPUT / "metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metrics, file, indent=4)

    print("\n" + "=" * 60)
    print("DISTILBERT TRAINING COMPLETED")
    print("=" * 60)

    print(f"Training time: {training_time:.2f} seconds")
    print(f"Best epoch: {best_epoch}")
    print(f"Model saved to: {MODEL_DIR}")
    print(f"Evaluation saved to: {OUTPUT}")


if __name__ == "__main__":
    main()
