
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from datasets import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer,
    set_seed
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from sklearn.utils.class_weight import compute_class_weight
from torch.nn import CrossEntropyLoss

from src.language_understanding.labels import (
    LABEL2ID,
    ID2LABEL
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "labeled"

MODEL_DIR = ROOT / "models" / "document_classifier"

EVALUATION_DIR = ROOT / "evaluation" / "classification"

MODEL_NAME = "distilbert-base-uncased"

EXPERIMENT = "E2c"

MAX_LENGTH = 256

SEED = 42

NUM_EPOCHS = 8

TRAIN_BATCH_SIZE = 4

EVAL_BATCH_SIZE = 8

LEARNING_RATE = 2e-5

CLASS_IDS = list(range(len(LABEL2ID)))

CLASS_NAMES = [
    ID2LABEL[i] for i in CLASS_IDS
]


# ==================================================
# 2. LOAD DATASET
# ==================================================

def load_split(filename):

    file_path = DATA / filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    df["labels"] = df["label"].map(LABEL2ID)

    if df["labels"].isna().any():
        raise ValueError(
            f"Unknown labels found in {filename}"
        )

    if df["text"].isna().any():
        raise ValueError(
            f"Missing text found in {filename}"
        )

    df["labels"] = df["labels"].astype(int)

    return Dataset.from_pandas(
        df[["text", "labels"]],
        preserve_index=False
    )


# ==================================================
# 3. EVALUATION METRICS
# ==================================================

def compute_metrics(eval_prediction):

    logits, labels = eval_prediction

    predictions = np.argmax(
        logits,
        axis=-1
    )

    return {

        "accuracy": accuracy_score(
            labels,
            predictions
        ),

        "precision": precision_score(
            labels,
            predictions,
            labels=CLASS_IDS,
            average="macro",
            zero_division=0
        ),

        "recall": recall_score(
            labels,
            predictions,
            labels=CLASS_IDS,
            average="macro",
            zero_division=0
        ),

        "f1": f1_score(
            labels,
            predictions,
            labels=CLASS_IDS,
            average="macro",
            zero_division=0
        )
    }


# ==================================================
# 4. CUSTOM WEIGHTED TRAINER
# ==================================================

class WeightedTrainer(Trainer):

    def __init__(
        self,
        *args,
        class_weights=None,
        **kwargs
    ):

        super().__init__(*args, **kwargs)

        if class_weights is None:
            raise ValueError(
                "Class weights must be provided."
            )

        self.class_weights = class_weights

        self.model_accepts_loss_kwargs = False

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs=False,
        num_items_in_batch=None
    ):

        # Extract correct class IDs
        labels = inputs["labels"]

        # Remove labels from model inputs
        model_inputs = {
            key: value
            for key, value in inputs.items()
            if key != "labels"
        }

        # Forward pass
        outputs = model(**model_inputs)

        # Convert logits to float32
        logits = outputs.logits.float()

        # Move class weights to the correct device
        weights = self.class_weights.to(
            device=logits.device,
            dtype=logits.dtype
        )

        # Create weighted cross-entropy loss
        loss_function = CrossEntropyLoss(
            weight=weights
        )

        # Calculate loss
        loss = loss_function(
            logits,
            labels.long()
        )

        if return_outputs:
            return loss, outputs

        return loss


# ==================================================
# 5. MAIN TRAINING PIPELINE
# ==================================================

def main():

    set_seed(SEED)

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    EVALUATION_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # ----------------------------------------------
    # Step 1: Detect GPU
    # ----------------------------------------------

    use_cuda = torch.cuda.is_available()

    device_name = (
        torch.cuda.get_device_name(0)
        if use_cuda
        else "CPU"
    )

    print("=" * 60)
    print("AquaTrace NLP - Experiment", EXPERIMENT)
    print("=" * 60)

    print("Training device:", device_name)

    # ----------------------------------------------
    # Step 2: Load datasets
    # ----------------------------------------------

    train_dataset = load_split(
        "train.csv"
    )

    validation_dataset = load_split(
        "validation.csv"
    )

    print(
        "Training examples:",
        len(train_dataset)
    )

    print(
        "Validation examples:",
        len(validation_dataset)
    )

    # ----------------------------------------------
    # Step 3: Calculate balanced class weights
    # ----------------------------------------------

    training_labels = np.array(
        train_dataset["labels"],
        dtype=np.int64
    )

    missing_classes = (
        set(CLASS_IDS)
        - set(training_labels.tolist())
    )

    if missing_classes:
        raise ValueError(
            f"Missing training classes: {missing_classes}"
        )

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.array(CLASS_IDS),
        y=training_labels
    )

    class_weights = torch.tensor(
        class_weights,
        dtype=torch.float32
    )

    print("\nBalanced class weights:")

    for class_id, weight in zip(
        CLASS_IDS,
        class_weights
    ):

        print(
            f"{ID2LABEL[class_id]:25s}"
            f"{weight.item():.4f}"
        )

    # ----------------------------------------------
    # Step 4: Load pretrained tokenizer
    # ----------------------------------------------

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    # ----------------------------------------------
    # Step 5: Tokenize datasets
    # ----------------------------------------------

    def tokenize_batch(batch):

        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=MAX_LENGTH,
            return_token_type_ids=False
        )

    train_dataset = train_dataset.map(
        tokenize_batch,
        batched=True,
        remove_columns=["text"]
    )

    validation_dataset = validation_dataset.map(
        tokenize_batch,
        batched=True,
        remove_columns=["text"]
    )

    print(
        "\nTokenized columns:",
        train_dataset.column_names
    )

    # ----------------------------------------------
    # Step 6: Dynamic padding
    # ----------------------------------------------

    data_collator = DataCollatorWithPadding(
        tokenizer=tokenizer,
        pad_to_multiple_of=8 if use_cuda else None
    )

    # ----------------------------------------------
    # Step 7: Load pretrained DistilBERT
    # ----------------------------------------------

    model = (
        AutoModelForSequenceClassification
        .from_pretrained(
            MODEL_NAME,
            num_labels=len(LABEL2ID),
            id2label=ID2LABEL,
            label2id=LABEL2ID
        )
    )

    total_parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(
        "\nTotal parameters:",
        f"{total_parameters:,}"
    )

    print(
        "Trainable parameters:",
        f"{trainable_parameters:,}"
    )

    # ----------------------------------------------
    # Step 8: Training configuration
    # ----------------------------------------------

    training_args = TrainingArguments(

        output_dir=str(
            MODEL_DIR / f"checkpoints_{EXPERIMENT}"
        ),

        num_train_epochs=NUM_EPOCHS,

        per_device_train_batch_size=TRAIN_BATCH_SIZE,

        per_device_eval_batch_size=EVAL_BATCH_SIZE,

        gradient_accumulation_steps=1,

        learning_rate=LEARNING_RATE,

        weight_decay=0.01,

        warmup_steps=2,

        optim="adamw_torch",

        eval_strategy="epoch",

        save_strategy="epoch",

        logging_strategy="steps",

        logging_steps=1,

        load_best_model_at_end=True,

        metric_for_best_model="f1",

        greater_is_better=True,

        save_total_limit=2,

        fp16=use_cuda,

        dataloader_num_workers=0,

        report_to="none",

        seed=SEED
    )

    # ----------------------------------------------
    # Step 9: Create weighted Trainer
    # ----------------------------------------------

    trainer = WeightedTrainer(

        model=model,

        args=training_args,

        train_dataset=train_dataset,

        eval_dataset=validation_dataset,

        processing_class=tokenizer,

        data_collator=data_collator,

        compute_metrics=compute_metrics,

        class_weights=class_weights
    )

    # ----------------------------------------------
    # Step 10: Fine-tune DistilBERT
    # ----------------------------------------------

    print("\nStarting weighted DistilBERT fine-tuning...")

    start = time.perf_counter()

    train_result = trainer.train()

    training_time = (
        time.perf_counter() - start
    )

    # ----------------------------------------------
    # Step 11: Evaluate best checkpoint
    # ----------------------------------------------

    print("\nEvaluating best model...")

    start = time.perf_counter()

    prediction_output = trainer.predict(
        validation_dataset
    )

    inference_time = (
        time.perf_counter() - start
    )

    predictions = np.argmax(
        prediction_output.predictions,
        axis=-1
    )

    true_labels = prediction_output.label_ids

    # ----------------------------------------------
    # Step 12: Save final model
    # ----------------------------------------------

    final_model_path = (
        MODEL_DIR / EXPERIMENT
    )

    trainer.save_model(
        str(final_model_path)
    )

    tokenizer.save_pretrained(
        str(final_model_path)
    )

    # ----------------------------------------------
    # Step 13: Calculate evaluation metrics
    # ----------------------------------------------

    metrics = {

        "model": MODEL_NAME,

        "experiment": EXPERIMENT,

        "weighted_loss": True,

        "class_weights": {
            ID2LABEL[i]: class_weights[i].item()
            for i in CLASS_IDS
        },

        "training_examples": len(
            train_dataset
        ),

        "validation_examples": len(
            validation_dataset
        ),

        "device": device_name,

        "total_parameters": total_parameters,

        "trainable_parameters": trainable_parameters,

        "hyperparameters": {

            "epochs": NUM_EPOCHS,

            "train_batch_size": TRAIN_BATCH_SIZE,

            "eval_batch_size": EVAL_BATCH_SIZE,

            "gradient_accumulation_steps": 1,

            "learning_rate": LEARNING_RATE,

            "weight_decay": 0.01,

            "warmup_steps": 2,

            "max_length": MAX_LENGTH,

            "fp16": use_cuda,

            "seed": SEED
        },

        "accuracy": accuracy_score(
            true_labels,
            predictions
        ),

        "precision_macro": precision_score(
            true_labels,
            predictions,
            labels=CLASS_IDS,
            average="macro",
            zero_division=0
        ),

        "recall_macro": recall_score(
            true_labels,
            predictions,
            labels=CLASS_IDS,
            average="macro",
            zero_division=0
        ),

        "f1_macro": f1_score(
            true_labels,
            predictions,
            labels=CLASS_IDS,
            average="macro",
            zero_division=0
        ),

        "training_time_seconds": training_time,

        "inference_time_seconds": inference_time,

        "best_checkpoint":
            trainer.state.best_model_checkpoint,

        "best_metric":
            trainer.state.best_metric,

        "optimizer_updates":
            trainer.state.global_step,

        "training_metrics":
            train_result.metrics,

        "classification_report":
            classification_report(
                true_labels,
                predictions,
                labels=CLASS_IDS,
                target_names=CLASS_NAMES,
                output_dict=True,
                zero_division=0
            ),

        "confusion_matrix":
            confusion_matrix(
                true_labels,
                predictions,
                labels=CLASS_IDS
            ).tolist(),

        "prediction_distribution": {
            ID2LABEL[i]: int(
                np.sum(predictions == i)
            )
            for i in CLASS_IDS
        },

        "class_order": CLASS_NAMES
    }

    # ----------------------------------------------
    # Step 14: Save evaluation results
    # ----------------------------------------------

    metrics_path = (
        EVALUATION_DIR
        / f"distilbert_{EXPERIMENT}_validation.json"
    )

    history_path = (
        EVALUATION_DIR
        / f"distilbert_{EXPERIMENT}_training_history.json"
    )

    with metrics_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    with history_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            trainer.state.log_history,
            file,
            indent=4
        )

    # ----------------------------------------------
    # Step 15: Print final results
    # ----------------------------------------------

    print("\n" + "=" * 60)

    print("VALIDATION CLASSIFICATION REPORT")

    print("=" * 60)

    print(
        classification_report(
            true_labels,
            predictions,
            labels=CLASS_IDS,
            target_names=CLASS_NAMES,
            zero_division=0
        )
    )

    print(
        "Accuracy:",
        round(metrics["accuracy"], 4)
    )

    print(
        "Macro Precision:",
        round(metrics["precision_macro"], 4)
    )

    print(
        "Macro Recall:",
        round(metrics["recall_macro"], 4)
    )

    print(
        "Macro F1:",
        round(metrics["f1_macro"], 4)
    )

    print(
        "Training time:",
        round(training_time, 2),
        "seconds"
    )

    print(
        "Optimizer updates:",
        trainer.state.global_step
    )

    print(
        "\nPrediction distribution:"
    )

    for label, count in (
        metrics["prediction_distribution"].items()
    ):

        print(f"{label:25s}{count}")

    print("\nModel saved:", final_model_path)

    print("Metrics saved:", metrics_path)

    print("Training history saved:", history_path)

    print("\nExperiment completed successfully.")


# ==================================================
# 6. ENTRY POINT
# ==================================================

if __name__ == "__main__":

    main()
