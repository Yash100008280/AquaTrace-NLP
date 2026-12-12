
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


VALID_LABELS = {
    "entailment",
    "neutral",
    "contradiction"
}


def validate_label_mapping(id2label):

    mapping = {

        int(index): str(label).strip().lower()

        for index, label in id2label.items()
    }

    if set(mapping) != {0, 1, 2}:

        raise ValueError(
            f"Unexpected NLI class IDs: {mapping}"
        )

    if set(mapping.values()) != VALID_LABELS:

        raise ValueError(
            f"Unexpected NLI labels: {mapping}"
        )

    return mapping


def decode_logits(logits, id2label):

    if logits.ndim != 2 or logits.shape[1] != 3:

        raise ValueError(
            "Expected logits with shape (batch_size, 3)."
        )

    mapping = validate_label_mapping(id2label)

    probabilities = torch.softmax(
        logits.float(),
        dim=-1
    )

    results = []

    for row in probabilities:

        predicted_id = int(
            torch.argmax(row).item()
        )

        scores = {

            mapping[index]: float(row[index].item())

            for index in range(3)
        }

        results.append({

            "label": mapping[predicted_id],

            "confidence": scores[
                mapping[predicted_id]
            ],

            "scores": scores
        })

    return results


class InferenceModel:

    def __init__(

        self,

        model_name="cross-encoder/nli-distilroberta-base",

        device=None,

        max_length=512
    ):

        if device is None:

            device = (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )

        self.device = torch.device(device)

        self.model_name = model_name

        self.max_length = max_length

        print("NLI device:", self.device)

        self.tokenizer = (
            AutoTokenizer.from_pretrained(
                model_name
            )
        )

        self.model = (
            AutoModelForSequenceClassification
            .from_pretrained(model_name)
        )

        self.model.to(self.device)

        self.model.eval()

        self.id2label = validate_label_mapping(
            self.model.config.id2label
        )

        self.parameter_count = sum(

            parameter.numel()

            for parameter in self.model.parameters()
        )

        print("NLI label mapping:", self.id2label)

        print(
            "Model parameters:",
            f"{self.parameter_count:,}"
        )

    def compare_batch(

        self,

        pairs,

        batch_size=8
    ):

        if batch_size <= 0:

            raise ValueError(
                "batch_size must be positive."
            )

        pairs = list(pairs)

        for premise, hypothesis in pairs:

            if not isinstance(premise, str):

                raise TypeError(
                    "Premise must be a string."
                )

            if not isinstance(hypothesis, str):

                raise TypeError(
                    "Hypothesis must be a string."
                )

            if not premise.strip():

                raise ValueError(
                    "Premise cannot be empty."
                )

            if not hypothesis.strip():

                raise ValueError(
                    "Hypothesis cannot be empty."
                )

        results = []

        for start in range(
            0,
            len(pairs),
            batch_size
        ):

            batch = pairs[
                start:start + batch_size
            ]

            premises = [
                pair[0] for pair in batch
            ]

            hypotheses = [
                pair[1] for pair in batch
            ]

            # Inspect token lengths before truncation.

            original_tokens = self.tokenizer(

                premises,

                hypotheses,

                truncation=False,

                padding=False,

                verbose=False
            )

            lengths = [

                len(ids)

                for ids in original_tokens["input_ids"]
            ]

            inputs = self.tokenizer(

                premises,

                hypotheses,

                padding=True,

                truncation=True,

                max_length=self.max_length,

                return_tensors="pt",

                return_token_type_ids=False
            )

            inputs = {

                key: value.to(self.device)

                for key, value in inputs.items()
            }

            with torch.inference_mode():

                outputs = self.model(**inputs)

                logits = outputs.logits

            predictions = decode_logits(

                logits,

                self.id2label
            )

            for prediction, length in zip(
                predictions,
                lengths
            ):

                prediction.update({

                    "model": self.model_name,

                    "input_tokens": length,

                    "truncated":
                        length > self.max_length
                })

                results.append(prediction)

        return results

    def compare(self, premise, hypothesis):

        return self.compare_batch(

            [(premise, hypothesis)],

            batch_size=1
        )[0]
