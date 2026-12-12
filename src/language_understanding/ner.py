
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    pipeline
)


class EntityExtractor:

    def __init__(
        self,
        model_name="dslim/bert-base-NER",
        device=None
    ):

        self.model_name = model_name

        if device is None:
            device = (
                0 if torch.cuda.is_available()
                else -1
            )

        self.device = device

        print(
            "NER device:",
            "GPU" if device == 0 else "CPU"
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            use_fast=True
        )

        self.model = (
            AutoModelForTokenClassification
            .from_pretrained(model_name)
        )

        self.pipeline = pipeline(
            task="token-classification",
            model=self.model,
            tokenizer=self.tokenizer,
            aggregation_strategy="simple",
            device=device,
            stride=64
        )

    def extract(self, text):

        if not isinstance(text, str):
            raise TypeError("Text must be a string.")

        if not text.strip():
            return []

        predictions = self.pipeline(text)

        entities = []

        for prediction in predictions:

            start = int(prediction["start"])
            end = int(prediction["end"])

            entity = {

                "text": text[start:end],

                "type": prediction["entity_group"],

                "confidence": float(
                    prediction["score"]
                ),

                "start": start,

                "end": end,

                "method": "transformer",

                "model": self.model_name
            }

            entities.append(entity)

        return entities
