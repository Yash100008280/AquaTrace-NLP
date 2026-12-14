from pathlib import Path

import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "models" / "expanded" / "distilbert"


class DocumentClassifier:

    def __init__(self, model_path=None, device=None):

        self.model_path = Path(model_path or MODEL_PATH)

        self.device = torch.device(
            device or (
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            local_files_only=True
        )

        self.model = (
            AutoModelForSequenceClassification
            .from_pretrained(
                self.model_path,
                local_files_only=True
            )
            .to(self.device)
        )

        self.model.eval()

    @torch.inference_mode()
    def classify(self, text):

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Text cannot be empty")

        inputs = self.tokenizer(
            text,
            truncation=True,
            max_length=256,
            return_token_type_ids=False,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        logits = self.model(**inputs).logits

        probabilities = torch.softmax(
            logits.float(), dim=-1
        )[0].cpu().tolist()

        predicted_id = max(
            range(len(probabilities)),
            key=probabilities.__getitem__
        )

        return {
            "label": self.model.config.id2label[predicted_id],
            "confidence": probabilities[predicted_id],
            "probabilities": {
                self.model.config.id2label[i]: probability
                for i, probability in enumerate(probabilities)
            }
        }