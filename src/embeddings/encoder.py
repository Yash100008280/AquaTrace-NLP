import numpy as np
import torch

from sentence_transformers import SentenceTransformer


class EmbeddingModel:

    def __init__(
        self,
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        batch_size=32,
        device=None
    ):

        self.model_name = model_name
        self.batch_size = batch_size

        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        print(f"Loading embedding model on {self.device}")

        self.model = SentenceTransformer(
            model_name,
            device=self.device
        )

        dimension = self.model.get_sentence_embedding_dimension()

        if dimension is None:
            raise ValueError("Cannot determine embedding dimension")

        self.dimension: int = dimension

    def encode(self, texts, show_progress=False):

        if isinstance(texts, str):
            texts = [texts]

        if not texts:
            return np.empty(
                (0, self.dimension),
                dtype=np.float32
            )

        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=show_progress
        )

        return np.ascontiguousarray(
            embeddings,
            dtype=np.float32
        )


    def split_text(self, text, overlap=32):

        tokenizer = self.model.tokenizer

        special_tokens = (
            tokenizer.num_special_tokens_to_add(
                pair=False
            )
        )

        max_tokens = (
            self.model.max_seq_length
            - special_tokens
        )

        if not 0 <= overlap < max_tokens:
            raise ValueError("Invalid token overlap")

        encoded = tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
            verbose=False
        )

        offsets = encoded["offset_mapping"]

        segments = []

        stride = max_tokens - overlap

        for start in range(0, len(offsets), stride):

            end = min(start + max_tokens, len(offsets))

            char_start = offsets[start][0]
            char_end = offsets[end - 1][1]

            segments.append({
                "text": text[char_start:char_end],
                "start_char": char_start,
                "end_char": char_end
            })

            if end == len(offsets):
                break

        return segments
