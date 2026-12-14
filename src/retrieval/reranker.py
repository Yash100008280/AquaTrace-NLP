
import math
import time

import torch

from sentence_transformers import CrossEncoder


class CrossEncoderReranker:

    def __init__(
        self,
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
        batch_size=8,
        device=None,
        model=None
    ):

        if batch_size <= 0:
            raise ValueError(
                "batch_size must be positive."
            )

        self.model_name = model_name

        self.batch_size = batch_size

        self.device = (
            device
            if device is not None
            else (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )
        )

        self.model = (
            model
            if model is not None
            else CrossEncoder(
                model_name,
                device=self.device,
                max_length=512
            )
        )

    def rerank(
        self,
        query,
        candidates,
        top_k=5
    ):

        if not query.strip():
            raise ValueError(
                "Query cannot be empty."
            )

        if top_k <= 0:
            raise ValueError(
                "top_k must be positive."
            )

        if not candidates:
            return []

        start = time.perf_counter()

        pairs = [

            (query, candidate["text"])

            for candidate in candidates
        ]

        scores = self.model.predict(

            pairs,

            batch_size=self.batch_size,

            show_progress_bar=False,

            activation_fn=torch.nn.Identity(),

            convert_to_numpy=True
        )

        if len(scores) != len(candidates):

            raise ValueError(
                "Unexpected number of model scores."
            )

        ranked = []

        for candidate, score in zip(
            candidates,
            scores
        ):

            score = float(score)

            if not math.isfinite(score):

                raise ValueError(
                    "Non-finite reranking score."
                )

            ranked.append({

                **candidate,

                "previous_rank": candidate.get(
                    "fusion_rank"
                ),

                "previous_score": candidate.get(
                    "score"
                ),

                "reranker_score": score,

                "reranker_model": self.model_name,

                "retrieval_method": "cross_encoder"
            })

        ranked.sort(

            key=lambda item: (
                -item["reranker_score"],
                item["chunk_id"]
            )
        )

        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000

        results = ranked[:top_k]

        for rank, result in enumerate(
            results,
            start=1
        ):

            result["reranker_rank"] = rank

            result["score"] = (
                result["reranker_score"]
            )

            result["reranking_ms"] = elapsed_ms

        return results
