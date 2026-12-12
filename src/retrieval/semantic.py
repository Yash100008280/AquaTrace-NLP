
import json

from pathlib import Path

from src.embeddings.encoder import EmbeddingModel
from src.retrieval.vector_index import VectorIndex


class SemanticRetriever:

    def __init__(self, encoder=None, index_type="flat"):

        self.encoder = encoder or EmbeddingModel()

        self.index_type = index_type

        self.index = VectorIndex(
            self.encoder.dimension,
            index_type=index_type
        )

        self.documents = []

    def fit(self, documents):

        self.documents = []

        self.index = VectorIndex(
            self.encoder.dimension,
            index_type=self.index_type
        )

        for document in documents:

            segments = self.encoder.split_text(
                document["text"]
            )

            for i, segment in enumerate(segments):

                self.documents.append({
                    **document,
                    "semantic_id": (
                        f"{document['chunk_id']}:semantic:{i}"
                    ),
                    "text": segment["text"],
                    "start_char": segment["start_char"],
                    "end_char": segment["end_char"]
                })

        texts = [
            document["text"]
            for document in self.documents
        ]

        if texts:

            embeddings = self.encoder.encode(
                texts,
                show_progress=True
            )

            self.index.add(embeddings)

        return self

    def search(self, query, top_k=5):

        if not query.strip():
            return []

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        query_embedding = self.encoder.encode(query)

        scores, indices = self.index.search(
            query_embedding,
            top_k=top_k
        )

        results = []

        for score, index in zip(scores[0], indices[0]):

            if index < 0:
                continue

            results.append({
                **self.documents[index],
                "score": float(score),
                "retrieval_method": "semantic"
            })

        return results

    def save(self, directory):

        directory = Path(directory)

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

        self.index.save(directory / "index.faiss")

        with (directory / "metadata.json").open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                self.documents,
                file,
                ensure_ascii=False
            )

        config = {
            "model_name": self.encoder.model_name,
            "dimension": self.encoder.dimension,
            "index_type": self.index_type,
            "normalized": True
        }

        with (directory / "config.json").open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(config, file, indent=2)

    @classmethod
    def load(cls, directory):

        directory = Path(directory)

        with (directory / "config.json").open(
            encoding="utf-8"
        ) as file:

            config = json.load(file)

        encoder = EmbeddingModel(
            model_name=config["model_name"]
        )

        instance = cls(
            encoder=encoder,
            index_type=config["index_type"]
        )

        instance.index = VectorIndex.load(
            directory / "index.faiss"
        )

        with (directory / "metadata.json").open(
            encoding="utf-8"
        ) as file:

            instance.documents = json.load(file)

        if instance.index.index.ntotal != len(
            instance.documents
        ):
            raise ValueError("Index and metadata mismatch")

        if instance.index.dimension != encoder.dimension:
            raise ValueError("Embedding dimension mismatch")

        return instance
