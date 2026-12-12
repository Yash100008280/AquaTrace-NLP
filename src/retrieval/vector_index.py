
import faiss
import numpy as np


class VectorIndex:

    def __init__(
        self,
        dimension,
        index_type="flat",
        hnsw_m=32,
        ef_search=64
    ):

        self.dimension = dimension
        self.index_type = index_type

        if index_type == "flat":

            self.index = faiss.IndexFlatIP(dimension)

        elif index_type == "hnsw":

            self.index = faiss.IndexHNSWFlat(
                dimension,
                hnsw_m,
                faiss.METRIC_INNER_PRODUCT
            )

            self.index.hnsw.efConstruction = 80
            self.index.hnsw.efSearch = ef_search

        else:

            raise ValueError("Unsupported index type")

    def add(self, embeddings):

        embeddings = np.ascontiguousarray(
            embeddings,
            dtype=np.float32
        )

        if embeddings.ndim != 2:
            raise ValueError("Expected a 2D array")

        if embeddings.shape[1] != self.dimension:
            raise ValueError("Dimension mismatch")

        self.index.add(embeddings)

    def search(self, query_embeddings, top_k=5):

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        query_embeddings = np.ascontiguousarray(
            query_embeddings,
            dtype=np.float32
        )

        if self.index.ntotal == 0:

            n = len(query_embeddings)

            return (
                np.empty((n, 0), dtype=np.float32),
                np.empty((n, 0), dtype=np.int64)
            )

        top_k = min(top_k, self.index.ntotal)

        return self.index.search(
            query_embeddings,
            top_k
        )

    def save(self, path):

        faiss.write_index(self.index, str(path))

    @classmethod
    def load(cls, path):

        instance = cls.__new__(cls)

        instance.index = faiss.read_index(str(path))
        instance.dimension = instance.index.d

        instance.index_type = (
            "hnsw"
            if hasattr(instance.index, "hnsw")
            else "flat"
        )

        return instance
