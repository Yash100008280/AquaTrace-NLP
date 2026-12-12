
import math

from collections import Counter, defaultdict

from src.preprocessing.tokenizer import tokenize


class BM25:

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75
    ):

        if k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("Invalid BM25 parameters")

        self.k1 = k1
        self.b = b

        self.documents = []
        self.document_lengths = []

        self.inverted_index = defaultdict(dict)

        self.idf = {}

        self.avgdl = 0.0

    def fit(self, documents: list[dict]):

        self.documents = documents

        self.document_lengths = []

        self.inverted_index.clear()

        self.idf.clear()

        total_documents = len(documents)

        for index, document in enumerate(documents):

            tokens = tokenize(document["text"])

            self.document_lengths.append(len(tokens))

            frequencies = Counter(tokens)

            for term, frequency in frequencies.items():

                self.inverted_index[term][index] = frequency

        if total_documents:

            self.avgdl = (
                sum(self.document_lengths)
                / total_documents
            )

        else:

            self.avgdl = 0.0

        for term, postings in self.inverted_index.items():

            df = len(postings)

            self.idf[term] = math.log(
                1 + (
                    total_documents - df + 0.5
                ) / (
                    df + 0.5
                )
            )

        return self

    def search(
        self,
        query: str,
        top_k: int = 5
    ) -> list[dict]:

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if self.avgdl == 0:
            return []

        query_tokens = set(tokenize(query))

        scores = defaultdict(float)

        for term in sorted(query_tokens):

            postings = self.inverted_index.get(term, {})

            for index, frequency in postings.items():

                document_length = self.document_lengths[index]

                numerator = frequency * (self.k1 + 1)

                denominator = frequency + self.k1 * (
                    1 - self.b
                    + self.b * document_length / self.avgdl
                )

                scores[index] += (
                    self.idf[term]
                    * numerator
                    / denominator
                )

        ranked = sorted(
            scores.items(),
            key=lambda item: (-item[1], item[0])
        )

        return [
            {
                **self.documents[index],
                "score": float(score)
            }
            for index, score in ranked[:top_k]
        ]
