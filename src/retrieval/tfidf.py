
import math

from collections import Counter

from src.preprocessing.tokenizer import tokenize


class TFIDF:

    def __init__(self):

        self.idf = {}

    def fit(self, documents: list[str]):

        self.idf = {}

        document_frequency = Counter()

        total_documents = len(documents)

        for document in documents:

            unique_tokens = set(tokenize(document))

            document_frequency.update(unique_tokens)

        for term, frequency in document_frequency.items():

            self.idf[term] = (
                math.log(
                    (total_documents + 1)
                    / (frequency + 1)
                ) + 1
            )

        return self

    def transform(self, document: str) -> dict:

        tokens = tokenize(document)

        if not tokens:
            return {}

        counts = Counter(tokens)

        vector = {}

        for term, count in counts.items():

            if term in self.idf:

                tf = count / len(tokens)

                vector[term] = tf * self.idf[term]

        return vector

    def fit_transform(
        self,
        documents: list[str]
    ) -> list[dict]:

        self.fit(documents)

        return [
            self.transform(document)
            for document in documents
        ]


def cosine_similarity(
    vector_a: dict,
    vector_b: dict
) -> float:

    dot_product = sum(
        value * vector_b.get(term, 0.0)
        for term, value in vector_a.items()
    )

    magnitude_a = math.sqrt(
        sum(value ** 2 for value in vector_a.values())
    )

    magnitude_b = math.sqrt(
        sum(value ** 2 for value in vector_b.values())
    )

    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    return dot_product / (
        magnitude_a * magnitude_b
    )
