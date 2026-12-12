
from src.retrieval.tfidf import (
    TFIDF,
    cosine_similarity
)


def find_near_duplicates(
    documents: list[dict],
    threshold: float = 0.90
) -> list[dict]:

    if not 0 <= threshold <= 1:
        raise ValueError("Invalid threshold")

    texts = [
        document["text"]
        for document in documents
    ]

    model = TFIDF()

    vectors = model.fit_transform(texts)

    candidates = []

    for i in range(len(documents)):

        for j in range(i + 1, len(documents)):

            similarity = cosine_similarity(
                vectors[i],
                vectors[j]
            )

            if similarity >= threshold:

                candidates.append({
                    "document_a": documents[i]["document_id"],
                    "document_b": documents[j]["document_id"],
                    "similarity": round(similarity, 6),
                    "status": "review_required"
                })

    return candidates
