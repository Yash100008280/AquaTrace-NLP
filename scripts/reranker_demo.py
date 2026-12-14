
from src.retrieval.reranker import (
    CrossEncoderReranker
)


def main():

    reranker = CrossEncoderReranker()

    print("Model:", reranker.model_name)

    print("Device:", reranker.device)

    query = (
        "How does phosphorus contribute "
        "to harmful algal blooms?"
    )

    candidates = [

        {
            "chunk_id": "A",
            "text": (
                "Phosphorus monitoring stations "
                "are located throughout Lake Erie."
            ),
            "fusion_rank": 1,
            "score": 0.0489
        },

        {
            "chunk_id": "B",
            "text": (
                "Excess phosphorus promotes "
                "cyanobacterial growth and "
                "harmful algal blooms."
            ),
            "fusion_rank": 2,
            "score": 0.0478
        },

        {
            "chunk_id": "C",
            "text": (
                "Agricultural phosphorus runoff "
                "stimulates excessive algal growth."
            ),
            "fusion_rank": 3,
            "score": 0.0465
        },

        {
            "chunk_id": "D",
            "text": (
                "Python is a programming language "
                "used for data science."
            ),
            "fusion_rank": 4,
            "score": 0.045
        }
    ]

    results = reranker.rerank(

        query,

        candidates,

        top_k=4
    )

    print("\nQUERY:", query)

    for result in results:

        print("\n" + "=" * 50)

        print(
            "Chunk:",
            result["chunk_id"]
        )

        print(
            "Previous rank:",
            result["previous_rank"]
        )

        print(
            "New rank:",
            result["reranker_rank"]
        )

        print(
            "Cross-encoder score:",
            round(result["reranker_score"], 4)
        )

        print(
            "Text:",
            result["text"]
        )

    if results:

        print(
            "\nReranking time:",
            results[0]["reranking_ms"],
            "ms"
        )


if __name__ == "__main__":

    main()
