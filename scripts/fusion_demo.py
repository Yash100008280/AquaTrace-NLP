
from src.retrieval.rank_fusion import (
    reciprocal_rank_fusion
)


def main():

    ranked_lists = {

        "bm25": [
            {"chunk_id": "A", "score": 15.2},
            {"chunk_id": "B", "score": 8.5},
            {"chunk_id": "C", "score": 3.2}
        ],

        "semantic": [
            {"chunk_id": "B", "score": 0.95},
            {"chunk_id": "C", "score": 0.85},
            {"chunk_id": "A", "score": 0.72}
        ],

        "graph": [
            {"chunk_id": "B", "score": 0.90},
            {"chunk_id": "C", "score": 0.80},
            {"chunk_id": "A", "score": 0.60}
        ]
    }

    results = reciprocal_rank_fusion(

        ranked_lists,

        k=60,

        top_k=3
    )

    print("\nReciprocal Rank Fusion")

    for result in results:

        print("\nRank:", result["fusion_rank"])

        print("Chunk:", result["chunk_id"])

        print(
            "RRF score:",
            round(result["rrf_score"], 6)
        )

        print(
            "Engine ranks:",
            result["engine_ranks"]
        )

        print(
            "Contributions:",
            result["contributions"]
        )


if __name__ == "__main__":

    main()
