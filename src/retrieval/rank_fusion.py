
import math


def reciprocal_rank_fusion(
    ranked_lists,
    k=60,
    weights=None,
    top_k=10
):

    if not math.isfinite(k) or k < 0:
        raise ValueError(
            "k must be finite and non-negative."
        )

    if top_k <= 0:
        raise ValueError(
            "top_k must be positive."
        )

    weights = (
        weights
        if weights is not None
        else {}
    )

    fused = {}

    for engine, results in ranked_lists.items():

        weight = weights.get(engine, 1.0)

        if not math.isfinite(weight) or weight < 0:
            raise ValueError(
                "Weights must be finite and non-negative."
            )

        if weight == 0:
            continue

        seen_chunks = set()

        unique_rank = 0

        for result in results:

            chunk_id = result["chunk_id"]

            if chunk_id in seen_chunks:
                continue

            seen_chunks.add(chunk_id)

            unique_rank += 1

            contribution = (
                weight / (k + unique_rank)
            )

            if chunk_id not in fused:

                fused[chunk_id] = {

                    "chunk_id": chunk_id,

                    "rrf_score": 0.0,

                    "retrieval_methods": [],

                    "engine_ranks": {},

                    "engine_scores": {},

                    "contributions": {},

                    "evidence_by_engine": {}
                }

            entry = fused[chunk_id]

            entry["rrf_score"] += contribution

            entry["retrieval_methods"].append(
                engine
            )

            entry["engine_ranks"][engine] = (
                unique_rank
            )

            entry["engine_scores"][engine] = (
                result.get("score")
            )

            entry["contributions"][engine] = (
                contribution
            )

            entry["evidence_by_engine"][engine] = (
                result.copy()
            )

    ranked = sorted(

        fused.values(),

        key=lambda item: (
            -item["rrf_score"],
            item["chunk_id"]
        )
    )

    final_results = []

    for rank, entry in enumerate(
        ranked[:top_k],
        start=1
    ):

        entry["fusion_rank"] = rank

        entry["retrieval_method"] = "rrf"

        entry["score"] = entry["rrf_score"]

        evidence = entry["evidence_by_engine"]

        # Prefer complete parent chunks.
        representative = (
            evidence.get("bm25")
            or evidence.get("graph")
            or evidence.get("semantic")
        )

        final_results.append({

            **representative,

            **entry
        })

    return final_results
