
import math


def validate_k(k):

    if k <= 0:
        raise ValueError("k must be positive.")


def unique_results(retrieved):

    return list(dict.fromkeys(retrieved))


def precision_at_k(retrieved, relevant, k):

    validate_k(k)

    retrieved = unique_results(retrieved)[:k]

    relevant = set(relevant)

    hits = sum(
        item in relevant
        for item in retrieved
    )

    return hits / k


def recall_at_k(retrieved, relevant, k):

    validate_k(k)

    relevant = set(relevant)

    if not relevant:
        return 0.0

    retrieved = unique_results(retrieved)[:k]

    hits = sum(
        item in relevant
        for item in retrieved
    )

    return hits / len(relevant)


def f1_score(precision, recall):

    if precision + recall == 0:
        return 0.0

    return (
        2 * precision * recall
        / (precision + recall)
    )


def reciprocal_rank(retrieved, relevant, k):

    validate_k(k)

    relevant = set(relevant)

    retrieved = unique_results(retrieved)[:k]

    for rank, item in enumerate(
        retrieved,
        start=1
    ):

        if item in relevant:

            return 1 / rank

    return 0.0


def average_precision_at_k(
    retrieved,
    relevant,
    k
):

    validate_k(k)

    relevant = set(relevant)

    if not relevant:
        return 0.0

    retrieved = unique_results(retrieved)[:k]

    hits = 0

    precision_sum = 0.0

    for rank, item in enumerate(
        retrieved,
        start=1
    ):

        if item in relevant:

            hits += 1

            precision_sum += hits / rank

    return precision_sum / len(relevant)


def discounted_cumulative_gain(grades):

    return sum(

        (2 ** grade - 1)
        / math.log2(rank + 1)

        for rank, grade in enumerate(
            grades,
            start=1
        )
    )


def ndcg_at_k(
    retrieved,
    relevance_grades,
    k
):

    validate_k(k)

    retrieved = unique_results(retrieved)[:k]

    actual_grades = [

        relevance_grades.get(item, 0)

        for item in retrieved
    ]

    ideal_grades = sorted(

        relevance_grades.values(),

        reverse=True

    )[:k]

    dcg = discounted_cumulative_gain(
        actual_grades
    )

    idcg = discounted_cumulative_gain(
        ideal_grades
    )

    if idcg == 0:
        return 0.0

    return dcg / idcg


def evaluate_query(
    retrieved,
    relevance_grades,
    k=5
):

    relevant = {

        chunk_id

        for chunk_id, grade
        in relevance_grades.items()

        if grade > 0
    }

    precision = precision_at_k(
        retrieved,
        relevant,
        k
    )

    recall = recall_at_k(
        retrieved,
        relevant,
        k
    )

    return {

        "precision": precision,

        "recall": recall,

        "f1": f1_score(
            precision,
            recall
        ),

        "reciprocal_rank": reciprocal_rank(
            retrieved,
            relevant,
            k
        ),

        "average_precision": (
            average_precision_at_k(
                retrieved,
                relevant,
                k
            )
        ),

        "ndcg": ndcg_at_k(
            retrieved,
            relevance_grades,
            k
        ),

        "hit_rate": float(
            recall > 0
        )
    }
