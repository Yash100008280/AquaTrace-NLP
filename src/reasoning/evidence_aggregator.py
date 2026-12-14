
import math

from collections import Counter

from src.reasoning.evidence_scorer import (
    EvidenceScorer
)


class EvidenceAggregator:

    def __init__(
        self,
        scorer=None,
        diversity_penalty=0.5,
        coverage_bonus=0.2
    ):

        if (
            not math.isfinite(diversity_penalty)
            or diversity_penalty < 0
        ):
            raise ValueError(
                "Invalid diversity penalty."
            )

        if (
            not math.isfinite(coverage_bonus)
            or coverage_bonus < 0
        ):
            raise ValueError(
                "Invalid coverage bonus."
            )

        self.scorer = (
            scorer
            if scorer is not None
            else EvidenceScorer()
        )

        self.diversity_penalty = diversity_penalty

        self.coverage_bonus = coverage_bonus

    @staticmethod
    def collect_evidence(investigation):

        store = {}

        for step in investigation["step_results"]:

            step_id = step["step_id"]

            for rank, document in enumerate(
                step["textual_results"],
                start=1
            ):

                chunk_id = document["chunk_id"]

                if chunk_id not in store:

                    store[chunk_id] = {

                        **document,

                        "retrieved_steps": [],

                        "retrieval_ranks": [],

                        "retrieval_methods": [],

                        "retrieval_history": []
                    }

                item = store[chunk_id]

                if step_id not in item[
                    "retrieved_steps"
                ]:

                    item["retrieved_steps"].append(
                        step_id
                    )

                item["retrieval_ranks"].append(
                    rank
                )

                methods = document.get(
                    "retrieval_methods",
                    []
                ) or []

                methods = set(methods)

                method = document.get(
                    "retrieval_method"
                )

                if method:
                    methods.add(method)

                item["retrieval_methods"] = sorted(

                    set(item["retrieval_methods"])
                    | methods
                )

                item["retrieval_history"].append({

                    "step_id": step_id,

                    "rank": rank,

                    "score": document.get("score"),

                    "methods": sorted(methods),

                    "text": document["text"],

                    "locator": document.get(
                        "locator"
                    )
                })

        return list(store.values())

    def select_evidence(self, candidates, top_k):

        remaining = list(candidates)

        selected = []

        covered_steps = set()

        source_counts = Counter()

        while remaining and len(selected) < top_k:

            def adjusted_score(item):

                source = (
                    item.get("source_path")
                    or "__unknown_source__"
                )

                repetition = source_counts[source]

                diversity_score = (

                    item["evidence_score"]

                    / (
                        1
                        + self.diversity_penalty
                        * repetition
                    )
                )

                new_steps = (

                    set(item["retrieved_steps"])

                    - covered_steps
                )

                bonus = (

                    self.coverage_bonus

                    * len(new_steps)
                )

                return diversity_score + bonus

            best = sorted(

                remaining,

                key=lambda item: (

                    -adjusted_score(item),

                    item["chunk_id"]
                )

            )[0]

            priority = adjusted_score(best)

            remaining.remove(best)

            selected_item = {

                **best,

                "selection_score": priority,

                "evidence_rank": len(selected) + 1,

                "citation_id": f"E{len(selected) + 1}",

                "verification_status": "unverified"
            }

            selected.append(selected_item)

            covered_steps.update(
                best["retrieved_steps"]
            )

            source = (
                best.get("source_path")
                or "__unknown_source__"
            )

            source_counts[source] += 1

        return selected

    @staticmethod
    def collect_structured(investigation):

        store = {}

        for step in investigation["step_results"]:

            response = step.get(
                "structured_response"
            ) or {}

            for fact in response.get(
                "results", []
            ):

                key = (

                    fact.get("fact_id")
                    or (
                        fact.get("chunk_id"),
                        fact.get("parameter"),
                        fact.get("start"),
                        fact.get("end")
                    )
                )

                if key not in store:

                    store[key] = {

                        **fact,

                        "step_matches": [],

                        "verification_status": "unverified"
                    }

                store[key]["step_matches"].append({

                    "step_id": step["step_id"],

                    "constraint_status": fact.get(
                        "constraint_status"
                    )
                })

        return list(store.values())

    def aggregate(self, investigation, top_k=10):

        if top_k <= 0:
            raise ValueError(
                "top_k must be positive."
            )

        total_steps = len(
            investigation["step_results"]
        )

        candidates = self.collect_evidence(
            investigation
        )

        scored = []

        for candidate in candidates:

            result = self.scorer.score(
                candidate,
                total_steps
            )

            scored.append({

                **candidate,

                **result
            })

        selected = self.select_evidence(
            scored,
            top_k
        )

        covered_steps = {

            step_id

            for item in selected

            for step_id in item["retrieved_steps"]
        }

        all_steps = {

            step["step_id"]

            for step in investigation[
                "step_results"
            ]
        }

        sources = sorted({

            item["source_path"]

            for item in selected

            if item.get("source_path")
        })

        structured = self.collect_structured(
            investigation
        )

        return {

            "query": investigation["query"],

            "candidate_count": len(candidates),

            "selected_count": len(selected),

            "unique_source_count": len(sources),

            "sources": sources,

            "covered_steps": sorted(covered_steps),

            "missing_steps": sorted(
                all_steps - covered_steps
            ),

            "selected_step_coverage": (

                len(covered_steps) / total_steps

                if total_steps
                else 0.0
            ),

            "evidence": selected,

            "structured_evidence": structured,

            "verification_status": "unverified"
        }
