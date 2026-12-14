
from time import perf_counter

from src.reasoning.query_decomposer import (
    QueryDecomposer
)

from src.retrieval.investigation_retriever import (
    InvestigationRetriever
)


class MultiHopRetriever:

    def __init__(
        self,
        decomposer=None,
        retriever=None
    ):

        self.decomposer = (
            decomposer
            if decomposer is not None
            else QueryDecomposer()
        )

        self.retriever = (
            retriever
            if retriever is not None
            else InvestigationRetriever()
        )

    @staticmethod
    def build_step_query(step, plan):

        query = step["query"]

        constraints = plan[
            "original_constraints"
        ]

        # Preserve geographical context.
        for location in constraints["locations"]:

            location = location.replace("_", " ")

            if location.casefold() not in query.casefold():

                query = (
                    query.rstrip("?.")
                    + f" in {location}?"
                )

        # Preserve dates unless the decomposer
        # deliberately separated the years.
        if plan["strategy"] != "TEMPORAL_COMPARISON":

            for date in constraints["dates"]:

                date_text = date["text"]

                if date_text not in query:

                    query += f" {date_text}"

        return query

    @staticmethod
    def merge_evidence(evidence_store, results, step_id):

        for result in results:

            chunk_id = result["chunk_id"]

            if chunk_id not in evidence_store:

                evidence_store[chunk_id] = {

                    **result,

                    "supporting_steps": [],

                    "step_retrievals": []
                }

            evidence = evidence_store[chunk_id]

            if step_id not in evidence["supporting_steps"]:

                evidence["supporting_steps"].append(
                    step_id
                )

            evidence["step_retrievals"].append({

                "step_id": step_id,

                "score": result.get("score"),

                "retrieval_method": result.get(
                    "retrieval_method"
                )
            })

    def search(
        self,
        query,
        top_k_per_hop=5,
        candidate_k=30,
        rerank_k=20,
        use_reranker=True,
        use_structured=True
    ):

        if not (
            0 < top_k_per_hop
            <= rerank_k
            <= candidate_k
        ):

            raise ValueError(
                "Required: 0 < top_k_per_hop "
                "<= rerank_k <= candidate_k"
            )

        start = perf_counter()

        plan = self.decomposer.decompose(query)

        evidence_store = {}

        step_results = []

        step_statuses = {}

        total_retrieved = 0

        for step in plan["steps"]:

            step_id = step["step_id"]

            step_query = self.build_step_query(
                step,
                plan
            )

            unresolved_dependencies = [

                dependency

                for dependency in step["depends_on"]

                if step_statuses.get(dependency)
                != "candidates_found"
            ]

            hop_start = perf_counter()

            try:

                response = self.retriever.search(

                    step_query,

                    top_k=top_k_per_hop,

                    candidate_k=candidate_k,

                    rerank_k=rerank_k,

                    use_reranker=use_reranker,

                    use_structured=use_structured,

                    mode="adaptive"
                )

                textual = response["textual_results"]

                structured = response.get(
                    "structured_response"
                )

                structured_matches = [

                    fact

                    for fact in (
                        structured or {}
                    ).get("results", [])

                    if fact.get("constraint_status")
                    == "matched"
                ]

                status = (

                    "candidates_found"

                    if textual or structured_matches

                    else "no_evidence"
                )

                errors = response.get("errors", [])

            except (OSError, RuntimeError) as error:

                textual = []

                structured = None

                structured_matches = []

                status = "retrieval_failed"

                errors = [str(error)]

            total_retrieved += len(textual)

            self.merge_evidence(
                evidence_store,
                textual,
                step_id
            )

            step_statuses[step_id] = status

            step_results.append({

                "step_id": step_id,

                "original_subquery": step["query"],

                "executed_query": step_query,

                "depends_on": step["depends_on"],

                "unresolved_dependencies": (
                    unresolved_dependencies
                ),

                "status": status,

                "textual_results": textual,

                "structured_response": structured,

                "structured_match_count": len(
                    structured_matches
                ),

                "errors": errors,

                "latency_ms": (
                    perf_counter() - hop_start
                ) * 1000
            })

        evidence = list(
            evidence_store.values()
        )

        evidence.sort(

            key=lambda item: (

                -len(item["supporting_steps"]),

                item["chunk_id"]
            )
        )

        completed_steps = sum(

            step["status"] == "candidates_found"

            for step in step_results
        )

        total_steps = len(step_results)

        missing_steps = [

            step["step_id"]

            for step in step_results

            if step["status"] != "candidates_found"
        ]

        return {

            "query": query,

            "plan": plan,

            "step_results": step_results,

            "evidence": evidence,

            "total_steps": total_steps,

            "completed_steps": completed_steps,

            "missing_steps": missing_steps,

            "total_retrieved": total_retrieved,

            "unique_evidence_count": len(evidence),

            "duplicate_count": (
                total_retrieved - len(evidence)
            ),

            "candidate_coverage": (
                completed_steps / total_steps
                if total_steps
                else 0.0
            ),

            "verification_status": "unverified",

            "total_latency_ms": (
                perf_counter() - start
            ) * 1000
        }
