
import time

from src.retrieval.adaptive_retriever import (
    AdaptiveRetriever
)

from src.retrieval.reranker import (
    CrossEncoderReranker
)

from src.retrieval.structured_retriever import (
    StructuredRetriever
)


class InvestigationRetriever:

    def __init__(self):

        self.adaptive = AdaptiveRetriever()

        self.reranker = None

        self.structured = None

    def get_reranker(self):

        if self.reranker is None:

            self.reranker = (
                CrossEncoderReranker()
            )

        return self.reranker

    def get_structured(self):

        if self.structured is None:

            self.structured = (
                StructuredRetriever()
            )

        return self.structured

    def search(
        self,
        query,
        top_k=5,
        candidate_k=30,
        rerank_k=20,
        use_reranker=True,
        use_structured=True,
        mode="adaptive"
    ):

        if not (
            0 < top_k <= rerank_k <= candidate_k
        ):

            raise ValueError(
                "Required: "
                "0 < top_k <= rerank_k <= candidate_k"
            )

        start = time.perf_counter()

        # Stage 1: Adaptive retrieval and RRF.

        response = self.adaptive.search(

            query,

            top_k=rerank_k,

            candidate_k=candidate_k,

            mode=mode
        )

        candidates = response["fused_results"]

        errors = {}

        reranking_ms = 0.0

        reranking_used = False

        # Stage 2: Cross-encoder reranking.

        if use_reranker and candidates:

            rerank_start = time.perf_counter()

            try:

                reranker = self.get_reranker()

                final_results = reranker.rerank(

                    query,

                    candidates,

                    top_k=top_k
                )

                reranking_used = True

            except (OSError, RuntimeError) as error:

                errors["reranker"] = str(error)

                final_results = candidates[:top_k]

            reranking_ms = (
                time.perf_counter() - rerank_start
            ) * 1000

        else:

            final_results = candidates[:top_k]

        # Stage 3: Structured evidence.

        structured_response = None

        analysis = response["analysis"]

        requires_structured = (

            analysis["requires_temporal_filter"]

            or analysis["requires_numerical_evidence"]
        )

        if use_structured and requires_structured:

            try:

                structured = self.get_structured()

                structured_response = (
                    structured.search(

                        query,

                        top_k=top_k,

                        include_unknown=True
                    )
                )

            except OSError as error:

                errors["structured"] = str(error)

        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000

        return {

            "query": query,

            "analysis": analysis,

            "selected_engines": (
                response["selected_engines"]
            ),

            "candidate_count": len(candidates),

            "rrf_results": candidates,

            "textual_results": final_results,

            "structured_response": (
                structured_response
            ),

            "reranking_used": reranking_used,

            "reranking_ms": reranking_ms,

            "retrieval_ms": (
                response["total_latency_ms"]
            ),

            "total_latency_ms": elapsed_ms,

            "errors": {

                **response["errors"],

                **errors
            }
        }
