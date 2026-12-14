
import time

from pathlib import Path

from src.retrieval.query_analyzer import (
    QueryAnalyzer
)

from src.retrieval.routing_policy import (
    RetrievalRouter
)

from src.retrieval.rank_fusion import (
    reciprocal_rank_fusion
)


ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data" / "processed"


class AdaptiveRetriever:

    def __init__(
        self,
        analyzer=None,
        router=None,
        engine_factories=None
    ):

        self.analyzer = (
            analyzer
            if analyzer is not None
            else QueryAnalyzer(
                use_transformer=False
            )
        )

        self.router = (
            router
            if router is not None
            else RetrievalRouter()
        )

        # Cache initialized retrieval engines.
        self.engines = {}

        self.engine_factories = (
            engine_factories
            if engine_factories is not None
            else {
                "bm25": self.load_bm25,
                "semantic": self.load_semantic,
                "graph": self.load_graph
            }
        )

    @staticmethod
    def load_bm25():

        from src.retrieval.bm25 import BM25

        from src.retrieval.search import load_chunks

        documents = load_chunks()

        retriever = BM25()

        retriever.fit(documents)

        return retriever

    @staticmethod
    def load_semantic():

        from src.retrieval.semantic import (
            SemanticRetriever
        )

        return SemanticRetriever.load(
            DATA / "semantic_index" / "flat"
        )

    @staticmethod
    def load_graph():

        from src.knowledge_graph.graph_retriever import (
            GraphRetriever
        )

        return GraphRetriever(
            use_transformer=False
        )

    def get_engine(self, name):

        if name not in self.engine_factories:

            raise ValueError(
                f"Unknown retrieval engine: {name}"
            )

        if name not in self.engines:

            print(
                f"Initializing {name} retriever..."
            )

            self.engines[name] = (
                self.engine_factories[name]()
            )

        return self.engines[name]

    def execute_engine(
        self,
        name,
        query,
        top_k
    ):

        start = time.perf_counter()

        engine = self.get_engine(name)

        initialization_time = (
            time.perf_counter() - start
        )

        search_start = time.perf_counter()

        results = engine.search(
            query,
            top_k=top_k
        )

        search_time = (
            time.perf_counter() - search_start
        )

        normalized_results = [

            {
                **result,
                "retrieval_method": name,
                "retrieval_rank": rank
            }

            for rank, result in enumerate(
                results,
                start=1
            )
        ]

        return {
            "engine": name,
            "results": normalized_results,
            "result_count": len(normalized_results),
            "initialization_ms": (
                initialization_time * 1000
            ),
            "search_ms": search_time * 1000
        }

    def search(
        self,
        query,
        top_k=5,
        mode="adaptive",
        candidate_k=20,
        rrf_k=60,
        weights=None
    ):

        # Validate retrieval parameters.

        if top_k <= 0:

            raise ValueError(
                "top_k must be positive."
            )

        if candidate_k < top_k:

            raise ValueError(
                "candidate_k must be at least top_k."
            )

        valid_modes = {
            "adaptive",
            "bm25",
            "semantic",
            "graph",
            "all"
        }

        if mode not in valid_modes:

            raise ValueError(
                f"Invalid retrieval mode: {mode}"
            )

        total_start = time.perf_counter()

        # Step 1: Query understanding.

        analysis = self.analyzer.analyze(query)

        # Step 2: Adaptive routing.

        routing = self.router.route(analysis)

        if mode == "adaptive":

            selected = routing["engines"]

        elif mode == "all":

            selected = [
                "bm25",
                "semantic",
                "graph"
            ]

        else:

            selected = [mode]

        executions = {}

        errors = {}

        attempted = []

        # Step 3: Execute retrieval engines.

        def run_engine(name):

            if name in attempted:
                return

            attempted.append(name)

            try:

                executions[name] = (
                    self.execute_engine(
                        name,
                        query,
                        candidate_k
                    )
                )

            except Exception as error:

                errors[name] = {
                    "type": type(error).__name__,
                    "message": str(error)
                }

        for name in selected:

            run_engine(name)

        # Step 4: Fallback retrieval.

        fallback_used = False

        has_results = any(

            execution["result_count"] > 0

            for execution in executions.values()
        )

        if mode == "adaptive" and not has_results:

            for fallback in ["bm25", "semantic"]:

                if fallback in attempted:
                    continue

                fallback_used = True

                run_engine(fallback)

                if executions.get(
                    fallback, {}
                ).get("result_count", 0) > 0:

                    break

        # Step 5: Prepare ranked lists for fusion.

        ranked_lists = {

            name: execution["results"]

            for name, execution
            in executions.items()
        }

        # Step 6: Reciprocal Rank Fusion.

        fusion_start = time.perf_counter()

        fused_results = reciprocal_rank_fusion(

            ranked_lists,

            k=rrf_k,

            weights=weights,

            top_k=top_k
        )

        fusion_ms = (
            time.perf_counter() - fusion_start
        ) * 1000

        # Step 7: Calculate total latency.

        elapsed = (
            time.perf_counter() - total_start
        )

        # Step 8: Return complete retrieval response.

        return {

            "query": query,

            "mode": mode,

            "analysis": analysis,

            "routing": routing,

            "selected_engines": selected,

            "attempted_engines": attempted,

            "loaded_engines": list(
                self.engines.keys()
            ),

            "executions": executions,

            "errors": errors,

            "fallback_used": fallback_used,

            "fused_results": fused_results,

            "fusion_ms": fusion_ms,

            "candidate_k": candidate_k,

            "rrf_k": rrf_k,

            "weights": (
                weights
                if weights is not None
                else {}
            ),

            "total_latency_ms": elapsed * 1000
        }
