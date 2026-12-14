import re
from time import perf_counter

from src.reasoning.answer_generator import AnswerGenerator
from src.reasoning.claim_extractor import ClaimExtractor
from src.reasoning.claim_verifier import ClaimVerifier
from src.reasoning.contradiction_detector import ContradictionDetector
from src.reasoning.corrective_verifier import CorrectiveVerifier
from src.reasoning.evidence_aggregator import EvidenceAggregator
from src.reasoning.multi_hop_retriever import MultiHopRetriever
from src.reasoning.structured_answer import StructuredAnswerGenerator
from src.retrieval.query_constraints import QueryConstraintExtractor
from src.retrieval.structured_retriever import StructuredRetriever


class InvestigationEngine:

    def __init__(
        self,
        retriever=None,
        aggregator=None,
        detector=None,
        extractor=None,
        verifier=None,
        generator=None,
    ):
        self.retriever = retriever or MultiHopRetriever()
        self.aggregator = aggregator or EvidenceAggregator()
        self.detector = detector or ContradictionDetector()
        self.extractor = extractor or ClaimExtractor()

        self.verifier = (
            verifier
            if verifier is not None
            else CorrectiveVerifier(
                verifier=ClaimVerifier(
                    retriever=self.retriever.retriever
                )
            )
        )

        self.generator = generator or AnswerGenerator()

        self.structured_retriever = StructuredRetriever()
        self.structured_generator = StructuredAnswerGenerator()
        self.constraint_extractor = QueryConstraintExtractor()

    def investigate(
        self,
        query,
        top_k_per_hop=5,
        evidence_budget=10,
        max_claims=3,
        verification_top_k=5,
        exclude_original_sources=True,
    ):
        if not isinstance(query, str):
            raise TypeError("Query must be a string.")

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if min(
            top_k_per_hop,
            evidence_budget,
            max_claims,
            verification_top_k,
        ) <= 0:
            raise ValueError("Budgets must be positive.")

        start = perf_counter()
        timings = {}

        constraints = self.constraint_extractor.extract(query)

        measurement_query = (
            bool(constraints["parameters"])
            and (
                bool(constraints["numerical_constraints"])
                or (
                    bool(constraints["years"])
                    and bool(re.search(
                        r"\b(?:measurements?|concentrations?|readings?|levels?)\b",
                        query,
                        re.IGNORECASE,
                    ))
                )
            )
            and not re.search(
                r"\b(?:why|how|compare|trend|average|mean|"
                r"maximum|minimum|cause|effect|change)\b",
                query,
                re.IGNORECASE,
            )
        )

        if measurement_query:
            response = self.structured_retriever.search(
                query,
                top_k=100,
                include_unknown=False,
            )

            answer = self.structured_generator.generate(
                query,
                response,
            )

            claims = []
        else:
            answer = None

        # Stage 1: Multi-hop retrieval
        stage_start = perf_counter()

        investigation = self.retriever.search(
            query,
            top_k_per_hop=top_k_per_hop,
            candidate_k=max(30, top_k_per_hop),
            rerank_k=max(20, top_k_per_hop),
        )

        timings["retrieval_ms"] = (
            perf_counter() - stage_start
        ) * 1000

        # Stage 2: Evidence aggregation
        stage_start = perf_counter()

        aggregated = self.aggregator.aggregate(
            investigation,
            top_k=evidence_budget,
        )

        timings["aggregation_ms"] = (
            perf_counter() - stage_start
        ) * 1000

        # Stage 3: Numerical contradiction detection
        stage_start = perf_counter()

        contradictions = self.detector.scan_measurements(
            aggregated["structured_evidence"]
        )

        timings["contradiction_ms"] = (
            perf_counter() - stage_start
        ) * 1000

        # Stage 4: Candidate claim extraction
        stage_start = perf_counter()

        claims = (
            []
            if measurement_query
            else self.extractor.extract(
                query,
                aggregated["evidence"],
                max_claims=max_claims,
            )
        )

        timings["extraction_ms"] = (
            perf_counter() - stage_start
        ) * 1000

        # Stage 5: Independent corrective verification
        stage_start = perf_counter()

        verified_claims = []

        for candidate in claims:
            excluded_sources = set()

            if exclude_original_sources:
                excluded_sources = {
                    item["source_path"]
                    for item in candidate["origins"]
                    if item.get("source_path")
                }

            try:
                result = self.verifier.verify(
                    candidate["claim"],
                    top_k=verification_top_k,
                    candidate_k=max(
                        30,
                        verification_top_k,
                    ),
                    excluded_sources=excluded_sources,
                )

            except (OSError, RuntimeError) as error:
                result = {
                    "claim": candidate["claim"],
                    "verdict": "INSUFFICIENT_EVIDENCE",
                    "abstained": True,
                    "supporting_evidence": [],
                    "contradicting_evidence": [],
                    "errors": [str(error)],
                }

            verified_claims.append({
                **result,
                "claim_id": candidate["claim_id"],
                "claim_score": candidate["claim_score"],
                "original_sources": candidate["origins"],
            })

        timings["verification_ms"] = (
            perf_counter() - stage_start
        ) * 1000

        # Stage 6: Answer generation
        stage_start = perf_counter()

        if answer is None:
            answer = self.generator.generate(
                query,
                verified_claims,
                contradictions,
                retrieved_evidence=aggregated["evidence"],
            )

        timings["generation_ms"] = (
            perf_counter() - stage_start
        ) * 1000

        return {
            **answer,
            "investigation": investigation,
            "aggregated_evidence": aggregated,
            "contradictions": contradictions,
            "candidate_claims": claims,
            "verified_claims": verified_claims,
            "timings": timings,
            "total_latency_ms": (
                perf_counter() - start
            ) * 1000,
        }