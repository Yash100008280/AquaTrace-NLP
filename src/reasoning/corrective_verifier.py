
from time import perf_counter

from src.reasoning.claim_verifier import (
    ClaimVerifier
)

from src.reasoning.query_reformulator import (
    QueryReformulator
)


class CorrectiveVerifier:

    def __init__(
        self,
        verifier=None,
        reformulator=None,
        max_attempts=4,
        patience=2
    ):

        if max_attempts <= 0:
            raise ValueError(
                "max_attempts must be positive."
            )

        if patience <= 0:
            raise ValueError(
                "patience must be positive."
            )

        self.verifier = (
            verifier
            if verifier is not None
            else ClaimVerifier()
        )

        self.reformulator = (
            reformulator
            if reformulator is not None
            else QueryReformulator()
        )

        self.max_attempts = max_attempts

        self.patience = patience

    def verify(
        self,
        claim,
        top_k=10,
        candidate_k=30,
        excluded_sources=None
    ):

        if not claim.strip():
            raise ValueError(
                "Claim cannot be empty."
            )

        if not 0 < top_k <= candidate_k:
            raise ValueError(
                "Invalid retrieval budget."
            )

        start = perf_counter()

        variants = self.reformulator.generate(
            claim
        )

        evidence_store = {}

        history = []

        errors = []

        no_new_count = 0

        max_support = 0.0

        max_refutation = 0.0

        conflict_checked = False

        stop_reason = "query_variants_exhausted"

        while variants and (
            len(history) < self.max_attempts
        ):

            current_verdict = self.verifier.decide(

                max_support,

                max_refutation
            )

            # Preserve conflicting evidence.
            if current_verdict == "CONFLICTING":

                stop_reason = "conflict_detected"

                break

            # After a decisive result, perform
            # one conflict-oriented search.
            if current_verdict in {
                "SUPPORTED",
                "REFUTED"
            }:

                conflict_variants = [

                    item

                    for item in variants

                    if item["strategy"]
                    == "conflict_search"
                ]

                if (
                    conflict_checked
                    or not conflict_variants
                ):

                    stop_reason = (
                        "decisive_evidence"
                    )

                    break

                variant = conflict_variants[0]

                variants.remove(variant)

            else:

                variant = variants.pop(0)

            if (
                variant["strategy"]
                == "conflict_search"
            ):

                conflict_checked = True

            attempt_number = len(history) + 1

            try:

                result = self.verifier.verify(

                    claim,

                    top_k=top_k,

                    candidate_k=candidate_k,

                    excluded_sources=excluded_sources,

                    retrieval_query=variant["query"],

                    excluded_chunks=set(
                        evidence_store
                    )
                )

            except (OSError, RuntimeError) as error:

                errors.append({

                    "attempt": attempt_number,

                    "error": str(error)
                })

                history.append({

                    "attempt": attempt_number,

                    "strategy": variant["strategy"],

                    "query": variant["query"],

                    "status": "FAILED",

                    "new_evidence": 0
                })

                continue

            new_count = 0

            for assessment in result[
                "assessments"
            ]:

                chunk_id = assessment["chunk_id"]

                if chunk_id not in evidence_store:

                    evidence_store[chunk_id] = {

                        **assessment,

                        "retrieval_attempt":
                            attempt_number,

                        "retrieval_strategy":
                            variant["strategy"]
                    }

                    new_count += 1

            max_support = max(

                max_support,

                result["max_support"]
            )

            max_refutation = max(

                max_refutation,

                result["max_refutation"]
            )

            verdict = self.verifier.decide(

                max_support,

                max_refutation
            )

            history.append({

                "attempt": attempt_number,

                "strategy": variant["strategy"],

                "query": variant["query"],

                "status": "COMPLETED",

                "new_evidence": new_count,

                "total_evidence": len(
                    evidence_store
                ),

                "max_support": max_support,

                "max_refutation": max_refutation,

                "verdict": verdict
            })

            errors.extend(
                result.get(
                    "retrieval_errors",
                    []
                )
            )

            if verdict == "CONFLICTING":

                stop_reason = "conflict_detected"

                break

            if (
                verdict in {
                    "SUPPORTED",
                    "REFUTED"
                }
                and conflict_checked
            ):

                stop_reason = "decisive_evidence"

                break

            if new_count == 0:

                no_new_count += 1

            else:

                no_new_count = 0

            if no_new_count >= self.patience:

                stop_reason = "no_new_evidence"

                break

        else:

            if len(history) >= self.max_attempts:

                stop_reason = (
                    "maximum_attempts_reached"
                )

        verdict = self.verifier.decide(

            max_support,

            max_refutation
        )

        evidence = list(
            evidence_store.values()
        )

        supporting = [

            item

            for item in evidence

            if item["assessment"]
            == "SUPPORTING"
        ]

        contradicting = [

            item

            for item in evidence

            if item["assessment"]
            == "CONTRADICTING"
        ]

        abstained = verdict not in {

            "SUPPORTED",

            "REFUTED"
        }

        if verdict == "CONFLICTING":

            message = (
                "Supporting and contradicting "
                "evidence were found. A definitive "
                "conclusion cannot be established."
            )

        elif verdict == "INSUFFICIENT_EVIDENCE":

            message = (
                "Insufficient eligible evidence "
                "was found within the retrieval "
                "budget."
            )

        elif verdict == "SUPPORTED":

            message = (
                "Retrieved evidence supports "
                "the claim under the automated "
                "verification criteria."
            )

        else:

            message = (
                "Retrieved evidence contradicts "
                "the claim under the automated "
                "verification criteria."
            )

        return {

            "claim": claim,

            "verdict": verdict,

            "abstained": abstained,

            "message": message,

            "attempt_count": len(history),

            "max_attempts": self.max_attempts,

            "stop_reason": stop_reason,

            "conflict_checked": conflict_checked,

            "unique_evidence_count": len(
                evidence
            ),

            "max_support": max_support,

            "max_refutation": max_refutation,

            "supporting_evidence": supporting,

            "contradicting_evidence": contradicting,

            "evidence": evidence,

            "attempt_history": history,

            "errors": errors,

            "requires_human_review": True,

            "latency_ms": (
                perf_counter() - start
            ) * 1000
        }
