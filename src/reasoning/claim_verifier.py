import re
from time import perf_counter

from src.reasoning.verification_context import VerificationContext


class ClaimVerifier:

    def __init__(
        self,
        retriever=None,
        nli_model=None,
        context_checker=None,
        threshold=0.9,
    ):
        if not 0 < threshold <= 1:
            raise ValueError("Threshold must be between 0 and 1.")

        self.threshold = threshold
        self.retriever = retriever
        self.nli_model = nli_model
        self.context_checker = (
            context_checker
            if context_checker is not None
            else VerificationContext()
        )

    def get_retriever(self):
        if self.retriever is None:
            from src.retrieval.investigation_retriever import (
                InvestigationRetriever,
            )

            self.retriever = InvestigationRetriever()

        return self.retriever

    def get_nli_model(self):
        if self.nli_model is None:
            from src.language_understanding.nli import InferenceModel

            self.nli_model = InferenceModel()

        return self.nli_model

    def decide(self, support, refutation):
        supported = support >= self.threshold
        refuted = refutation >= self.threshold

        if supported and refuted:
            return "CONFLICTING"

        if supported:
            return "SUPPORTED"

        if refuted:
            return "REFUTED"

        return "INSUFFICIENT_EVIDENCE"

    def select_evidence_sentences(self, text, claim):
        stopwords = {
            "the", "a", "an", "is", "are",
            "was", "were", "of", "in", "on",
            "to", "and", "for", "there",
            "be", "by", "with", "that",
        }

        def keywords(value):
            return {
                word.rstrip("s")
                for word in re.findall(
                    r"[a-zA-Z]+",
                    value.lower(),
                )
                if word not in stopwords
                and len(word) > 2
            }

        claim_terms = keywords(claim)
        sentences = re.split(r"(?<=[.!?])\s+", text)
        ranked = []

        for sentence in sentences:
            sentence = sentence.strip()

            if len(sentence.split()) < 5:
                continue

            if sentence.endswith("?"):
                continue

            if not sentence[0].isupper():
                continue

            overlap = len(claim_terms & keywords(sentence))

            if overlap == 0:
                continue

            ranked.append((overlap, sentence))

        ranked.sort(
            key=lambda item: item[0],
            reverse=True,
        )

        return [
            sentence
            for _, sentence in ranked[:3]
        ]

    @staticmethod
    def explicit_negation_conflict(claim, evidence):
        def normalize(text):
            return ' '.join(re.findall(r'\b\w+\b', text.casefold()))
        pattern = r'\b(?:do not|does not|did not|not|never)\b'
        a, b = normalize(claim), normalize(evidence)
        if bool(re.search(pattern, a)) == bool(re.search(pattern, b)):
            return False
        return ' '.join(re.sub(pattern, '', a).split()) == ' '.join(re.sub(pattern, '', b).split())

    def verify(
        self,
        claim,
        top_k=10,
        candidate_k=30,
        excluded_sources=None,
        retrieval_query=None,
        excluded_chunks=None,
    ):
        if not isinstance(claim, str):
            raise TypeError("Claim must be a string.")

        claim = claim.strip()

        if not claim:
            raise ValueError("Claim cannot be empty.")

        # CHANGE 2: Prepare the retrieval query
        if (
            retrieval_query is not None
            and not isinstance(retrieval_query, str)
        ):
            raise TypeError("Retrieval query must be a string.")

        retrieval_query = (
            claim
            if retrieval_query is None
            else retrieval_query.strip()
        )

        if not retrieval_query:
            raise ValueError("Retrieval query cannot be empty.")

        excluded_chunks = set(excluded_chunks or [])

        if not 0 < top_k <= candidate_k:
            raise ValueError("Invalid retrieval budget.")

        start = perf_counter()

        excluded_sources = set(excluded_sources or [])

        retriever = self.get_retriever()

        # CHANGE 3: Search using the retrieval query
        response = retriever.search(
            retrieval_query,
            top_k=candidate_k,
            candidate_k=candidate_k,
            rerank_k=candidate_k,
            use_reranker=True,
            use_structured=False,
            mode="all",
        )

        candidates = []
        seen = set()

        for document in response["textual_results"]:
            source = document.get("source_path")

            if not source:
                continue

            if source in excluded_sources:
                continue

            chunk_id = document["chunk_id"]

            # CHANGE 4: Exclude previously examined chunks
            if (
                chunk_id in seen
                or chunk_id in excluded_chunks
            ):
                continue

            seen.add(chunk_id)
            candidates.append(document)

        assessments = []
        supporting = []
        contradicting = []

        max_support = 0.0
        max_refutation = 0.0

        nli_attempts = 0

        for document in candidates:
            if nli_attempts >= top_k:
                break

            text = document["text"]

            context = self.context_checker.check(
                claim,
                text,
            )

            assessment = {
                "chunk_id": document["chunk_id"],
                "source_path": document["source_path"],
                "locator": document.get("locator"),
                "text": text,
                "context": context,
                "nli": None,
                "assessment": "INELIGIBLE",
            }

            if not context["eligible"]:
                assessments.append(assessment)
                continue

            nli_attempts += 1

            nli = self.get_nli_model()

            # IMPORTANT: Verify the original claim,
            # not the reformulated retrieval query.
            prediction = nli.compare(
                text,
                claim,
            )

            assessment["verification_text"] = text
            assessment["verification_scope"] = "chunk"
            assessment["chunk_nli"] = prediction

            # Restrict focused verification to general claims.
            # Keep full context for numerical and temporal claims.
            general_claim = not re.search(
                r"\d|"
                r"\b(?:before|after|during|"
                r"increased|decreased|compared)\b",
                claim,
                flags=re.IGNORECASE,
            )

            if (
                general_claim
                and not prediction.get("truncated", False)
                and max(
                    prediction["scores"]["entailment"],
                    prediction["scores"]["contradiction"],
                ) < self.threshold
            ):
                sentences = self.select_evidence_sentences(
                    text,
                    claim,
                )

                focused_predictions = []

                for sentence in sentences:
                    sentence_context = self.context_checker.check(
                        claim,
                        sentence,
                    )

                    if not sentence_context["eligible"]:
                        continue

                    focused = nli.compare(
                        sentence,
                        claim,
                    )

                    if focused.get("truncated", False):
                        continue

                    focused_predictions.append({
                        "text": sentence,
                        "nli": focused,
                    })

                assessment["focused_predictions"] = (
                    focused_predictions
                )

                decisive = [
                    item
                    for item in focused_predictions
                    if max(
                        item["nli"]["scores"]["entailment"],
                        item["nli"]["scores"]["contradiction"],
                    ) >= self.threshold
                ]

                labels = {
                    item["nli"]["label"]
                    for item in decisive
                }

                # Do not silently select one side when
                # focused passages disagree.
                if decisive and len(labels) == 1:
                    best = max(
                        decisive,
                        key=lambda item: (
                            item["nli"]["confidence"]
                        ),
                    )

                    prediction = best["nli"]

                    assessment["verification_text"] = (
                        best["text"]
                    )

                    assessment["verification_scope"] = (
                        "sentence"
                    )

            assessment["nli"] = prediction

            if prediction.get("truncated", False):
                assessment["assessment"] = "TRUNCATED"
                assessments.append(assessment)
                continue

            scores = prediction["scores"]

            entailment = scores["entailment"]
            contradiction = scores["contradiction"]

            if contradiction >= self.threshold and not self.explicit_negation_conflict(claim, assessment["verification_text"]):
                assessment["assessment"] = "INCONCLUSIVE"
                assessment["decision_reason"] = "NLI contradiction lacks explicit matching proposition and negation."
                assessments.append(assessment)
                continue

            max_support = max(max_support, entailment)
            max_refutation = max(max_refutation, contradiction)

            if entailment >= self.threshold:
                assessment["assessment"] = "SUPPORTING"
                supporting.append(assessment)
            elif contradiction >= self.threshold:
                assessment["assessment"] = "CONTRADICTING"
                contradicting.append(assessment)
            else:
                assessment["assessment"] = "INCONCLUSIVE"

            assessments.append(assessment)

        verdict = self.decide(max_support, max_refutation)

        return {
            "claim": claim,
            # CHANGE 5: Record the retrieval query
            "retrieval_query": retrieval_query,
            "verdict": verdict,
            "threshold": self.threshold,
            "max_support": max_support,
            "max_refutation": max_refutation,
            "candidate_count": len(candidates),
            "retrieved_candidate_count": len(candidates),
            "nli_attempts": nli_attempts,
            "assessed_count": sum(
                item["nli"] is not None
                and item["assessment"] != "TRUNCATED"
                for item in assessments
            ),
            "supporting_evidence": supporting,
            "contradicting_evidence": contradicting,
            "supporting_sources": sorted({
                item["source_path"]
                for item in supporting
            }),
            "contradicting_sources": sorted({
                item["source_path"]
                for item in contradicting
            }),
            "excluded_sources": sorted(excluded_sources),
            "assessments": assessments,
            "retrieval_errors": response.get("errors", []),
            "verification_method": "separate_retrieval_context_nli",
            "requires_human_review": True,
            "latency_ms": (perf_counter() - start) * 1000,
        }
