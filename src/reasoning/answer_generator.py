
class AnswerGenerator:

    def generate(
        self,
        query,
        verified_claims,
        contradictions=None,
        retrieved_evidence=None
    ):

        citations = {}

        findings = {
            "SUPPORTED": [],
            "REFUTED": [],
            "CONFLICTING": [],
            "INSUFFICIENT_EVIDENCE": []
        }

        def register_citation(evidence):

            key = (
                evidence.get("source_path"),
                evidence.get("chunk_id"),
                evidence.get("text")
            )

            if key not in citations:

                citations[key] = {
                    "citation_id": (
                        f"E{len(citations) + 1}"
                    ),
                    "chunk_id": evidence.get(
                        "chunk_id"
                    ),
                    "source_path": evidence.get(
                        "source_path"
                    ),
                    "locator": evidence.get(
                        "locator"
                    ),
                    "text": evidence.get("text")
                }

            return citations[key]["citation_id"]

        for result in verified_claims:

            support_ids = list(dict.fromkeys(
                register_citation(item)
                for item in result.get(
                    "supporting_evidence", []
                )
            ))

            refutation_ids = list(dict.fromkeys(
                register_citation(item)
                for item in result.get(
                    "contradicting_evidence", []
                )
            ))

            verdict = result["verdict"]

            # Never present a decisive finding
            # without its corresponding evidence.
            if (
                verdict == "SUPPORTED"
                and not support_ids
            ):
                verdict = "INSUFFICIENT_EVIDENCE"

            if (
                verdict == "REFUTED"
                and not refutation_ids
            ):
                verdict = "INSUFFICIENT_EVIDENCE"

            if (
                verdict == "CONFLICTING"
                and not (
                    support_ids and refutation_ids
                )
            ):
                verdict = "INSUFFICIENT_EVIDENCE"

            finding = {
                "claim": result["claim"],
                "verdict": verdict,
                "supporting_citations": support_ids,
                "contradicting_citations": refutation_ids,
                "max_support": result.get(
                    "max_support", 0.0
                ),
                "max_refutation": result.get(
                    "max_refutation", 0.0
                ),
                "attempt_count": result.get(
                    "attempt_count", 1
                ),
                "errors": result.get("errors", [])
            }

            findings[verdict].append(finding)

        lines = [
            "# AquaTrace Investigation Report",
            "",
            f"Question: {query}",
            ""
        ]

        sections = [
            ("SUPPORTED", "Supported findings"),
            ("REFUTED", "Refuted candidate claims"),
            ("CONFLICTING", "Conflicting evidence"),
            (
                "INSUFFICIENT_EVIDENCE",
                "Unresolved claims"
            )
        ]

        def format_citations(ids):

            return " ".join(
                f"[{citation}]" for citation in ids
            )

        for verdict, heading in sections:

            lines.append(f"## {heading}")
            lines.append("")

            if not findings[verdict]:

                lines.append(
                    "No findings in this category."
                )

            for item in findings[verdict]:

                claim = item["claim"]

                support = format_citations(
                    item["supporting_citations"]
                )

                refutation = format_citations(
                    item["contradicting_citations"]
                )

                if verdict == "SUPPORTED":

                    lines.append(
                        f"- {claim} {support}"
                    )

                elif verdict == "REFUTED":

                    lines.append(
                        f'- Evidence contradicts '
                        f'the claim "{claim}" '
                        f'{refutation}'
                    )

                elif verdict == "CONFLICTING":

                    lines.append(
                        f'- Unresolved conflict: "{claim}"'
                    )

                    lines.append(
                        f"  Supporting: {support}"
                    )

                    lines.append(
                        f"  Contradicting: {refutation}"
                    )

                else:

                    lines.append(
                        f'- Could not establish: "{claim}"'
                    )

            lines.append("")

        conflicts = (
            contradictions or {}
        ).get("potential_conflicts", [])

        lines.extend([
            "## Potential numerical conflicts",
            ""
        ])

        if conflicts:

            for conflict in conflicts:

                lines.append(
                    f"- Facts {conflict.get('fact_a')} "
                    f"and {conflict.get('fact_b')}: "
                    f"{conflict.get('reason')}"
                )

        else:

            lines.append(
                "No potential numerical conflicts "
                "were detected among the examined facts."
            )

        lines.extend([
            "",
            "## Inferred relationships",
            "",
            "No automatically verified multi-hop "
            "inferences are asserted.",
            "",
            ""
        ])


        fallback_evidence = []

        if not findings["SUPPORTED"]:

            lines.extend([
                "",
                "## Retrieved evidence (not independently verified)",
                "",
                "The following passages are retrieval results, "
                "not verified scientific conclusions.",
                ""
            ])

            seen_sources = set()

            for item in retrieved_evidence or []:

                source = item.get("source_path")
                text = item.get("text")

                if not source or not isinstance(text, str):
                    continue

                if not text.strip() or source in seen_sources:
                    continue

                citation_id = register_citation(item)

                fallback_evidence.append({
                    **item,
                    "citation_id": citation_id,
                    "verification_status": "UNVERIFIED"
                })

                seen_sources.add(source)

                excerpt = " ".join(text.split())

                lines.append(
                    f"- [{citation_id}] {excerpt}"
                )
                lines.append("")

                if len(fallback_evidence) >= 3:
                    break

            if not fallback_evidence:
                lines.append("No usable passages retrieved.")

        lines.extend(["", "## Sources", ""])

        for citation in citations.values():

            lines.append(
                f"[{citation['citation_id']}] "
                f"{citation['source_path']} | "
                f"{citation['locator']}"
            )

        abstained = not bool(
            findings["SUPPORTED"]
        )

        if abstained:

            lines.extend([
                "",
                "## Conclusion",
                "",
                "Insufficient verified supporting "
                "evidence to provide a definitive answer."
            ])

        lines.extend([
            "",
            "Automated evidence assessment. "
            "Scientific conclusions require human review."
        ])

        return {
            "query": query,
            "answer": "\n".join(lines),
            "findings": findings,
            "citations": list(citations.values()),
            "citation_count": len(citations),
            "supported_count": len(
                findings["SUPPORTED"]
            ),
            "abstained": abstained,
            "fallback_evidence": fallback_evidence,
            "fallback_count": len(fallback_evidence),
            "answer_type": (
                "verified_findings"
                if not abstained
                else "retrieved_evidence"
                if fallback_evidence
                else "abstention"
            ),
            "requires_human_review": True
        }
