class StructuredAnswerGenerator:

    def generate(self, query, response):
        records = [
            fact for fact in response.get("results", [])
            if fact.get("constraint_status") == "MATCH"
            and fact.get("claim_type") == "measurement_candidate"
        ]

        citations = []
        quality_warnings = []
        findings = {
            "SUPPORTED": [],
            "REFUTED": [],
            "CONFLICTING": [],
            "INSUFFICIENT_EVIDENCE": []
        }

        lines = [
            "# AquaTrace Measurement Report",
            "",
            f"Question: {query}",
            "",
        ]

        if records:
            lines.extend([
                f"Matching records displayed: {len(records)}",
                "",
                "| Parameter | Value | Unit | Date | Station | Source |",
                "|---|---:|---|---|---|---|"
            ])

            for index, fact in enumerate(records, start=1):
                citation_id = f"E{index}"

                evidence = fact.get("evidence", "")

                for field in evidence.split(";"):
                    field = field.strip()

                    if field.startswith((
                        "ResultCommentText:",
                        "ResultLaboratoryCommentText:"
                    )):
                        quality_warnings.append(
                            f"- [{citation_id}] {field}"
                        )

                parameter = fact["parameter"].replace("_", " ")
                value = fact["value"]
                unit = fact.get("raw_unit") or fact["unit"]
                date = fact.get("date") or "Unknown"
                location = fact.get("location") or "Unknown"

                lines.append(
                    f"| {parameter} | {value:g} | {unit} | "
                    f"{date} | {location} | [{citation_id}] |"
                )

                citations.append({
                    "citation_id": citation_id,
                    "chunk_id": fact.get("chunk_id"),
                    "source_path": fact.get("source_path"),
                    "locator": fact.get("locator"),
                    "text": fact.get("evidence", "")
                })

        else:
            lines.append(
                "No eligible matching measurement records "
                "were found in the indexed dataset."
            )

        if quality_warnings:
            lines.extend([
                "",
                "## Measurement quality warnings",
                "",
                *quality_warnings
            ])

        lines.extend(["", "## Sources", ""])

        for citation in citations:
            lines.append(
                f"[{citation['citation_id']}] "
                f"{citation['source_path']} | "
                f"{citation['locator']}"
            )

        lines.extend([
            "",
            "These are dataset-reported measurements, "
            "not independently corroborated scientific claims."
        ])

        return {
            "query": query,
            "answer": "\n".join(lines),
            "findings": findings,
            "citations": citations,
            "citation_count": len(citations),
            "supported_count": 0,
            "measurement_count": len(records),
            "answer_type": "structured_measurements",
            "abstained": not bool(records),
            "requires_human_review": True
        }