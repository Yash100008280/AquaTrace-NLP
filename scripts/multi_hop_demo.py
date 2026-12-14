
from src.reasoning.multi_hop_retriever import (
    MultiHopRetriever
)


def main():

    retriever = MultiHopRetriever()

    print("\nAquaTrace Multi-Hop Investigation")

    print("Type 'exit' to stop.")

    while True:

        query = input("\nQuery: ").strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        result = retriever.search(

            query,

            top_k_per_hop=5,

            candidate_k=30,

            rerank_k=20
        )

        print("\n" + "=" * 70)

        print(
            "Strategy:",
            result["plan"]["strategy"]
        )

        for step in result["step_results"]:

            print("\n" + "-" * 70)

            print("STEP:", step["step_id"])

            print("Query:", step["executed_query"])

            print("Status:", step["status"])

            print(
                "Dependencies:",
                step["depends_on"]
            )

            print(
                "Unresolved dependencies:",
                step["unresolved_dependencies"]
            )

            print(
                "Latency:",
                round(step["latency_ms"], 2),
                "ms"
            )

            for index, document in enumerate(
                step["textual_results"],
                start=1
            ):

                print(f"\nEvidence {index}")

                print(
                    "Source:",
                    document["source_path"]
                )

                print(
                    "Locator:",
                    document.get("locator")
                )

                print(document["text"][:350])

            if step["structured_response"]:

                print("\nStructured results:")

                for fact in step[
                    "structured_response"
                ]["results"]:

                    print(
                        fact.get("parameter"),
                        fact.get("normalized_value"),
                        fact.get("normalized_unit"),
                        fact.get("date"),
                        fact.get("constraint_status")
                    )

            if step["errors"]:

                print("Errors:", step["errors"])

        print("\n" + "=" * 70)

        print("INVESTIGATION SUMMARY")

        print(
            "Total steps:",
            result["total_steps"]
        )

        print(
            "Steps with candidates:",
            result["completed_steps"]
        )

        print(
            "Missing steps:",
            result["missing_steps"]
        )

        print(
            "Retrieved chunks:",
            result["total_retrieved"]
        )

        print(
            "Unique chunks:",
            result["unique_evidence_count"]
        )

        print(
            "Duplicates:",
            result["duplicate_count"]
        )

        print(
            "Candidate coverage:",
            f"{result['candidate_coverage']:.2%}"
        )

        print(
            "Verification:",
            result["verification_status"]
        )

        print(
            "Total latency:",
            round(result["total_latency_ms"], 2),
            "ms"
        )


if __name__ == "__main__":

    main()
