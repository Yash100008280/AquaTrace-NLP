
import pandas as pd
import streamlit as st


def render_reasoning(result):

    st.subheader("Multi-hop Reasoning")

    investigation = result.get(
        "investigation", {}
    )

    plan = investigation.get("plan", {})

    steps = investigation.get(
        "step_results", []
    )

    if not steps:

        st.info("No reasoning steps available.")
        return

    coverage = investigation.get(
        "candidate_coverage", 0.0
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Reasoning steps",
        len(steps)
    )

    col2.metric(
        "Candidate coverage",
        f"{coverage:.1%}"
    )

    col3.metric(
        "Missing steps",
        len(investigation.get(
            "missing_steps", []
        ))
    )

    st.write(
        "Decomposition strategy:",
        plan.get("strategy", "Unknown")
    )

    st.progress(
        min(max(float(coverage), 0.0), 1.0)
    )

    st.caption(
        "Candidate evidence coverage does not "
        "establish reasoning correctness."
    )

    st.divider()

    st.subheader("Query Decomposition")

    for index, step in enumerate(
        steps, start=1
    ):

        step_id = step.get(
            "step_id", f"S{index}"
        )

        status = step.get(
            "status", "unknown"
        )

        with st.expander(
            f"{step_id} | {status}",
            expanded=True
        ):

            st.markdown("**Original subquery**")

            st.write(
                step.get("original_subquery")
            )

            st.markdown("**Executed query**")

            st.write(
                step.get("executed_query")
            )

            dependencies = step.get(
                "depends_on", []
            )

            st.write(
                "Dependencies:",
                ", ".join(dependencies)
                or "None"
            )

            unresolved = step.get(
                "unresolved_dependencies", []
            )

            if unresolved:

                st.warning(
                    "Unresolved dependencies: "
                    + ", ".join(unresolved)
                )

            passages = step.get(
                "textual_results", []
            )

            st.write(
                "Retrieved passages:",
                len(passages)
            )

            st.write(
                "Structured matches:",
                step.get(
                    "structured_match_count", 0
                )
            )

            st.write(
                "Latency:",
                f"{step.get('latency_ms', 0):.2f} ms"
            )

            if status == "candidates_found":

                st.success(
                    "Candidate evidence retrieved."
                )

            else:

                st.warning(
                    "Evidence unavailable or "
                    "retrieval incomplete."
                )

            methods = sorted({
                method
                for passage in passages
                for method in passage.get(
                    "retrieval_methods", []
                )
            })

            st.write(
                "Observed retrieval methods:",
                ", ".join(methods)
                or "Not recorded"
            )

            for error in step.get("errors", []):

                st.warning(str(error))

            if passages:

                rows = []

                for passage in passages:

                    rows.append({
                        "Chunk": passage.get(
                            "chunk_id"
                        ),
                        "Source": passage.get(
                            "source_path"
                        ),
                        "Score": passage.get(
                            "score"
                        )
                    })

                st.dataframe(
                    pd.DataFrame(rows),
                    hide_index=True
                )

        if index < len(steps):

            st.markdown("↓")

    st.divider()

    st.subheader("Original Query Constraints")

    st.json(
        plan.get("original_constraints", {}),
        expanded=False
    )
