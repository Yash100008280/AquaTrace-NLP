
from collections import Counter

import pandas as pd
import streamlit as st


def render_contradictions(result):

    st.subheader(
        "Context-aware Contradiction Analysis"
    )

    analysis = result.get(
        "contradictions", {}
    )

    comparisons = analysis.get(
        "comparisons", []
    )

    conflicts = analysis.get(
        "potential_conflicts", []
    )

    counts = Counter(
        item.get("label", "UNKNOWN")
        for item in comparisons
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Examined pairs",
        analysis.get("examined_pairs", 0)
    )

    col2.metric(
        "Potential conflicts",
        len(conflicts)
    )

    col3.metric(
        "Insufficient context",
        counts["INSUFFICIENT_CONTEXT"]
    )

    if analysis.get("truncated", False):

        st.warning(
            "The comparison budget was reached. "
            "Not all pairs were examined."
        )

    if not comparisons:

        st.info(
            "No comparable measurement pairs "
            "were examined."
        )

        return

    st.divider()

    st.subheader("Comparison Distribution")

    df = pd.DataFrame([
        {
            "Category": label,
            "Count": count
        }
        for label, count in counts.items()
    ])

    st.bar_chart(
        df.set_index("Category")
    )

    st.dataframe(
        df,
        hide_index=True
    )

    st.divider()

    st.subheader("Inspect Comparisons")

    selected_labels = st.multiselect(
        "Comparison categories",
        options=sorted(counts),
        default=sorted(counts),
        key="contradiction_categories"
    )

    filtered = [
        item
        for item in comparisons
        if item.get("label", "UNKNOWN")
        in selected_labels
    ]

    st.caption(
        f"Showing {len(filtered)} comparisons."
    )

    facts = result.get(
        "aggregated_evidence", {}
    ).get("structured_evidence", [])

    fact_map = {
        item["fact_id"]: item
        for item in facts
        if item.get("fact_id")
    }

    for index, item in enumerate(
        filtered[:50], start=1
    ):

        label = item.get("label", "UNKNOWN")

        with st.expander(
            f"Comparison {index} | {label}"
        ):

            st.write(
                "Reason:",
                item.get("reason")
            )

            col1, col2 = st.columns(2)

            with col1:

                st.markdown("**Fact A**")

                render_fact(
                    fact_map.get(
                        item.get("fact_a"), {}
                    ),
                    item.get("source_a")
                )

            with col2:

                st.markdown("**Fact B**")

                render_fact(
                    fact_map.get(
                        item.get("fact_b"), {}
                    ),
                    item.get("source_b")
                )

            st.write(
                "Absolute difference:",
                item.get("absolute_difference")
            )

            st.markdown(
                "**Context comparison**"
            )

            st.json(
                item.get("context", {}),
                expanded=False
            )

    if len(filtered) > 50:

        st.caption(
            "Only the first 50 comparisons "
            "are displayed."
        )

    if not conflicts:

        st.info(
            "No potential contradictions were "
            "detected among the examined pairs. "
            "This does not prove that the "
            "dataset is conflict-free."
        )


def render_fact(fact, source):

    if not fact:

        st.write("Source:", source)

        st.caption(
            "Full fact metadata unavailable."
        )

        return

    st.write(
        "Parameter:",
        fact.get("parameter")
    )

    st.write(
        "Value:",
        fact.get("normalized_value"),
        fact.get("normalized_unit")
    )

    st.write(
        "Location:",
        fact.get("location")
    )

    st.write(
        "Date:",
        fact.get("date")
    )

    st.write(
        "Measurement ID:",
        fact.get("measurement_id")
    )

    st.write(
        "Source:",
        fact.get("source_path", source)
    )

    st.caption(
        fact.get(
            "sentence",
            fact.get("evidence", "")
        )
    )
  