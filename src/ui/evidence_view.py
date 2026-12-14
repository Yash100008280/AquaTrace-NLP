
from collections import Counter

import pandas as pd
import streamlit as st


def render_evidence(result):

    st.subheader("Retrieved Scientific Evidence")

    aggregated = result.get(
        "aggregated_evidence", {}
    )

    evidence = aggregated.get(
        "evidence", []
    )

    if not evidence:

        st.warning(
            "No retrieved evidence is available."
        )

        return

    sources = Counter(
        item.get("source_path") or "Unknown"
        for item in evidence
    )

    diversity = len(sources) / len(evidence)

    # Summary metrics
    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Evidence passages",
        len(evidence)
    )

    col2.metric(
        "Unique source files",
        len(sources)
    )

    col3.metric(
        "Source diversity",
        f"{diversity:.1%}"
    )

    st.divider()

    # Evidence distribution
    st.subheader("Source Distribution")

    source_df = pd.DataFrame([
        {
            "Source": source,
            "Passages": count
        }
        for source, count in sources.items()
    ])

    st.bar_chart(
        source_df.set_index("Source")
    )

    st.dataframe(
        source_df,
        hide_index=True
    )

    st.divider()

    # Filtering
    st.subheader("Filter Evidence")

    selected_sources = st.multiselect(
        "Source files",
        options=sorted(sources),
        default=sorted(sources),
        key="evidence_sources"
    )

    minimum_score = st.slider(
        "Minimum evidence priority",
        min_value=0.0,
        max_value=1.0,
        value=0.0,
        step=0.05,
        key="evidence_min_score"
    )

    keyword = st.text_input(
        "Search within evidence",
        key="evidence_keyword"
    ).strip().casefold()

    filtered = []

    for item in evidence:

        source = (
            item.get("source_path")
            or "Unknown"
        )

        score = item.get(
            "evidence_score", 0.0
        )

        text = item.get("text", "")

        if source not in selected_sources:
            continue

        if score < minimum_score:
            continue

        if keyword and keyword not in text.casefold():
            continue

        filtered.append(item)

    st.caption(
        f"Showing {len(filtered)} "
        f"of {len(evidence)} passages."
    )

    if not filtered:

        st.info(
            "No evidence matches these filters."
        )

    # Display ranked evidence
    for index, item in enumerate(
        filtered, start=1
    ):

        score = item.get(
            "evidence_score", 0.0
        )

        rank = item.get(
            "evidence_rank", index
        )

        with st.expander(
            f"Rank {rank} | "
            f"Priority {score:.3f}"
        ):

            st.write(
                "Source:",
                item.get("source_path")
            )

            st.write(
                "Chunk ID:",
                item.get("chunk_id")
            )

            st.write(
                "Location:",
                item.get("locator")
            )

            methods = item.get(
                "retrieval_methods", []
            )

            st.write(
                "Retrieval methods:",
                ", ".join(methods)
                or "Unknown"
            )

            steps = item.get(
                "retrieved_steps", []
            )

            st.write(
                "Reasoning steps:",
                ", ".join(steps)
                or "Unknown"
            )

            st.progress(
                min(max(float(score), 0.0), 1.0),
                text="Evidence priority"
            )

            st.caption(
                "Ranking priority, not factual confidence."
            )

            st.markdown("**Evidence passage**")

            st.text(
                item.get("text", "")
            )

            components = item.get(
                "score_components", {}
            )

            if components:

                st.markdown(
                    "**Score components**"
                )

                st.dataframe(
                    pd.DataFrame([
                        {
                            "Component": name,
                            "Score": value
                        }
                        for name, value
                        in components.items()
                    ]),
                    hide_index=True
                )

            history = item.get(
                "retrieval_history", []
            )

            if history:

                st.markdown(
                    "**Retrieval history**"
                )

                st.json(history, expanded=False)

    render_structured_evidence(
        aggregated.get(
            "structured_evidence", []
        )
    )


def render_structured_evidence(facts):

    st.divider()

    st.subheader("Structured Scientific Evidence")

    if not facts:

        st.info(
            "No structured measurements were "
            "retrieved for this investigation."
        )

        return

    rows = []

    for fact in facts:

        rows.append({
            "Parameter": fact.get("parameter"),
            "Value": fact.get("normalized_value"),
            "Unit": fact.get("normalized_unit"),
            "Location": fact.get("location"),
            "Date": fact.get("date"),
            "Claim type": fact.get("claim_type"),
            "Source": fact.get("source_path"),
            "Verification": fact.get(
                "verification_status",
                "unverified"
            )
        })

    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True
    )

    st.caption(
        "Extracted measurements are candidates. "
        "Their context and accuracy require verification."
    )
