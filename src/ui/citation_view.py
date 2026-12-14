
import pandas as pd
import streamlit as st


def render_citations(result):

    st.subheader("Citation Explorer")

    citations = result.get(
        "citations", []
    )

    findings = result.get(
        "findings", {}
    )

    if not citations:

        st.warning(
            "No verification citations are available."
        )

        return

    citation_map = {
        item["citation_id"]: item
        for item in citations
    }

    st.metric(
        "Unique citations",
        len(citations)
    )

    st.subheader("Claim-to-Citation Mapping")

    rows = []

    for verdict, claims in findings.items():

        for claim in claims:

            rows.append({
                "Claim": claim["claim"],
                "Verdict": verdict,
                "Supporting citations": ", ".join(
                    claim.get(
                        "supporting_citations", []
                    )
                ),
                "Contradicting citations": ", ".join(
                    claim.get(
                        "contradicting_citations", []
                    )
                )
            })

    if rows:

        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True
        )

    st.divider()

    st.subheader("Inspect Citation")

    selected_id = st.selectbox(
        "Select citation",
        options=list(citation_map),
        key="selected_citation"
    )

    citation = citation_map[selected_id]

    st.markdown(
        f"### Citation [{selected_id}]"
    )

    st.write(
        "Source file:",
        citation.get("source_path")
    )

    st.write(
        "Chunk ID:",
        citation.get("chunk_id")
    )

    st.write(
        "Document location:",
        citation.get("locator")
    )

    st.markdown("**Original evidence passage**")

    st.text(
        citation.get("text", "")
    )

    st.divider()

    st.subheader("Associated Claims")

    associated_count = 0

    for verdict, claims in findings.items():

        for claim in claims:

            support = claim.get(
                "supporting_citations", []
            )

            refutation = claim.get(
                "contradicting_citations", []
            )

            if selected_id in support:

                st.info(
                    "Supporting evidence for: "
                    + claim["claim"]
                )

                associated_count += 1

            if selected_id in refutation:

                st.warning(
                    "Contradicting evidence for: "
                    + claim["claim"]
                )

                associated_count += 1

    if associated_count == 0:

        st.info(
            "No associated claim was found."
        )

    st.caption(
        "Citation relationships are based on "
        "automated verification and require review."
    )
