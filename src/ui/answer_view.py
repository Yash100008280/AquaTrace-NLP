
import streamlit as st


def render_answer(result):

    st.subheader("Investigation Summary")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Supported claims",
        result["supported_count"]
    )

    col2.metric(
        "Citations",
        result["citation_count"]
    )

    col3.metric(
        "Candidate claims",
        len(result["candidate_claims"])
    )

    col4.metric(
        "Processing time",
        f"{result['total_latency_ms'] / 1000:.2f} s"
    )

    if result["abstained"]:

        st.warning(
            "Insufficient verified supporting evidence "
            "for a definitive answer."
        )

    else:

        st.info(
            "Supporting evidence was identified. "
            "Review the findings and unresolved claims."
        )

    st.divider()

    st.markdown(result["answer"])

    st.divider()

    st.download_button(
        label="Download Investigation Report",
        data=result["answer"],
        file_name="aquatrace_report.md",
        mime="text/markdown"
    )
