import json

import streamlit as st

from src.reasoning.investigation_engine import InvestigationEngine
from src.ui.answer_view import render_answer
from src.ui.citation_view import render_citations
from src.ui.classification_view import render_classification
from src.ui.contradiction_view import render_contradictions
from src.ui.evidence_view import render_evidence
from src.ui.reasoning_view import render_reasoning
from src.ui.sidebar import render_sidebar
from src.ui.verification_view import render_verification

st.set_page_config(
    page_title="AquaTrace NLP",
    page_icon="🌊",
    layout="wide",
)


@st.cache_resource
def load_engine():
    return InvestigationEngine()


def initialize_state():
    if "result" not in st.session_state:
        st.session_state["result"] = None

    if "submitted_query" not in st.session_state:
        st.session_state["submitted_query"] = None


def main():
    initialize_state()

    st.title("🌊 AquaTrace NLP")
    st.caption("Intelligent Scientific Evidence Investigation System")

    mode = st.sidebar.radio(
        "Application mode",
        [
            "Scientific Investigation",
            "Passage Classification",
        ],
    )

    if mode == "Passage Classification":
        render_classification()
        return

    settings = render_sidebar()

    st.subheader("Investigate a scientific question")

    with st.form("investigation_form"):
        query = st.text_area(
            "Enter your question",
            placeholder="How does phosphorus contribute to harmful algal blooms?",
            height=100,
        )

        submitted = st.form_submit_button(
            "Investigate",
            type="primary",
        )

    if submitted:
        if not query.strip():
            st.warning("Please enter a scientific question.")
        else:
            # Clear previous results before starting a new investigation.
            st.session_state["result"] = None
            st.session_state["submitted_query"] = query.strip()

            try:
                with st.spinner(
                    "Retrieving evidence and verifying scientific claims..."
                ):
                    engine = load_engine()
                    result = engine.investigate(
                        query.strip(),
                        **settings,
                    )
                    st.session_state["result"] = result

            except Exception as error:
                st.error("The investigation could not be completed.")
                st.exception(error)

    result = st.session_state["result"]

    if result is not None:
        st.caption(f"Results for: {st.session_state['submitted_query']}")

        (
            answer_tab,
            evidence_tab,
            citation_tab,
            reasoning_tab,
            verification_tab,
            contradiction_tab,
            debug_tab,
        ) = st.tabs([
            "Investigation Report",
            "Evidence",
            "Citations",
            "Reasoning",
            "Verification",
            "Contradictions",
            "Technical Details",
        ])

        with answer_tab:
            render_answer(result)

        with evidence_tab:
            render_evidence(result)

        with citation_tab:
            render_citations(result)

        with reasoning_tab:
            render_reasoning(result)

        with verification_tab:
            render_verification(result)

        with contradiction_tab:
            render_contradictions(result)

        with debug_tab:
            st.subheader("Complete Investigation Data")
            st.json(result)

            st.download_button(
                label="Download Investigation JSON",
                data=json.dumps(
                    result,
                    indent=2,
                    ensure_ascii=False,
                ),
                file_name="aquatrace_investigation.json",
                mime="application/json",
            )

    else:
        st.info("Enter a question to begin a scientific investigation.")

        st.markdown(
            """
### Example questions

- What is microcystin?
- How does phosphorus affect algal blooms?
- How do harmful algal blooms affect human health?
- How does agricultural runoff lead to oxygen depletion?
- Compare phosphorus measurements in 2022 and 2023.
"""
        )

    st.divider()

    st.caption(
        "Automated scientific evidence assessment. Results require human review."
    )


if __name__ == "__main__":
    main()