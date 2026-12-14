
import streamlit as st


def render_sidebar():

    with st.sidebar:

        st.header("Investigation Settings")

        top_k = st.slider(
            "Retrieval depth per hop",
            min_value=1,
            max_value=20,
            value=5
        )

        evidence_budget = st.slider(
            "Evidence budget",
            min_value=1,
            max_value=30,
            value=10
        )

        max_claims = st.slider(
            "Maximum candidate claims",
            min_value=1,
            max_value=10,
            value=3
        )

        verification_top_k = st.slider(
            "Verification depth",
            min_value=1,
            max_value=20,
            value=5
        )

        exclude_original_sources = st.checkbox(
            "Require different source files",
            value=True
        )

        st.divider()

        st.subheader("Retrieval methods")

        st.markdown("""
        - BM25 lexical retrieval
        - Semantic vector retrieval
        - Knowledge graph retrieval
        - Reciprocal Rank Fusion
        - Cross-encoder reranking
        """)

        st.divider()

        st.caption(
            "AquaTrace NLP | Scientific investigation"
        )

    return {
        "top_k_per_hop": top_k,
        "evidence_budget": evidence_budget,
        "max_claims": max_claims,
        "verification_top_k": verification_top_k,
        "exclude_original_sources":
            exclude_original_sources
    }
