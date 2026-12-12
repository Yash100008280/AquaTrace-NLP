
import streamlit as st

st.set_page_config(
    page_title="AquaTrace NLP",
    page_icon="🌊",
    layout="wide"
)

st.title("AquaTrace NLP")

st.subheader(
    "Multi-Document Water Quality Investigation System"
)

st.sidebar.header("Investigation Settings")

strategy = st.sidebar.selectbox(
    "Retrieval Strategy",
    [
        "Adaptive Retrieval",
        "Lexical Retrieval (BM25)",
        "Semantic Retrieval",
        "Graph Retrieval"
    ]
)

uploaded_files = st.file_uploader(
    "Upload environmental documents",
    type=["pdf", "html", "csv"],
    accept_multiple_files=True
)

query = st.text_area(
    "Enter your investigation question",
    placeholder="How does phosphorus affect algal blooms?"
)

if uploaded_files:
    st.write("Uploaded documents:")

    for file in uploaded_files:
        st.write(file.name)

if st.button("Investigate"):

    if not uploaded_files:
        st.warning("Please upload at least one document.")

    elif not query.strip():
        st.warning("Please enter a question.")

    else:
        st.info(
            "Investigation engine is not implemented yet."
        )

        st.write("Selected strategy:", strategy)
        st.write("Your question:", query)

st.divider()

st.caption(
    "AquaTrace NLP | NLP Examination WS2026 | "
    "Development Phase 1"
)
