from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models/expanded"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@st.cache_resource
def load_tfidf():
    return joblib.load(MODEL_DIR / "tfidf/model.joblib")


@st.cache_resource
def load_distilbert():
    path = MODEL_DIR / "distilbert"

    tokenizer = AutoTokenizer.from_pretrained(
        path,
        local_files_only=True,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        path,
        local_files_only=True,
    ).to(DEVICE)

    model.eval()

    return tokenizer, model


def classify(text, model_name):
    if model_name == "TF-IDF":
        model = load_tfidf()
        probabilities = model.predict_proba([text])[0]
        labels = model.classes_.tolist()

    else:
        tokenizer, model = load_distilbert()

        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=256,
        )

        inputs = {
            key: value.to(DEVICE)
            for key, value in inputs.items()
        }

        with torch.inference_mode():
            logits = model(**inputs).logits
            probabilities = torch.softmax(
                logits,
                dim=1,
            )[0].cpu().numpy()

        labels = [
            model.config.id2label[i]
            for i in range(len(probabilities))
        ]

    results = pd.DataFrame({
        "Category": labels,
        "Score": probabilities,
    })

    return results.sort_values(
        "Score",
        ascending=False,
    ).reset_index(drop=True)


def render_classification():
    st.subheader("Scientific Passage Classification")

    st.caption(
        "Experimental classification using "
        "AI-proposed training labels."
    )

    model_name = st.selectbox(
        "Classification model",
        ["DistilBERT", "TF-IDF"],
        key="expanded_classifier_model",
    )

    with st.form("expanded_classification_form"):
        text = st.text_area(
            "Enter a scientific passage",
            height=180,
            placeholder=(
                "Excess phosphorus from agricultural "
                "runoff promotes harmful algal blooms."
            ),
        )

        submitted = st.form_submit_button(
            "Classify passage",
            type="primary",
        )

    if submitted:
        if not text.strip():
            st.warning("Please enter a passage.")
            return

        try:
            with st.spinner("Classifying passage..."):
                results = classify(
                    text.strip(),
                    model_name,
                )

            best = results.iloc[0]
            confidence = float(best["Score"])

            if confidence < 0.50:
                st.warning(
                    f"Uncertain prediction: {best['Category']}. "
                    "Manual review recommended."
                )
            else:
                st.success(
                    f"Predicted category: {best['Category']}"
                )

            st.metric(
                "Model confidence",
                f"{best['Score']:.2%}",
            )

            st.bar_chart(
                results.set_index("Category")["Score"]
            )

            st.dataframe(
                results,
                hide_index=True,
            )

            st.caption(
                "Model scores are not calibrated "
                "scientific certainty estimates."
            )

        except OSError:
            st.error(
                "Model files are missing. Run the "
                "expanded model training scripts first."
            )

        except Exception as error:
            st.exception(error)