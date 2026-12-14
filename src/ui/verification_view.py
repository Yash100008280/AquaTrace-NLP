
from collections import Counter

import pandas as pd
import streamlit as st


def render_verification(result):

    st.subheader("Independent Claim Verification")

    claims = result.get(
        "verified_claims", []
    )

    if not claims:

        st.info(
            "No candidate claims were verified."
        )

        return

    counts = Counter(
        item.get("verdict", "UNKNOWN")
        for item in claims
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Supported",
        counts["SUPPORTED"]
    )

    col2.metric(
        "Refuted",
        counts["REFUTED"]
    )

    col3.metric(
        "Conflicting",
        counts["CONFLICTING"]
    )

    col4.metric(
        "Insufficient",
        counts["INSUFFICIENT_EVIDENCE"]
    )

    st.divider()

    for index, claim in enumerate(
        claims, start=1
    ):

        claim_id = claim.get(
            "claim_id", f"C{index}"
        )

        verdict = claim.get(
            "verdict", "UNKNOWN"
        )

        with st.expander(
            f"{claim_id} | {verdict}",
            expanded=True
        ):

            st.markdown("**Candidate claim**")

            st.write(claim["claim"])

            if verdict == "SUPPORTED":

                st.success(
                    "Supporting evidence identified."
                )

            elif verdict == "REFUTED":

                st.error(
                    "Contradicting evidence identified."
                )

            elif verdict == "CONFLICTING":

                st.warning(
                    "Both supporting and contradicting "
                    "evidence were identified."
                )

            else:

                st.warning(
                    "Insufficient evidence for a "
                    "definitive assessment."
                )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Maximum entailment",
                f"{claim.get('max_support', 0):.3f}"
            )

            col2.metric(
                "Maximum contradiction",
                f"{claim.get('max_refutation', 0):.3f}"
            )

            col3.metric(
                "Retrieval attempts",
                claim.get("attempt_count", 0)
            )

            st.caption(
                "NLI scores are model outputs, "
                "not calibrated scientific certainty."
            )

            render_attempt_history(claim)

            st.write(
                "Stop reason:",
                claim.get(
                    "stop_reason", "Not recorded"
                )
            )

            st.write(
                "Conflict search attempted:",
                claim.get(
                    "conflict_checked", False
                )
            )

            st.markdown("**Original claim sources**")

            st.json(
                claim.get("original_sources", []),
                expanded=False
            )

            render_assessments(claim, claim_id)

            for error in claim.get("errors", []):

                st.warning(str(error))


def render_attempt_history(claim):

    history = claim.get(
        "attempt_history", []
    )

    if not history:
        return

    st.markdown("**Corrective retrieval history**")

    rows = []

    for attempt in history:

        rows.append({
            "Attempt": attempt.get("attempt"),
            "Strategy": attempt.get("strategy"),
            "New evidence": attempt.get(
                "new_evidence", 0
            ),
            "Support": attempt.get(
                "max_support"
            ),
            "Refutation": attempt.get(
                "max_refutation"
            ),
            "Verdict": attempt.get(
                "verdict",
                attempt.get("status")
            )
        })

    df = pd.DataFrame(rows)

    st.dataframe(df, hide_index=True)

    scores = df.set_index("Attempt")[
        ["Support", "Refutation"]
    ].dropna(how="all")

    if not scores.empty:

        st.line_chart(scores)

    st.markdown("**Reformulated search queries**")

    for attempt in history:

        st.write(
            f"Attempt {attempt.get('attempt')}: "
            f"{attempt.get('query', '')}"
        )


def render_assessments(claim, claim_id):

    evidence = claim.get(
        "evidence",
        claim.get("assessments", [])
    )

    if not evidence:

        st.info(
            "No verification passages available."
        )

        return

    st.markdown("**Verification evidence**")

    selected = st.selectbox(
        "Inspect evidence passage",
        options=list(range(len(evidence))),
        format_func=lambda i: (
            f"Passage {i + 1} | "
            f"{evidence[i].get('assessment')}"
        ),
        key=f"verification_{claim_id}"
    )

    item = evidence[selected]

    st.write(
        "Source:",
        item.get("source_path")
    )

    st.write(
        "Location:",
        item.get("locator")
    )

    st.write(
        "Assessment:",
        item.get("assessment")
    )

    st.text(item.get("text", ""))

    prediction = item.get("nli")

    if prediction:

        scores = prediction.get(
            "scores", {}
        )

        if scores:

            st.markdown("**NLI probabilities**")

            df = pd.DataFrame([
                {
                    "Label": label,
                    "Probability": value
                }
                for label, value in scores.items()
            ])

            st.bar_chart(
                df.set_index("Label")
            )

    else:

        st.info(
            "NLI was not performed for "
            "this passage."
        )

    st.markdown("**Context validation**")

    st.json(
        item.get("context", {}),
        expanded=False
    )
