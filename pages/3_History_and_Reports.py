
"""
GeneInsight AI
Stage 13 - History and Reports Dashboard
"""

import sys
import json

from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from application.history import (
    HistoryDatabase,
    matching_explanation
)

from application.report_generator import (
    generate_pdf,
    variant_name
)

from application.batch_service import (
    summarize_results,
    export_csv
)


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="History & Reports | GeneInsight AI",
    page_icon="🧬",
    layout="wide"
)

st.markdown(
    """
    <style>

    .block-container {
        max-width: 1200px;
        padding-top: 2rem;
    }

    h1, h2, h3 {
        letter-spacing: -0.035em;
    }

    div[data-testid="stMetric"] {
        border: 1px solid rgba(128,128,128,0.22);
        border-radius: 18px;
        padding: 20px;
    }

    div.stButton > button,
    div.stDownloadButton > button {
        border-radius: 12px;
        min-height: 45px;
        font-weight: 600;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# =====================================================
# INITIALIZE DATABASE
# =====================================================

try:

    database = HistoryDatabase()

except Exception as error:

    st.error(
        f"Unable to initialize history: {error}"
    )

    st.stop()


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.title("🧬 GeneInsight AI")

    st.caption("Research History & Reports")

    st.divider()

    st.subheader("Storage configuration")

    st.write("**Database:** SQLite")

    st.write("**Storage:** Local")

    st.write("**Saving:** Optional")

    st.write("**Reports:** PDF, CSV, JSON")

    st.divider()

    st.caption(
        "The database is not encrypted. "
        "Use only public or demonstration "
        "research variants."
    )


# =====================================================
# MAIN HEADER
# =====================================================

st.title("History & Reports")

st.write(
    "Save, review and export previous "
    "genomic variant analyses."
)

st.info(
    "This local database is shared by all sessions "
    "running this application. It is designed for "
    "single-user local research use."
)


# =====================================================
# CURRENT SESSION RESULTS
# =====================================================

single = st.session_state.get("result")

batch = st.session_state.get("batch_result")

xai = st.session_state.get("xai_result")

xai_available = matching_explanation(
    single,
    xai
)

st.header("Save Current Analysis")

choices = {}

if single:

    variant = single["sequences"]["variant"]

    prediction = single["prediction"]

    title = variant_name(variant)

    summary = (
        prediction["classification"]
        + " | Score: "
        + f"{prediction['calibrated_score']:.2%}"
    )

    choices["Single variant prediction"] = (
        "Single",
        title,
        summary,
        {
            "single": single
        }
    )

if batch:

    summary = summarize_results(
        batch["results"]
    )

    choices["Batch variant predictions"] = (
        "Batch",
        batch["filename"],
        (
            f"{summary['total']} records | "
            f"{summary['successful']} successful | "
            f"{summary['rejected']} rejected"
        ),
        {
            "batch": batch
        }
    )

if xai_available:

    variant = single["sequences"]["variant"]

    choices["Single prediction with XAI"] = (
        "XAI",
        variant_name(variant),
        "Integrated Gradients explanation",
        {
            "single": single,
            "explanation": xai["explanation"],
            "xai_elapsed_seconds": xai["elapsed"]
        }
    )

if choices:

    selected_type = st.selectbox(
        "Select analysis to save",
        list(choices.keys())
    )

    kind, title, summary, payload = (
        choices[selected_type]
    )

    st.write("**Selected analysis:**", title)

    st.caption(summary)

    consent = st.checkbox(
        "I confirm that this analysis contains "
        "only public or demonstration variants "
        "and may be stored locally."
    )

    if st.button(
        "Save Analysis",
        type="primary",
        use_container_width=True,
        disabled=not consent
    ):

        try:

            record_id, inserted = database.save(
                kind,
                title,
                summary,
                payload
            )

            if inserted:

                st.success(
                    f"Analysis saved: {record_id}"
                )

            else:

                st.info(
                    f"This exact analysis is already "
                    f"saved: {record_id}"
                )

        except Exception as error:

            st.error(
                f"Unable to save analysis: {error}"
            )

else:

    st.caption(
        "No predictions are available in the "
        "current session. Generate an analysis first."
    )

    st.page_link(
        "app.py",
        label="Open Single Variant Analysis",
        icon="🧬"
    )

    st.page_link(
        "pages/1_Batch_Analysis.py",
        label="Open Batch Analysis"
    )


# =====================================================
# HISTORY STATISTICS
# =====================================================

st.divider()

st.header("Research History")

statistics = database.statistics()

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Saved analyses",
    statistics["total"]
)

c2.metric(
    "Single predictions",
    statistics["Single"]
)

c3.metric(
    "Batch analyses",
    statistics["Batch"]
)

c4.metric(
    "XAI reports",
    statistics["XAI"]
)


# =====================================================
# SEARCH AND FILTER
# =====================================================

left, right = st.columns([2, 1])

with left:

    search = st.text_input(
        "Search history",
        placeholder=(
            "Chromosome, variant, filename or ID"
        )
    )

with right:

    kind_filter = st.selectbox(
        "Analysis type",
        ["All", "Single", "Batch", "XAI"]
    )

records = database.list_records(
    search=search,
    kind=kind_filter
)

if records:

    table = pd.DataFrame(records)

    st.dataframe(
        table,
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        f"Showing {len(records)} records "
        "(up to 500 most recent matches)."
    )

else:

    st.info(
        "No saved analyses match your search."
    )


# =====================================================
# VIEW SELECTED ANALYSIS
# =====================================================

if records:

    lookup = {
        row["id"]: row
        for row in records
    }

    record_id = st.selectbox(
        "Select a saved analysis",
        list(lookup.keys()),
        format_func=lambda value: (
            lookup[value]["title"]
            + " | "
            + lookup[value]["kind"]
            + " | "
            + value
        )
    )

    record = database.get_record(record_id)

    if record is None:

        st.warning(
            "This record is no longer available."
        )

        st.stop()

    payload = record["payload"]

    st.divider()

    st.header("Saved Analysis Details")

    st.subheader(record["title"])

    st.caption(
        f"{record['id']} | "
        f"{record['created_at']} | "
        f"{record['kind']}"
    )

    if record["kind"] in ("Single", "XAI"):

        source = payload["single"]

        prediction = source["prediction"]

        a, b, c = st.columns(3)

        a.metric(
            "Predicted class",
            prediction["classification"]
        )

        b.metric(
            "Calibrated score",
            f"{prediction['calibrated_score']:.2%}"
        )

        c.metric(
            "Threshold",
            f"{prediction['threshold']:.2%}"
        )

        st.subheader("HMM Features")

        st.dataframe(
            pd.DataFrame([
                {
                    "feature": key,
                    "value": value
                }
                for key, value
                in prediction[
                    "hmm_features"
                ].items()
            ]),
            hide_index=True,
            use_container_width=True
        )

        if record["kind"] == "XAI":

            explanation = payload[
                "explanation"
            ]

            st.subheader("Saved XAI Results")

            if explanation["completeness_ok"]:

                st.success(
                    "Completeness checks passed."
                )

            else:

                st.warning(
                    "One or more completeness "
                    "checks failed."
                )

            dna_df = pd.DataFrame(
                explanation[
                    "position_attributions"
                ]
            )

            hmm_df = pd.DataFrame(
                explanation[
                    "hmm_attributions"
                ]
            )

            st.bar_chart(
                dna_df.set_index(
                    "relative_position"
                )["context_signed_ig"]
            )

            st.dataframe(
                hmm_df,
                hide_index=True,
                use_container_width=True
            )

            st.download_button(
                "Download DNA Attributions CSV",
                data=dna_df.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name=f"{record_id}_dna.csv",
                mime="text/csv"
            )

            st.download_button(
                "Download HMM Attributions CSV",
                data=hmm_df.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name=f"{record_id}_hmm.csv",
                mime="text/csv"
            )

    elif record["kind"] == "Batch":

        results = payload[
            "batch"
        ]["results"]

        summary = summarize_results(
            results
        )

        a, b, c, d = st.columns(4)

        a.metric("Total", summary["total"])

        b.metric(
            "Pathogenic",
            summary["pathogenic"]
        )

        c.metric(
            "Benign",
            summary["benign"]
        )

        d.metric(
            "Rejected",
            summary["rejected"]
        )

        st.dataframe(
            pd.DataFrame(results),
            hide_index=True,
            use_container_width=True
        )

        st.download_button(
            "Download Batch Results CSV",
            data=export_csv(results),
            file_name=f"{record_id}_batch.csv",
            mime="text/csv"
        )


    # =================================================
    # REPORT GENERATION
    # =================================================

    st.divider()

    st.header("Export Research Report")

    if st.button(
        "Generate PDF Report",
        type="primary",
        use_container_width=True
    ):

        st.session_state.pop(
            "history_pdf",
            None
        )

        try:

            with st.spinner(
                "Preparing research report..."
            ):

                pdf = generate_pdf(record)

            st.session_state["history_pdf"] = {
                "record_id": record_id,
                "content": pdf
            }

        except Exception as error:

            st.error(
                f"Report generation failed: {error}"
            )

    prepared_pdf = st.session_state.get(
        "history_pdf"
    )

    if (
        prepared_pdf
        and prepared_pdf["record_id"] == record_id
    ):

        st.download_button(
            "Download PDF Report",
            data=prepared_pdf["content"],
            file_name=(
                f"GeneInsight_{record_id}.pdf"
            ),
            mime="application/pdf",
            use_container_width=True
        )

    st.download_button(
        "Download Complete Analysis JSON",
        data=json.dumps(
            record,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        ),
        file_name=f"{record_id}.json",
        mime="application/json",
        use_container_width=True
    )


    # =================================================
    # DELETE SELECTED RECORD
    # =================================================

    with st.expander(
        "Delete this analysis"
    ):

        confirmed = st.checkbox(
            "I confirm deletion of this record.",
            key=f"delete_{record_id}"
        )

        if st.button(
            "Delete Selected Analysis",
            disabled=not confirmed
        ):

            database.delete(record_id)

            st.session_state.pop(
                "history_pdf",
                None
            )

            st.rerun()


# =====================================================
# CLEAR DATABASE HISTORY
# =====================================================

st.divider()

with st.expander("Manage All History"):

    st.warning(
        "Clearing history removes every saved analysis "
        "from this local database. Existing downloaded "
        "reports and database backups are not deleted."
    )

    confirmation = st.text_input(
        "Type DELETE ALL to confirm"
    )

    if st.button(
        "Clear All History",
        disabled=confirmation != "DELETE ALL"
    ):

        database.clear()

        st.session_state.pop(
            "history_pdf",
            None
        )

        st.rerun()

    st.caption(
        "Database location: "
        + str(database.path)
    )


st.divider()

st.caption(
    "GeneInsight AI | Academic Research | 2026"
)

st.caption(
    "Not for clinical diagnosis or treatment."
)

