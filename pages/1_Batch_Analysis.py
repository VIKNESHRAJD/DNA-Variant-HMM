
"""
GeneInsight AI
Stage 13 - Batch Analysis User Interface
"""

import sys
import csv
import io
import time
import hashlib

from pathlib import Path
from threading import RLock

import pandas as pd
import plotly.express as px
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from application.inference import GeneInsightEngine
from application.genome_service import GenomeService

from application.batch_service import (
    MAX_VARIANTS,
    MAX_FILE_BYTES,
    parse_upload,
    predict_batch,
    summarize_results,
    export_csv
)


# =====================================================
# APPLICATION CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Batch Analysis | GeneInsight AI",
    page_icon="🧬",
    layout="wide"
)


# =====================================================
# APPLE-INSPIRED STYLING
# =====================================================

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

    .hero-title {
        font-size: 2.8rem;
        font-weight: 750;
        letter-spacing: -0.05em;
        margin-bottom: 10px;
    }

    .hero-subtitle {
        color: #86868b;
        font-size: 1.1rem;
        margin-bottom: 25px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# =====================================================
# CONSTANTS
# =====================================================

VALIDATION_PATH = (
    ROOT / "data" / "processed"
    / "splits" / "validation.csv"
)

OPERATING_POINTS = {
    "Balanced precision and recall": "max_f1",
    "Recall-prioritized": "recall_target"
}


# =====================================================
# LOAD EXISTING MODELS
# =====================================================

@st.cache_resource(show_spinner=False)
def load_resources():

    engine = GeneInsightEngine(
        root=ROOT,
        device="cpu"
    )

    genome = GenomeService()

    return engine, genome, RLock()


# =====================================================
# SAMPLE CSV GENERATION
# =====================================================

def create_sample_csv():

    buffer = io.StringIO(newline="")

    writer = csv.writer(buffer)

    writer.writerow([
        "chromosome",
        "position",
        "REF",
        "ALT"
    ])

    valid_chromosomes = {
        *map(str, range(1, 23)),
        "X", "Y", "M", "MT"
    }

    count = 0

    with VALIDATION_PATH.open(
        encoding="utf-8",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            chromosome = row[
                "vcf_chromosome"
            ].strip().upper()

            if chromosome.startswith("CHR"):
                chromosome = chromosome[3:]

            if chromosome not in valid_chromosomes:
                continue

            ref = row["REF"].upper()
            alt = row["ALT"].upper()

            if (
                ref not in {"A", "C", "G", "T"}
                or alt not in {"A", "C", "G", "T"}
                or ref == alt
            ):
                continue

            writer.writerow([
                chromosome,
                row["vcf_position"],
                ref,
                alt
            ])

            count += 1

            if count == 20:
                break

    if count == 0:
        raise ValueError(
            "No supported sample variants found."
        )

    return buffer.getvalue().encode("utf-8")


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.title("🧬 GeneInsight AI")

    st.caption("Genomic Variant Intelligence")

    st.divider()

    st.subheader("Batch configuration")

    st.write("**Model:** CNN + HMM")

    st.write("**Genome:** GRCh38")

    st.write("**Supported variants:** SNVs")

    st.write("**Maximum variants:**", MAX_VARIANTS)

    st.write("**Maximum upload:** 2 MB")

    st.write("**Inference:** CPU")

    st.divider()

    st.write("VIKNESHRAJ D")
    st.write("M.Sc. Data Science")
    st.write("SASTRA Deemed University")

    st.caption("For academic research only.")


# =====================================================
# MAIN HEADER
# =====================================================

st.markdown(
    '<div class="hero-title">'
    'Batch Variant Analysis'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="hero-subtitle">'
    'Analyze multiple genetic variants using '
    'the trained CNN + HMM model.'
    '</div>',
    unsafe_allow_html=True
)

st.info(
    "Only public or demonstration variants should "
    "be uploaded. Do not upload identifiable patient "
    "genomic data. Predictions are for research only."
)

col1, col2, col3 = st.columns(3)

col1.metric(
    "Maximum variants",
    MAX_VARIANTS
)

col2.metric(
    "Supported formats",
    "CSV / VCF"
)

col3.metric(
    "Genome build",
    "GRCh38"
)

st.divider()


# =====================================================
# SAMPLE FILE DOWNLOAD
# =====================================================

st.subheader("1. Prepare your variant file")

with st.expander(
    "Required CSV format"
):

    st.code(
        "chromosome,position,REF,ALT",
        language="text"
    )

    st.write(
        "Positions must use 1-based GRCh38 "
        "genomic coordinates."
    )

    st.caption(
        "VCF files must contain the eight standard "
        "site-level columns without sample genotypes. "
        "The application does not perform quality "
        "filtering using VCF QUAL or FILTER."
    )

try:

    st.download_button(
        "Download 20 Sample Variants",
        data=create_sample_csv(),
        file_name="sample_variants.csv",
        mime="text/csv"
    )

    st.caption(
        "The sample variants come from the "
        "existing development dataset."
    )

except Exception as error:

    st.warning(
        f"Sample file unavailable: {error}"
    )


# =====================================================
# FILE UPLOAD
# =====================================================

st.subheader("2. Upload variants")

uploaded_file = st.file_uploader(
    "Upload a CSV or VCF file",
    type=["csv", "vcf"],
    help="Maximum 500 variants and 2 MB."
)

strategy = st.radio(
    "Classification strategy",
    list(OPERATING_POINTS.keys()),
    horizontal=True
)

confirmed = st.checkbox(
    "I confirm that these variants use GRCh38 "
    "coordinates and contain no identifiable patient data."
)

if uploaded_file is None:

    st.session_state.pop(
        "batch_result",
        None
    )

    st.info(
        "Upload a variant file to begin analysis."
    )

    st.stop()


# =====================================================
# FILE VALIDATION AND PREVIEW
# =====================================================

if uploaded_file.size > MAX_FILE_BYTES:

    st.error(
        "File exceeds the 2 MB upload limit."
    )

    st.stop()

data = uploaded_file.getvalue()

try:

    records = parse_upload(
        uploaded_file.name,
        data
    )

except ValueError as error:

    st.session_state.pop(
        "batch_result",
        None
    )

    st.error(str(error))

    st.stop()

st.success(
    f"{len(records)} variant records loaded."
)

preview_df = pd.DataFrame(records)

st.dataframe(
    preview_df[
        [
            "chromosome",
            "position",
            "REF",
            "ALT"
        ]
    ].head(10),
    hide_index=True,
    use_container_width=True
)

st.caption(
    "Showing the first 10 uploaded records. "
    "Full genome validation happens during analysis."
)

operating_point = OPERATING_POINTS[strategy]

input_key = hashlib.sha256(
    data
    + uploaded_file.name.encode("utf-8")
    + operating_point.encode("utf-8")
).hexdigest()

previous = st.session_state.get("batch_result")

if previous and (
    previous["input_key"] != input_key
    or not confirmed
):

    st.session_state.pop(
        "batch_result",
        None
    )


# =====================================================
# BATCH PREDICTION
# =====================================================

st.subheader("3. Run batch analysis")

if st.button(
    "Analyze All Variants",
    type="primary",
    use_container_width=True,
    disabled=not confirmed
):

    st.session_state.pop(
        "batch_result",
        None
    )

    progress_bar = st.progress(0.0)

    progress_text = st.empty()

    def update_progress(current, total):

        progress_bar.progress(
            current / total
        )

        progress_text.write(
            f"Processed {current}/{total} variants"
        )

    try:

        with st.spinner(
            "Loading trained models..."
        ):

            engine, genome, lock = load_resources()

        start_time = time.perf_counter()

        with lock:

            results = predict_batch(
                records=records,
                engine=engine,
                genome=genome,
                operating_point=operating_point,
                progress_callback=update_progress
            )

        elapsed = (
            time.perf_counter() - start_time
        )

        st.session_state["batch_result"] = {
            "input_key": input_key,
            "filename": uploaded_file.name,
            "results": results,
            "elapsed": elapsed
        }

        progress_text.success(
            "Batch analysis completed."
        )

    except Exception as error:

        progress_bar.empty()

        progress_text.error(
            "Batch analysis stopped because "
            "of an unexpected error."
        )

        st.code(str(error))


# =====================================================
# ANALYSIS RESULTS
# =====================================================

if "batch_result" in st.session_state:

    batch = st.session_state["batch_result"]

    results = batch["results"]

    summary = summarize_results(results)

    df = pd.DataFrame(results)

    st.divider()

    st.header("Batch Analysis Results")

    st.caption(
        f"Source file: {batch['filename']}"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total variants",
        summary["total"]
    )

    col2.metric(
        "Predicted pathogenic",
        summary["pathogenic"]
    )

    col3.metric(
        "Predicted benign",
        summary["benign"]
    )

    col4.metric(
        "Rejected variants",
        summary["rejected"]
    )

    st.caption(
        f"Analysis time: {batch['elapsed']:.3f} seconds"
    )


    # =================================================
    # CLASS DISTRIBUTION
    # =================================================

    st.subheader("Prediction Distribution")

    distribution = pd.DataFrame({
        "Classification": [
            "Benign",
            "Pathogenic",
            "Rejected"
        ],
        "Count": [
            summary["benign"],
            summary["pathogenic"],
            summary["rejected"]
        ]
    })

    figure = px.pie(
        distribution,
        names="Classification",
        values="Count",
        hole=0.60,
        color="Classification",
        color_discrete_map={
            "Benign": "#34C759",
            "Pathogenic": "#FF3B30",
            "Rejected": "#FF9500"
        }
    )

    figure.update_traces(
        textposition="inside",
        textinfo="percent+value"
    )

    figure.update_layout(
        margin=dict(
            l=20, r=20, t=20, b=20
        ),
        legend_title_text=""
    )

    st.plotly_chart(
        figure,
        use_container_width=True
    )


    # =================================================
    # FILTERABLE RESULT TABLE
    # =================================================

    st.subheader("Detailed Variant Predictions")

    selection = st.selectbox(
        "Filter results",
        [
            "All variants",
            "Pathogenic",
            "Benign",
            "Rejected"
        ]
    )

    if selection == "Rejected":

        filtered = df[
            df["status"] == "Rejected"
        ].copy()

    elif selection in [
        "Pathogenic",
        "Benign"
    ]:

        filtered = df[
            df["classification"] == selection
        ].copy()

    else:

        filtered = df.copy()

    st.dataframe(
        filtered[
            [
                "source_row",
                "chromosome",
                "position",
                "REF",
                "ALT",
                "status",
                "classification",
                "calibrated_score",
                "threshold",
                "error"
            ]
        ],
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        f"Showing {len(filtered)} records."
    )


    # =================================================
    # PATHOGENICITY SCORE DISTRIBUTION
    # =================================================

    successful = df[
        df["status"] == "Success"
    ].copy()

    if not successful.empty:

        st.subheader(
            "Pathogenicity Score Distribution"
        )

        successful["calibrated_score"] = (
            pd.to_numeric(
                successful["calibrated_score"]
            )
        )

        histogram = px.histogram(
            successful,
            x="calibrated_score",
            color="classification",
            nbins=20,
            range_x=[0, 1],
            color_discrete_map={
                "Benign": "#34C759",
                "Pathogenic": "#FF3B30"
            }
        )

        histogram.update_layout(
            xaxis_title="Calibrated model score",
            yaxis_title="Number of variants",
            legend_title_text="Prediction"
        )

        st.plotly_chart(
            histogram,
            use_container_width=True
        )


    # =================================================
    # REJECTED VARIANTS
    # =================================================

    if summary["rejected"] > 0:

        with st.expander(
            "Review rejected variants"
        ):

            rejected = df[
                df["status"] == "Rejected"
            ]

            st.dataframe(
                rejected[
                    [
                        "source_row",
                        "chromosome",
                        "position",
                        "REF",
                        "ALT",
                        "error"
                    ]
                ],
                hide_index=True,
                use_container_width=True
            )


    # =================================================
    # DOWNLOAD COMPLETE RESULTS
    # =================================================

    st.divider()

    st.subheader("Export Batch Results")

    st.download_button(
        "Download Complete Results (CSV)",
        data=export_csv(results),
        file_name="geneinsight_batch_results.csv",
        mime="text/csv",
        use_container_width=True
    )

    st.download_button(
        "Download Filtered Results (CSV)",
        data=export_csv(
            filtered.to_dict("records")
        ),
        file_name="geneinsight_filtered_results.csv",
        mime="text/csv",
        use_container_width=True
    )

    st.caption(
        "Results include model scores, thresholds, "
        "HMM features and model provenance."
    )


st.divider()

st.caption(
    "GeneInsight AI | Academic Research | 2026"
)

st.caption(
    "Predictions are not clinical diagnoses "
    "or individual disease-risk estimates."
)

