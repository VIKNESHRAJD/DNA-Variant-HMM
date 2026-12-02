
"""
GeneInsight AI
Stage 13 - Explainable AI Dashboard
"""

import sys
import json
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

from application.explainability import (
    explain_variant
)


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Explainable AI | GeneInsight AI",
    page_icon="🧬",
    layout="wide"
)


# =====================================================
# UI STYLING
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
# LOAD FROZEN MODEL
# =====================================================

@st.cache_resource(show_spinner=False)
def load_engine():

    return (
        GeneInsightEngine(
            root=ROOT,
            device="cpu"
        ),
        RLock()
    )


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.title("🧬 GeneInsight AI")

    st.caption("Explainable Intelligence")

    st.divider()

    st.subheader("Explanation configuration")

    st.write("**Model:** CNN + HMM")

    st.write(
        "**Method:** Integrated Gradients"
    )

    st.write("**Initial steps:** 128")

    st.write("**Retry steps:** 512")

    st.write("**Device:** CPU")

    st.write("**Output:** Raw model logit")

    st.divider()

    st.write("VIKNESHRAJ D")
    st.write("M.Sc. Data Science")
    st.write("Department of Mathematics")
    st.write("SASTRA Deemed University")

    st.caption("Academic research only.")


# =====================================================
# PAGE HEADER
# =====================================================

st.markdown(
    '<div class="hero-title">'
    'Explainable AI'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="hero-subtitle">
        Explore the factors influencing
        DNA variant predictions.
    </div>
    """,
    unsafe_allow_html=True
)

st.info(
    "Attributions describe the mathematical "
    "behaviour of the trained model. "
    "They do not establish biological causation "
    "or clinical significance."
)


# =====================================================
# RETRIEVE SINGLE VARIANT PREDICTION
# =====================================================

source = st.session_state.get("result")

if source is None:

    st.session_state.pop(
        "xai_result",
        None
    )

    st.warning(
        "No single variant prediction is available."
    )

    st.write(
        "Analyze a DNA variant on the main "
        "application page first."
    )

    st.page_link(
        "app.py",
        label="Open Single Variant Analysis",
        icon="🧬"
    )

    st.stop()


sequences = source["sequences"]
prediction = source["prediction"]
variant = sequences["variant"]


# =====================================================
# PREDICTION SUMMARY
# =====================================================

st.header("Selected Variant")

st.subheader(
    f"{variant['chromosome']}:"
    f"{variant['position']:,} | "
    f"{prediction['mutation']}"
)

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Predicted classification",
    prediction["classification"]
)

c2.metric(
    "Calibrated score",
    f"{prediction['calibrated_score']:.2%}"
)

c3.metric(
    "Decision threshold",
    f"{prediction['threshold']:.2%}"
)

c4.metric(
    "Sequence length",
    "201 bp"
)

st.caption(
    "Prediction retrieved from the most recent "
    "single variant analysis in this session."
)


# =====================================================
# IDENTIFY THE CURRENT PREDICTION
# =====================================================

identity_data = {
    "variant": variant,
    "reference": sequences["reference_sequence"],
    "alternate": sequences["alternate_sequence"],
    "model_hash": prediction["model_sha256"],
    "protocol_hash": prediction["protocol_sha256"],
    "raw_score": prediction["raw_score"],
    "operating_point": prediction["operating_point"]
}

input_key = hashlib.sha256(
    json.dumps(
        identity_data,
        sort_keys=True
    ).encode()
).hexdigest()

previous = st.session_state.get(
    "xai_result"
)

if (
    previous
    and previous["input_key"] != input_key
):

    st.session_state.pop(
        "xai_result",
        None
    )


# =====================================================
# GENERATE EXPLANATIONS
# =====================================================

st.divider()

st.header("Generate Prediction Explanation")

st.write(
    "The model will calculate three separate "
    "Integrated Gradients attribution experiments."
)

if st.button(
    "Explain This Prediction",
    type="primary",
    use_container_width=True
):

    st.session_state.pop(
        "xai_result",
        None
    )

    try:

        with st.spinner(
            "Loading and verifying frozen model..."
        ):

            engine, lock = load_engine()

        start = time.perf_counter()

        with st.spinner(
            "Calculating DNA and HMM attributions..."
        ):

            with lock:

                explanation = explain_variant(
                    engine,
                    sequences["reference_sequence"],
                    sequences["alternate_sequence"],
                    expected_prediction=prediction
                )

        elapsed = (
            time.perf_counter() - start
        )

        st.session_state["xai_result"] = {
            "input_key": input_key,
            "explanation": explanation,
            "elapsed": elapsed
        }

    except Exception as error:

        st.error(
            "Unable to explain this prediction."
        )

        st.code(str(error))


# =====================================================
# ATTRIBUTION RESULTS
# =====================================================

if "xai_result" not in st.session_state:
    st.stop()

stored = st.session_state[
    "xai_result"
]

explanation = stored[
    "explanation"
]

positions = pd.DataFrame(
    explanation["position_attributions"]
)

hmm = pd.DataFrame(
    explanation["hmm_attributions"]
)

channels = pd.DataFrame(
    explanation["mutation_channels"]
)


# =====================================================
# COMPLETENESS STATUS
# =====================================================

if explanation["completeness_ok"]:

    st.success(
        "All three Integrated Gradients "
        "completeness checks passed."
    )

else:

    st.warning(
        "One or more numerical completeness "
        "checks failed after the retry. "
        "Interpret the affected attributions "
        "with caution."
    )

st.caption(
    f"Explanation calculation time: "
    f"{stored['elapsed']:.3f} seconds"
)


# =====================================================
# VISUALIZATION TABS
# =====================================================

dna_tab, hmm_tab, mutation_tab, diagnostic_tab = (
    st.tabs([
        "DNA Importance",
        "HMM Features",
        "Mutation Channels",
        "Verification"
    ])
)


# =====================================================
# TAB 1 - DNA NUCLEOTIDE IMPORTANCE
# =====================================================

with dna_tab:

    st.header("DNA Nucleotide Importance")

    experiment = st.radio(
        "Explanation experiment",
        [
            "Surrounding DNA context",
            "Mutation-specific"
        ],
        horizontal=True
    )

    importance_type = st.radio(
        "Attribution display",
        [
            "Signed attribution",
            "Absolute channel attribution"
        ],
        horizontal=True
    )

    radius = st.select_slider(
        "Sequence visualization range",
        options=[10, 25, 50, 100],
        value=100
    )

    is_mutation = (
        experiment == "Mutation-specific"
    )

    is_signed = (
        importance_type == "Signed attribution"
    )

    prefix = (
        "mutation"
        if is_mutation
        else "context"
    )

    suffix = (
        "signed_ig"
        if is_signed
        else "absolute_ig"
    )

    column = f"{prefix}_{suffix}"

    if not explanation[
        "diagnostics"
    ][prefix]["passed"]:

        st.warning(
            "This contrast did not meet "
            "the completeness tolerance."
        )

    visible = positions[
        positions["relative_position"].between(
            -radius,
            radius
        )
    ].copy()

    if is_signed:

        visible["direction"] = visible[
            column
        ].apply(
            lambda value:
                "Increases logit"
                if value > 0
                else "Decreases logit"
                if value < 0
                else "Zero"
        )

        color_map = {
            "Increases logit": "#FF3B30",
            "Decreases logit": "#007AFF",
            "Zero": "#8E8E93"
        }

    else:

        visible["direction"] = "Magnitude"

        color_map = {
            "Magnitude": "#5856D6"
        }

    figure = px.bar(
        visible,
        x="relative_position",
        y=column,
        color="direction",
        color_discrete_map=color_map,
        hover_data=[
            "reference_base",
            "alternate_base"
        ],
        labels={
            "relative_position":
                "Position relative to mutation",
            column:
                "Integrated Gradients attribution",
            "direction":
                "Contribution"
        }
    )

    figure.add_vline(
        x=0,
        line_dash="dash",
        line_color="#FF9500"
    )

    figure.add_hline(
        y=0,
        line_color="#8E8E93"
    )

    figure.update_layout(
        height=430,
        bargap=0.08,
        legend_title_text="",
        margin=dict(
            l=30, r=20, t=25, b=30
        )
    )

    st.plotly_chart(
        figure,
        use_container_width=True
    )

    if is_mutation:

        st.info(
            "Only the central mutation channels "
            "change in this experiment. Flanking "
            "attribution is zero by construction, "
            "not because the flanks are irrelevant."
        )

    else:

        st.info(
            "This experiment contrasts the actual "
            "flanking DNA with uniform nucleotide "
            "channels while preserving the "
            "central mutation and HMM inputs."
        )

    if not is_signed:

        st.caption(
            "Absolute attribution sums the "
            "magnitudes of individual channel "
            "contributions. It does not indicate "
            "positive or negative direction."
        )

    # Most influential nucleotide positions.

    st.subheader(
        "Top 10 Influential DNA Positions"
    )

    top_positions = positions.copy()

    ranking_column = (
        f"{prefix}_absolute_ig"
    )

    top_positions = top_positions[
        top_positions[ranking_column] > 1e-8
    ].sort_values(
        ranking_column,
        ascending=False
    ).head(10)

    if top_positions.empty:

        st.caption(
            "No nonzero attributions at "
            "the displayed numerical tolerance."
        )

    else:

        st.dataframe(
            top_positions[
                [
                    "relative_position",
                    "reference_base",
                    "alternate_base",
                    f"{prefix}_signed_ig",
                    ranking_column
                ]
            ],
            hide_index=True,
            use_container_width=True
        )

    st.download_button(
        "Download DNA Attributions (CSV)",
        data=positions.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="dna_attributions.csv",
        mime="text/csv"
    )


# =====================================================
# TAB 2 - HMM FEATURE ATTRIBUTION
# =====================================================

with hmm_tab:

    st.header("HMM Feature Attribution")

    st.write(
        "Each HMM feature is compared against "
        "its frozen training-pool mean. "
        "The CNN embedding remains fixed."
    )

    if not explanation[
        "diagnostics"
    ]["hmm"]["passed"]:

        st.warning(
            "HMM attribution completeness "
            "check did not pass."
        )

    feature_labels = {
        "benign_ref_logp_per_base":
            "Benign reference likelihood",
        "benign_delta_logp":
            "Benign mutation difference",
        "pathogenic_ref_logp_per_base":
            "Pathogenic reference likelihood",
        "pathogenic_delta_logp":
            "Pathogenic mutation difference"
    }

    hmm_display = hmm.copy()

    hmm_display["display_name"] = (
        hmm_display["feature"].map(
            feature_labels
        )
    )

    hmm_display["direction"] = (
        hmm_display["logit_attribution"].apply(
            lambda value:
                "Increases logit"
                if value > 0
                else "Decreases logit"
                if value < 0
                else "Zero"
        )
    )

    figure = px.bar(
        hmm_display,
        x="logit_attribution",
        y="display_name",
        orientation="h",
        color="direction",
        color_discrete_map={
            "Increases logit": "#FF3B30",
            "Decreases logit": "#007AFF",
            "Zero": "#8E8E93"
        },
        hover_data=[
            "feature_value",
            "baseline_value"
        ],
        labels={
            "display_name": "",
            "logit_attribution":
                "Integrated Gradients attribution"
        }
    )

    figure.add_vline(
        x=0,
        line_color="#8E8E93"
    )

    figure.update_layout(
        height=350,
        legend_title_text=""
    )

    st.plotly_chart(
        figure,
        use_container_width=True
    )

    st.subheader("Detailed HMM Values")

    st.dataframe(
        hmm,
        hide_index=True,
        use_container_width=True
    )

    largest = hmm.loc[
        hmm["logit_attribution"].abs().idxmax()
    ]

    if abs(
        largest["logit_attribution"]
    ) > 1e-8:

        strongest = largest[
            "logit_attribution"
        ]

        direction = (
            "increased"
            if strongest > 0
            else "decreased"
        )

        st.write(
            "**Largest absolute HMM attribution:**",
            feature_labels.get(
                largest["feature"],
                largest["feature"]
            )
        )

        st.write(
            f"Its attribution {direction} "
            "the pathogenic-class logit "
            f"by {abs(strongest):.6f} "
            "under the specified baseline contrast."
        )

    else:

        st.write(
            "All HMM attributions are "
            "numerically near zero."
        )

    st.download_button(
        "Download HMM Attributions (CSV)",
        data=hmm.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="hmm_attributions.csv",
        mime="text/csv"
    )


# =====================================================
# TAB 3 - MUTATION CHANNEL ATTRIBUTION
# =====================================================

with mutation_tab:

    st.header("Mutation Channel Attribution")

    st.write(
        "Inspect the contributions of the "
        "13 mutation-aware CNN input channels "
        "at the central nucleotide."
    )

    if not explanation[
        "diagnostics"
    ]["mutation"]["passed"]:

        st.warning(
            "Mutation attribution completeness "
            "check did not pass."
        )

    channels["direction"] = channels[
        "mutation_attribution"
    ].apply(
        lambda value:
            "Increases logit"
            if value > 0
            else "Decreases logit"
            if value < 0
            else "Zero"
    )

    figure = px.bar(
        channels,
        x="channel",
        y="mutation_attribution",
        color="direction",
        color_discrete_map={
            "Increases logit": "#FF3B30",
            "Decreases logit": "#007AFF",
            "Zero": "#8E8E93"
        },
        labels={
            "channel": "CNN input channel",
            "mutation_attribution":
                "Logit attribution"
        }
    )

    figure.add_hline(
        y=0,
        line_color="#8E8E93"
    )

    figure.update_layout(
        height=400,
        legend_title_text="",
        xaxis_tickangle=-45
    )

    st.plotly_chart(
        figure,
        use_container_width=True
    )

    st.dataframe(
        channels.drop(
            columns=["direction"]
        ),
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "The reference, alternate, difference "
        "and mutation-mask channels represent "
        "related encodings of the same SNV. "
        "They should not be interpreted as "
        "independent biological mechanisms."
    )


# =====================================================
# TAB 4 - NUMERICAL VERIFICATION
# =====================================================

with diagnostic_tab:

    st.header(
        "Integrated Gradients Verification"
    )

    st.latex(
        r"\sum_i IG_i(x)"
        r"\approx F(x)-F(x')"
    )

    diagnostic_rows = []

    for name, values in explanation[
        "diagnostics"
    ].items():

        diagnostic_rows.append({
            "experiment": name,
            "integration_steps": values["steps"],
            "logit_change": values["logit_change"],
            "attribution_sum":
                values["attribution_sum"],
            "residual": values["residual"],
            "tolerance": values["tolerance"],
            "status":
                "PASS"
                if values["passed"]
                else "WARNING"
        })

    diagnostics = pd.DataFrame(
        diagnostic_rows
    )

    st.dataframe(
        diagnostics,
        hide_index=True,
        use_container_width=True
    )

    st.write(
        "**Original model logit:**",
        f"{explanation['original_logit']:.6f}"
    )

    st.write(
        "**Model identifier:**",
        explanation["model"]
    )

    st.write(
        "**Model checksum:**",
        prediction["model_sha256"]
    )

    st.write(
        "**Protocol checksum:**",
        prediction["protocol_sha256"]
    )

    st.caption(
        "Numerical completeness verifies "
        "the approximation of Integrated "
        "Gradients under each baseline. "
        "It does not establish biological "
        "validity or predictive accuracy."
    )


# =====================================================
# DOWNLOAD COMPLETE EXPLANATION
# =====================================================

st.divider()

st.header("Export Explainability Report")

export = {
    "application": "GeneInsight AI",
    "variant": variant,
    "genome_build": "GRCh38",
    "calculation_time_seconds": stored["elapsed"],
    "research_only": True,
    **explanation
}

st.download_button(
    "Download Complete Explanation (JSON)",
    data=json.dumps(
        export,
        indent=2,
        allow_nan=False
    ),
    file_name=(
        "geneinsight_xai_"
        f"{variant['chromosome']}_"
        f"{variant['position']}.json"
    ),
    mime="application/json",
    use_container_width=True
)

if st.button("Clear Explanation"):

    st.session_state.pop(
        "xai_result",
        None
    )

    st.rerun()


st.divider()

st.caption(
    "GeneInsight AI | Integrated Gradients | "
    "Academic Research | 2026"
)

st.caption(
    "Explanations are model-dependent "
    "and must not be used independently "
    "for diagnosis or treatment."
)

