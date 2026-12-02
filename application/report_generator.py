
"""
GeneInsight AI
Stage 13 - PDF Report Generation
"""

import io

from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4

from reportlab.lib.styles import (
    getSampleStyleSheet,
    ParagraphStyle
)

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    LongTable,
    TableStyle
)

from application.batch_service import (
    summarize_results
)


TEAL = colors.HexColor("#0F766E")
DARK = colors.HexColor("#1D1D1F")
GRAY = colors.HexColor("#64748B")
LIGHT = colors.HexColor("#F5F5F7")


DISCLAIMER = (
    "Academic research only. Predictions describe "
    "learned ClinVar classification patterns and "
    "must not be used independently for diagnosis, "
    "treatment or individual disease-risk assessment."
)


def percentage(value):

    return f"{float(value):.2%}"


def numeric(value):

    return f"{float(value):.6f}"


def variant_name(variant):

    return (
        f"{variant['chromosome']}:"
        f"{variant['position']} "
        f"{variant['reference']}>"
        f"{variant['alternate']}"
    )


def generate_pdf(record):

    buffer = io.BytesIO()

    styles = getSampleStyleSheet()

    styles.add(
        ParagraphStyle(
            name="BrandTitle",
            fontName="Helvetica-Bold",
            fontSize=26,
            leading=31,
            textColor=TEAL,
            spaceAfter=8
        )
    )

    styles.add(
        ParagraphStyle(
            name="SectionTitle",
            fontName="Helvetica-Bold",
            fontSize=14,
            leading=18,
            textColor=TEAL,
            spaceBefore=16,
            spaceAfter=8
        )
    )

    styles.add(
        ParagraphStyle(
            name="ReportBody",
            fontName="Helvetica",
            fontSize=10,
            leading=15,
            textColor=DARK,
            spaceAfter=6,
            splitLongWords=True
        )
    )

    styles.add(
        ParagraphStyle(
            name="TableCell",
            fontName="Helvetica",
            fontSize=8,
            leading=11,
            textColor=DARK,
            splitLongWords=True
        )
    )

    styles.add(
        ParagraphStyle(
            name="TableHeader",
            parent=styles["TableCell"],
            fontName="Helvetica-Bold",
            textColor=colors.white
        )
    )

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=42,
        leftMargin=42,
        topMargin=48,
        bottomMargin=48,
        title="GeneInsight AI Research Report",
        author="VIKNESHRAJ D"
    )

    story = []

    def clean(value):

        # Escape user-controlled text before inserting
        # it into ReportLab Paragraph markup.

        return escape(str(value))

    def paragraph(value, style="ReportBody"):

        story.append(
            Paragraph(
                clean(value),
                styles[style]
            )
        )

    def heading(value):

        paragraph(value, "SectionTitle")

    def table(headers, rows, widths=None):

        if widths is None:

            widths = [
                document.width / len(headers)
            ] * len(headers)

        content = [[
            Paragraph(
                clean(value),
                styles["TableHeader"]
            )
            for value in headers
        ]]

        for row in rows:

            content.append([
                Paragraph(
                    clean(value),
                    styles["TableCell"]
                )
                for value in row
            ])

        report_table = LongTable(
            content,
            colWidths=widths,
            repeatRows=1,
            hAlign="LEFT"
        )

        report_table.setStyle(
            TableStyle([
                (
                    "BACKGROUND",
                    (0, 0), (-1, 0),
                    TEAL
                ),
                (
                    "ROWBACKGROUNDS",
                    (0, 1), (-1, -1),
                    [colors.white, LIGHT]
                ),
                (
                    "VALIGN",
                    (0, 0), (-1, -1),
                    "TOP"
                ),
                (
                    "TOPPADDING",
                    (0, 0), (-1, -1),
                    7
                ),
                (
                    "BOTTOMPADDING",
                    (0, 0), (-1, -1),
                    7
                ),
                (
                    "LINEBELOW",
                    (0, 0), (-1, 0),
                    1, TEAL
                ),
                (
                    "LINEBELOW",
                    (0, 1), (-1, -1),
                    0.25,
                    colors.HexColor("#E2E8F0")
                )
            ])
        )

        story.append(report_table)

        story.append(Spacer(1, 8))

    # =================================================
    # REPORT HEADER
    # =================================================

    paragraph(
        "GeneInsight AI",
        "BrandTitle"
    )

    paragraph(
        "DNA Variant Effect Prediction Using "
        "Deep Learning and Hidden Markov Models"
    )

    paragraph(
        "VIKNESHRAJ D | M.Sc. Data Science"
    )

    paragraph(
        "Department of Mathematics | "
        "SASTRA Deemed University"
    )

    paragraph(
        "Research supervisor: Dr. Vipin V."
    )

    heading("Report Information")

    table(
        ["Field", "Value"],
        [
            ("Analysis ID", record["id"]),
            ("Analysis type", record["kind"]),
            ("Saved at (UTC)", record["created_at"]),
            ("Title", record["title"]),
            ("Reference genome", "GRCh38"),
            ("Model architecture", "CNN + HMM")
        ],
        [
            document.width * 0.31,
            document.width * 0.69
        ]
    )

    payload = record["payload"]

    # =================================================
    # SINGLE AND XAI REPORT
    # =================================================

    if record["kind"] in ("Single", "XAI"):

        source = payload["single"]

        sequences = source["sequences"]
        prediction = source["prediction"]
        variant = sequences["variant"]

        heading("1. Variant Information")

        table(
            ["Parameter", "Value"],
            [
                ("Chromosome", variant["chromosome"]),
                ("Genomic position", variant["position"]),
                ("Reference nucleotide", variant["reference"]),
                ("Alternate nucleotide", variant["alternate"]),
                ("Sequence length", "201 bases"),
                ("Mutation index", "100 (zero-based)")
            ]
        )

        heading("2. Prediction Results")

        table(
            ["Metric", "Value"],
            [
                (
                    "Predicted class",
                    prediction["classification"]
                ),
                (
                    "Calibrated pathogenicity score",
                    percentage(
                        prediction["calibrated_score"]
                    )
                ),
                (
                    "Raw model score",
                    numeric(
                        prediction["raw_score"]
                    )
                ),
                (
                    "Decision threshold",
                    percentage(
                        prediction["threshold"]
                    )
                ),
                (
                    "Operating point",
                    prediction["operating_point"]
                ),
                (
                    "Analysis time",
                    f"{source['elapsed_seconds']:.3f} s"
                )
            ]
        )

        heading("3. DNA Sequence Analysis")

        paragraph("Reference sequence:")

        paragraph(
            sequences["reference_sequence"]
        )

        paragraph("Alternate sequence:")

        paragraph(
            sequences["alternate_sequence"]
        )

        paragraph(
            "Both sequences contain 201 bases "
            "and differ at the central nucleotide."
        )

        heading("4. Hidden Markov Model Analysis")

        hmm_rows = []

        for name, values in prediction[
            "hmm_details"
        ].items():

            hmm_rows.append([
                name.capitalize(),
                numeric(
                    values["reference_log_likelihood"]
                ),
                numeric(
                    values["alternate_log_likelihood"]
                ),
                numeric(
                    values["mutation_difference"]
                )
            ])

        table(
            [
                "HMM",
                "REF log-likelihood",
                "ALT log-likelihood",
                "Difference"
            ],
            hmm_rows
        )

        # =============================================
        # XAI SECTION
        # =============================================

        if record["kind"] == "XAI":

            explanation = payload[
                "explanation"
            ]

            heading("5. Explainable AI")

            paragraph(
                "Integrated Gradients explains the "
                "raw pathogenic-class logit of the "
                "joint_hybrid model."
            )

            paragraph(
                "Mutation-specific, surrounding-context "
                "and HMM attributions are separate "
                "conditional baseline contrasts."
            )

            heading("HMM Feature Attribution")

            table(
                [
                    "Feature",
                    "Observed",
                    "Baseline",
                    "Attribution"
                ],
                [
                    [
                        row["feature"],
                        numeric(row["feature_value"]),
                        numeric(row["baseline_value"]),
                        numeric(row["logit_attribution"])
                    ]
                    for row in explanation[
                        "hmm_attributions"
                    ]
                ],
                [
                    document.width * 0.43,
                    document.width * 0.19,
                    document.width * 0.19,
                    document.width * 0.19
                ]
            )

            heading("Central Mutation Attribution")

            center = next(
                row
                for row in explanation[
                    "position_attributions"
                ]
                if row["relative_position"] == 0
            )

            paragraph(
                "Central mutation signed attribution: "
                + numeric(
                    center["mutation_signed_ig"]
                )
            )

            heading("Top 10 DNA Context Positions")

            positions = sorted(
                explanation["position_attributions"],
                key=lambda row:
                    row["context_absolute_ig"],
                reverse=True
            )[:10]

            table(
                [
                    "Position",
                    "REF",
                    "ALT",
                    "Signed IG",
                    "Absolute IG"
                ],
                [
                    [
                        row["relative_position"],
                        row["reference_base"],
                        row["alternate_base"],
                        numeric(
                            row["context_signed_ig"]
                        ),
                        numeric(
                            row["context_absolute_ig"]
                        )
                    ]
                    for row in positions
                ]
            )

            heading("Numerical Verification")

            table(
                [
                    "Contrast",
                    "Steps",
                    "Residual",
                    "Tolerance",
                    "Status"
                ],
                [
                    [
                        name,
                        values["steps"],
                        numeric(values["residual"]),
                        numeric(values["tolerance"]),
                        "PASS" if values["passed"]
                        else "WARNING"
                    ]
                    for name, values
                    in explanation[
                        "diagnostics"
                    ].items()
                ]
            )

            if not explanation[
                "completeness_ok"
            ]:

                paragraph(
                    "WARNING: At least one attribution "
                    "experiment failed the numerical "
                    "completeness tolerance."
                )

            paragraph(
                "Attributions do not establish "
                "biological causation."
            )

        heading("Model Provenance")

        paragraph(
            "Model: " + prediction["model"]
        )

        paragraph(
            "Model SHA-256: "
            + prediction["model_sha256"]
        )

        paragraph(
            "Frozen protocol SHA-256: "
            + prediction["protocol_sha256"]
        )

    # =================================================
    # BATCH REPORT
    # =================================================

    elif record["kind"] == "Batch":

        batch = payload["batch"]

        results = batch["results"]

        summary = summarize_results(
            results
        )

        heading("1. Batch Analysis Summary")

        table(
            ["Metric", "Value"],
            [
                ("Source file", batch["filename"]),
                ("Total records", summary["total"]),
                ("Successful", summary["successful"]),
                (
                    "Predicted pathogenic",
                    summary["pathogenic"]
                ),
                ("Predicted benign", summary["benign"]),
                ("Rejected", summary["rejected"]),
                (
                    "Processing time",
                    f"{batch['elapsed']:.3f} s"
                )
            ]
        )

        heading("2. Complete Prediction Table")

        rows = []

        for result in results:

            score = (
                percentage(
                    result["calibrated_score"]
                )
                if result["status"] == "Success"
                else "-"
            )

            rows.append([
                result["source_row"],
                str(
                    result["chromosome"]
                )[:30],
                str(
                    result["position"]
                )[:30],
                (
                    str(result["REF"])[:12]
                    + ">"
                    + str(result["ALT"])[:12]
                ),
                (
                    result["classification"]
                    if result["status"] == "Success"
                    else "Rejected"
                ),
                score
            ])

        table(
            [
                "Row",
                "Chr",
                "Position",
                "SNV",
                "Result",
                "Score"
            ],
            rows,
            [
                document.width * 0.10,
                document.width * 0.12,
                document.width * 0.21,
                document.width * 0.19,
                document.width * 0.23,
                document.width * 0.15
            ]
        )

        rejected = [
            row
            for row in results
            if row["status"] == "Rejected"
        ]

        if rejected:

            heading("3. Rejected Records")

            table(
                ["Source row", "Reason"],
                [
                    [
                        row["source_row"],
                        str(row["error"])[:300]
                    ]
                    for row in rejected
                ],
                [
                    document.width * 0.20,
                    document.width * 0.80
                ]
            )

        successful = [
            row
            for row in results
            if row["status"] == "Success"
        ]

        if successful:

            heading("Model Provenance")

            provenance = {
                (
                    row["model"],
                    row["model_sha256"],
                    row["protocol_sha256"],
                    row["operating_point"]
                )
                for row in successful
            }

            for model, model_hash, protocol, op in sorted(
                provenance
            ):

                paragraph("Model: " + model)

                paragraph(
                    "Operating point: " + op
                )

                paragraph(
                    "Model SHA-256: " + model_hash
                )

                paragraph(
                    "Protocol SHA-256: " + protocol
                )

        paragraph(
            "The CSV export contains the full "
            "numerical results and error messages."
        )

    else:

        raise ValueError(
            "Unsupported report type."
        )

    # =================================================
    # RESEARCH LIMITATIONS
    # =================================================

    heading("Research Limitations")

    paragraph(DISCLAIMER)

    paragraph(
        "Only single-nucleotide variants with valid "
        "201-base GRCh38 reference windows are "
        "supported. This model does not establish "
        "clinical variant pathogenicity."
    )

    # =================================================
    # HEADER AND FOOTER
    # =================================================

    def decorate(canvas, doc):

        canvas.saveState()

        width, height = A4

        canvas.setStrokeColor(TEAL)

        canvas.line(
            42,
            height - 32,
            width - 42,
            height - 32
        )

        canvas.setFont(
            "Helvetica",
            8
        )

        canvas.setFillColor(GRAY)

        canvas.drawString(
            42,
            27,
            "GeneInsight AI | Research use only"
        )

        canvas.drawRightString(
            width - 42,
            27,
            f"Page {doc.page}"
        )

        canvas.restoreState()

    document.build(
        story,
        onFirstPage=decorate,
        onLaterPages=decorate
    )

    buffer.seek(0)

    return buffer.getvalue()

