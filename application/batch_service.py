
"""
GeneInsight AI
Stage 13 - Batch Variant Prediction Engine

Supports CSV and site-only VCF files.
Uses frozen CNN + HMM inference.
"""

import csv
import io
from pathlib import Path


MAX_VARIANTS = 500
MAX_FILE_BYTES = 2 * 1024 * 1024

REQUIRED_COLUMNS = [
    "chromosome",
    "position",
    "ref",
    "alt"
]

RESULT_COLUMNS = [
    "source_row",
    "chromosome",
    "position",
    "REF",
    "ALT",
    "status",
    "classification",
    "predicted_label",
    "raw_score",
    "calibrated_score",
    "threshold",
    "operating_point",
    "benign_ref_logp_per_base",
    "benign_delta_logp",
    "pathogenic_ref_logp_per_base",
    "pathogenic_delta_logp",
    "model",
    "model_sha256",
    "protocol_sha256",
    "error"
]


def decode_upload(data):

    if not data:
        raise ValueError("The uploaded file is empty.")

    if len(data) > MAX_FILE_BYTES:
        raise ValueError(
            "File size exceeds the 2 MB limit."
        )

    try:
        return data.decode("utf-8-sig")

    except UnicodeDecodeError as error:
        raise ValueError(
            "Upload a UTF-8 encoded text file."
        ) from error


def check_limit(records):

    if len(records) > MAX_VARIANTS:
        raise ValueError(
            f"Maximum {MAX_VARIANTS} variants "
            "are supported per upload."
        )


def make_record(row_number, values=None, error=""):

    values = values or ["", "", "", ""]

    return {
        "source_row": row_number,
        "chromosome": values[0].strip(),
        "position": values[1].strip(),
        "REF": values[2].strip().upper(),
        "ALT": values[3].strip().upper(),
        "parse_error": error
    }


def parse_csv(text):

    reader = csv.reader(
        io.StringIO(text),
        strict=True
    )

    try:

        header = next(reader, None)

        if header is None:
            raise ValueError("CSV header is missing.")

        header = [
            value.strip().lower()
            for value in header
        ]

        if len(header) != len(set(header)):
            raise ValueError(
                "Duplicate CSV column names."
            )

        if not all(
            column in header
            for column in REQUIRED_COLUMNS
        ):
            raise ValueError(
                "Required columns: "
                "chromosome, position, REF, ALT"
            )

        indexes = [
            header.index(column)
            for column in REQUIRED_COLUMNS
        ]

        records = []

        for row in reader:

            if not row or not any(
                value.strip() for value in row
            ):
                continue

            if len(row) != len(header):

                records.append(
                    make_record(
                        reader.line_num,
                        error="Incorrect number of CSV columns."
                    )
                )

            else:

                values = [
                    row[index]
                    for index in indexes
                ]

                records.append(
                    make_record(
                        reader.line_num,
                        values
                    )
                )

            check_limit(records)

        return records

    except csv.Error as error:

        raise ValueError(
            f"Malformed CSV file: {error}"
        ) from error


def parse_vcf(text):

    records = []
    header_found = False

    expected_header = [
        "#CHROM",
        "POS",
        "ID",
        "REF",
        "ALT",
        "QUAL",
        "FILTER",
        "INFO"
    ]

    for line_number, line in enumerate(
        text.splitlines(),
        start=1
    ):

        if not line.strip():
            continue

        if line.startswith("##"):
            continue

        if line.startswith("#CHROM"):

            if header_found:
                raise ValueError(
                    "Duplicate VCF header."
                )

            header = line.split("\t")

            if header != expected_header:
                raise ValueError(
                    "Only site-only VCF files with "
                    "eight standard columns are supported. "
                    "Remove individual sample and genotype columns."
                )

            header_found = True
            continue

        if line.startswith("#"):
            continue

        if not header_found:
            raise ValueError(
                "VCF #CHROM header is missing."
            )

        columns = line.split("\t")

        if len(columns) != 8:

            records.append(
                make_record(
                    line_number,
                    error="Invalid VCF record."
                )
            )

        else:

            chromosome = columns[0]
            position = columns[1]
            reference = columns[3]
            alternate = columns[4]

            records.append(
                make_record(
                    line_number,
                    [
                        chromosome,
                        position,
                        reference,
                        alternate
                    ]
                )
            )

        check_limit(records)

    if not header_found:
        raise ValueError(
            "VCF header was not found."
        )

    return records


def parse_upload(filename, data):

    text = decode_upload(data)

    extension = Path(filename).suffix.lower()

    if extension == ".csv":
        records = parse_csv(text)

    elif extension == ".vcf":
        records = parse_vcf(text)

    else:
        raise ValueError(
            "Only CSV and uncompressed VCF "
            "files are supported."
        )

    if not records:
        raise ValueError(
            "No variant records found."
        )

    return records


def predict_batch(
    records,
    engine,
    genome,
    operating_point="max_f1",
    progress_callback=None
):

    if not records:
        raise ValueError("No variants to analyze.")

    check_limit(records)

    results = []
    total = len(records)

    for index, record in enumerate(
        records,
        start=1
    ):

        result = {
            column: ""
            for column in RESULT_COLUMNS
        }

        for key in [
            "source_row",
            "chromosome",
            "position",
            "REF",
            "ALT"
        ]:
            result[key] = record[key]

        result["operating_point"] = operating_point

        try:

            if record["parse_error"]:
                raise ValueError(
                    record["parse_error"]
                )

            if "," in record["ALT"]:
                raise ValueError(
                    "Multiallelic variants are not supported."
                )

            sequences = genome.extract_sequences(
                record["chromosome"],
                record["position"],
                record["REF"],
                record["ALT"]
            )

            prediction = engine.predict(
                sequences["reference_sequence"],
                sequences["alternate_sequence"],
                operating_point=operating_point
            )

            variant = sequences["variant"]

            result.update({
                "chromosome": variant["chromosome"],
                "position": variant["position"],
                "REF": variant["reference"],
                "ALT": variant["alternate"],
                "status": "Success",
                "classification": prediction["classification"],
                "predicted_label": prediction["predicted_label"],
                "raw_score": prediction["raw_score"],
                "calibrated_score": prediction["calibrated_score"],
                "threshold": prediction["threshold"],
                "model": prediction["model"],
                "model_sha256": prediction["model_sha256"],
                "protocol_sha256": prediction["protocol_sha256"]
            })

            result.update(
                prediction["hmm_features"]
            )

        except ValueError as error:

            result["status"] = "Rejected"
            result["error"] = str(error)

        results.append(result)

        if progress_callback:

            progress_callback(
                index,
                total
            )

    return results


def summarize_results(results):

    successful = [
        row for row in results
        if row["status"] == "Success"
    ]

    pathogenic = sum(
        row["predicted_label"] == 1
        for row in successful
    )

    benign = sum(
        row["predicted_label"] == 0
        for row in successful
    )

    return {
        "total": len(results),
        "successful": len(successful),
        "pathogenic": pathogenic,
        "benign": benign,
        "rejected": len(results) - len(successful)
    }


def safe_csv_value(value):

    # Prevent spreadsheet formula injection
    # from user-controlled text values.

    if isinstance(value, str):

        stripped = value.lstrip()

        if (
            stripped.startswith(
                ("=", "+", "-", "@")
            )
            or value.startswith(
                ("\t", "\r", "\n")
            )
        ):
            return "'" + value

    return value


def export_csv(results):

    buffer = io.StringIO(newline="")

    writer = csv.DictWriter(
        buffer,
        fieldnames=RESULT_COLUMNS
    )

    writer.writeheader()

    for result in results:

        writer.writerow({
            column: safe_csv_value(
                result.get(column, "")
            )
            for column in RESULT_COLUMNS
        })

    return buffer.getvalue().encode("utf-8-sig")

