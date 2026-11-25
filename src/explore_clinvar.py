"""
Explore the ClinVar variant summary dataset.

The file is read in chunks to avoid loading the entire dataset
into memory. Counts are saved in the results folder.
"""

from collections import Counter
from pathlib import Path

import pandas as pd


# Paths are relative to the project folder.
DATA_PATH = Path("data/raw/variant_summary.txt.gz")
RESULTS_DIR = Path("results/clinvar_exploration")

# Read this many rows at a time.
CHUNK_SIZE = 100_000


def main():
    print("=" * 60)
    print("CLINVAR DATASET EXPLORATION")
    print("=" * 60)

    if not DATA_PATH.is_file():
        print(f"\nFile not found: {DATA_PATH}")
        print("Check that the ClinVar file was downloaded into data/raw.")
        return

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Read the header so the program can check available columns.
    header = pd.read_csv(
        DATA_PATH,
        sep="\t",
        compression="gzip",
        nrows=0,
    )

    available_columns = header.columns.tolist()

    print(f"\nNumber of columns: {len(available_columns)}")
    print("\nAvailable columns:")
    for column in available_columns:
        print(f"  - {column}")

    # ClinVar releases may contain different column names.
    candidate_columns = [
        "Type",
        "Assembly",
        "ClinicalSignificance",
        "GermlineClassification",
        "ReviewStatus",
        "GeneSymbol",
        "Chromosome",
    ]

    columns_to_count = [
        column
        for column in candidate_columns
        if column in available_columns
    ]

    if not columns_to_count:
        print("\nNo expected columns were found. Check the file header.")
        return

    counters = {column: Counter() for column in columns_to_count}
    total_rows = 0

    print("\nReading the dataset in chunks...")
    print("This may take a few minutes.\n")

    reader = pd.read_csv(
        DATA_PATH,
        sep="\t",
        compression="gzip",
        usecols=columns_to_count,
        dtype=str,
        chunksize=CHUNK_SIZE,
        keep_default_na=False,
    )

    for chunk_number, chunk in enumerate(reader, start=1):
        total_rows += len(chunk)

        for column in columns_to_count:
            counts = chunk[column].value_counts(dropna=False)
            counters[column].update(counts.to_dict())

        if chunk_number % 10 == 0:
            print(f"Rows processed: {total_rows:,}")

    print("\n" + "=" * 60)
    print("EXPLORATION RESULTS")
    print("=" * 60)
    print(f"\nTotal rows: {total_rows:,}")

    # Save the full frequency tables; display only the top 15.
    for column, counter in counters.items():
        print(f"\n{column}: top 15 values")
        print("-" * 45)

        for value, count in counter.most_common(15):
            display_value = value if value else "(empty)"
            print(f"{display_value}: {count:,}")

        output_path = RESULTS_DIR / f"{column}_counts.csv"

        pd.DataFrame(
            counter.most_common(),
            columns=[column, "count"],
        ).to_csv(output_path, index=False)

    print("\n" + "=" * 60)
    print("Exploration completed.")
    print(f"Count tables saved in: {RESULTS_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
