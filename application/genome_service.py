
"""
GeneInsight AI
Stage 13 - GRCh38 reference genome service.

Extracts verified 201-base SNV sequence pairs.
Research use only.
"""

from pathlib import Path
from dataclasses import dataclass, asdict

import re
from pyfaidx import Fasta


ROOT = Path(__file__).resolve().parents[1]

GENOME_PATH = (
    ROOT / "data" / "raw"
    / "reference" / "hg38.fa"
)

WINDOW_SIZE = 201
FLANK_SIZE = 100
CENTER = 100

VALID_BASES = set("ACGT")

VALID_CHROMOSOMES = {
    *map(str, range(1, 23)),
    "X", "Y", "M"
}


@dataclass(frozen=True)
class Variant:

    chromosome: str
    position: int
    reference: str
    alternate: str

    def to_dict(self):
        return asdict(self)


class GenomeService:

    def __init__(self, genome_path=GENOME_PATH):

        self.genome_path = Path(genome_path)

        if not self.genome_path.is_file():
            raise FileNotFoundError(
                f"Reference genome not found: "
                f"{self.genome_path}"
            )

        index_path = Path(
            str(self.genome_path) + ".fai"
        )

        if not index_path.is_file():
            raise FileNotFoundError(
                f"Genome index missing: {index_path}"
            )

        self.genome = Fasta(
            str(self.genome_path),
            as_raw=True,
            sequence_always_upper=True,
            rebuild=False,
            build_index=False
        )

        self.chromosomes = set(
            self.genome.keys()
        )

    def normalize_chromosome(self, chromosome):

        chromosome = str(
            chromosome
        ).strip().upper()

        if chromosome.startswith("CHR"):
            chromosome = chromosome[3:]

        if chromosome == "MT":
            chromosome = "M"

        if chromosome not in VALID_CHROMOSOMES:
            raise ValueError(
                f"Unsupported chromosome: {chromosome}"
            )

        candidates = [
            f"chr{chromosome}",
            chromosome
        ]

        if chromosome == "M":
            candidates.extend(["MT", "chrMT"])

        for candidate in candidates:
            if candidate in self.chromosomes:
                return candidate

        raise ValueError(
            f"Chromosome {chromosome} "
            "not available in reference genome."
        )

    @staticmethod
    def validate_position(position):

        value = str(position).strip()

        if not re.fullmatch(r"[0-9]+", value):
            raise ValueError(
                "Position must be a positive integer."
            )

        position = int(value)

        if position < 1:
            raise ValueError(
                "Genomic position must be at least 1."
            )

        return position

    @staticmethod
    def validate_nucleotides(reference, alternate):

        reference = str(
            reference
        ).strip().upper()

        alternate = str(
            alternate
        ).strip().upper()

        if len(reference) != 1 or len(alternate) != 1:
            raise ValueError(
                "Only single-nucleotide variants "
                "(SNVs) are supported."
            )

        if (
            reference not in VALID_BASES
            or alternate not in VALID_BASES
        ):
            raise ValueError(
                "Nucleotides must be A, C, G or T."
            )

        if reference == alternate:
            raise ValueError(
                "Reference and alternate "
                "nucleotides must be different."
            )

        return reference, alternate

    def validate_variant(
        self,
        chromosome,
        position,
        reference,
        alternate
    ):

        chromosome = self.normalize_chromosome(
            chromosome
        )

        position = self.validate_position(
            position
        )

        reference, alternate = (
            self.validate_nucleotides(
                reference,
                alternate
            )
        )

        chromosome_length = len(
            self.genome[chromosome]
        )

        if position > chromosome_length:
            raise ValueError(
                f"Position exceeds chromosome length "
                f"({chromosome_length:,} bases)."
            )

        center = position - 1

        start = center - FLANK_SIZE
        end = center + FLANK_SIZE + 1

        if start < 0 or end > chromosome_length:
            raise ValueError(
                "Insufficient surrounding sequence "
                "for a complete 201-base window."
            )

        actual_reference = str(
            self.genome[chromosome][
                center:center + 1
            ]
        ).upper()

        if actual_reference != reference:
            raise ValueError(
                "Reference nucleotide mismatch. "
                f"GRCh38 contains {actual_reference}, "
                f"but the input specifies {reference}."
            )

        return Variant(
            chromosome=chromosome,
            position=position,
            reference=reference,
            alternate=alternate
        )

    def extract_sequences(
        self,
        chromosome,
        position,
        reference,
        alternate
    ):

        variant = self.validate_variant(
            chromosome,
            position,
            reference,
            alternate
        )

        center = variant.position - 1

        start = center - FLANK_SIZE
        end = center + FLANK_SIZE + 1

        reference_sequence = str(
            self.genome[variant.chromosome][
                start:end
            ]
        ).upper()

        if len(reference_sequence) != WINDOW_SIZE:
            raise RuntimeError(
                "Incorrect reference sequence length."
            )

        if not set(reference_sequence).issubset(
            VALID_BASES
        ):
            raise ValueError(
                "Reference window contains ambiguous "
                "or unsupported nucleotides."
            )

        alternate_sequence = (
            reference_sequence[:CENTER]
            + variant.alternate
            + reference_sequence[CENTER + 1:]
        )

        differences = [
            i
            for i, (r, a) in enumerate(
                zip(
                    reference_sequence,
                    alternate_sequence
                )
            )
            if r != a
        ]

        if differences != [CENTER]:
            raise RuntimeError(
                "Sequence mutation verification failed."
            )

        return {
            "genome_build": "GRCh38",
            "variant": variant.to_dict(),
            "reference_sequence": reference_sequence,
            "alternate_sequence": alternate_sequence,
            "window_start_0based": start,
            "window_end_0based_exclusive": end,
            "sequence_length": WINDOW_SIZE,
            "mutation_index": CENTER,
            "mutation": (
                f"{variant.reference}>"
                f"{variant.alternate}"
            )
        }

    def close(self):
        self.genome.close()


if __name__ == "__main__":

    service = GenomeService()

    print("GENEINSIGHT AI")
    print("Genome:", service.genome_path)
    print("Genome build: GRCh38")
    print(
        "Available reference contigs:",
        len(service.chromosomes)
    )

    for chromosome in ("1", "17", "22", "X", "Y"):

        name = service.normalize_chromosome(
            chromosome
        )

        print(
            f"{name}: "
            f"{len(service.genome[name]):,} bases"
        )

    service.close()

    print("FINAL STATUS: PASS")

