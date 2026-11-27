
from pathlib import Path

import numpy as np

from dna_encoding import (
    mutation_aware_input,
    one_hot_encode,
    CENTER
)


ROOT = Path(__file__).resolve().parents[1]

ENCODED_DIR = (
    ROOT / "data/processed/encoded"
)

VALID_SPLITS = {
    "train",
    "validation",
    "test"
}


class EncodedDataset:

    def __init__(self, split):

        if split not in VALID_SPLITS:

            raise ValueError(
                "Invalid dataset split."
            )

        self.split = split

        folder = ENCODED_DIR / split

        self.reference = np.load(
            folder / "reference.npy",
            mmap_mode="r",
            allow_pickle=False
        )

        self.alternate = np.load(
            folder / "alternate.npy",
            mmap_mode="r",
            allow_pickle=False
        )

        self.features = np.load(
            folder / "features.npy",
            mmap_mode="r",
            allow_pickle=False
        )

        self.labels = np.load(
            folder / "labels.npy",
            mmap_mode="r",
            allow_pickle=False
        )

        self.allele_ids = np.load(
            folder / "allele_ids.npy",
            mmap_mode="r",
            allow_pickle=False
        )

        self.source_rows = np.load(
            folder / "source_rows.npy",
            mmap_mode="r",
            allow_pickle=False
        )

        self.n = len(self.labels)

        arrays = [
            self.reference,
            self.alternate,
            self.features,
            self.allele_ids,
            self.source_rows
        ]

        if any(
            len(array) != self.n
            for array in arrays
        ):

            raise RuntimeError(
                "Dataset arrays are misaligned."
            )

    def __len__(self):

        return self.n

    def get_batch(
        self,
        indexes,
        representation="cnn"
    ):

        indexes = np.asarray(indexes)

        if (
            indexes.ndim != 1
            or indexes.dtype.kind not in "iu"
        ):

            raise ValueError(
                "Indexes must be a 1D integer array."
            )

        if np.any(
            (indexes < 0)
            | (indexes >= self.n)
        ):

            raise IndexError(
                "Dataset index out of range."
            )

        y = self.labels[indexes]

        # Baseline machine learning.

        if representation == "features":

            return (
                self.features[indexes],
                y
            )

        ref = self.reference[indexes]
        alt = self.alternate[indexes]

        # HMM categorical observations.

        if representation == "hmm":

            return (ref, alt), y

        # Simple reference + alternate
        # one-hot representation.

        if representation == "one_hot_pair":

            x = np.concatenate(
                [
                    one_hot_encode(ref),
                    one_hot_encode(alt)
                ],
                axis=2
            )

            return x, y

        # Full mutation-aware CNN input.

        if representation == "cnn":

            x = mutation_aware_input(
                ref, alt
            )

            return x, y

        raise ValueError(
            f"Unknown representation: {representation}"
        )

    def batches(
        self,
        batch_size=128,
        representation="cnn",
        shuffle=False,
        seed=42
    ):

        if (
            not isinstance(batch_size, int)
            or batch_size <= 0
        ):

            raise ValueError(
                "Batch size must be a positive integer."
            )

        if shuffle and self.split != "train":

            raise ValueError(
                "Shuffle only the training dataset."
            )

        order = None

        if shuffle:

            rng = np.random.default_rng(
                seed
            )

            order = rng.permutation(
                self.n
            )

        for start in range(
            0, self.n, batch_size
        ):

            end = min(
                start + batch_size,
                self.n
            )

            if order is None:

                indexes = np.arange(
                    start, end
                )

            else:

                indexes = order[start:end]

            yield self.get_batch(
                indexes,
                representation
            )


# ============================================================
# DEMONSTRATION
# ============================================================

def main():

    print("=" * 60)
    print("ENCODED DATASET LOADER")
    print("=" * 60)

    dataset = EncodedDataset(
        "train"
    )

    print(
        f"Training records: {len(dataset):,}"
    )

    size = min(
        128, len(dataset)
    )

    indexes = np.arange(size)

    # Baseline ML features.

    features, labels = dataset.get_batch(
        indexes,
        representation="features"
    )

    print("\nBASELINE MACHINE LEARNING")
    print("Features:", features.shape)
    print("Labels:", labels.shape)

    # HMM inputs.

    (ref, alt), labels = dataset.get_batch(
        indexes,
        representation="hmm"
    )

    print("\nHIDDEN MARKOV MODEL")
    print("Reference:", ref.shape)
    print("Alternate:", alt.shape)
    print("Labels:", labels.shape)

    print(
        "Reference centre:",
        int(ref[0, CENTER])
    )

    print(
        "Alternate centre:",
        int(alt[0, CENTER])
    )

    # Basic CNN representation.

    basic, labels = dataset.get_batch(
        indexes,
        representation="one_hot_pair"
    )

    print("\nBASIC CNN")
    print("CNN input:", basic.shape)

    # Mutation-aware CNN representation.

    x, y = next(
        dataset.batches(
            batch_size=size,
            representation="cnn",
            shuffle=True,
            seed=42
        )
    )

    print("\nMUTATION-AWARE CNN")
    print("CNN input:", x.shape)
    print("Labels:", y.shape)
    print("Data type:", x.dtype)

    print(
        "Batch memory:",
        f"{x.nbytes / 1024 ** 2:.2f} MiB"
    )

    print("\nFINAL STATUS: PASS")


if __name__ == "__main__":

    main()

