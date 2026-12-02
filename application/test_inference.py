
"""
Verify application inference against Stage 11.
Uses existing development data only.
"""

import numpy as np

from inference import (
    ROOT,
    GeneInsightEngine,
    read_json,
    verify_file,
    require,
    validate_pair,
)


def decode_sequence(array):

    bases = "ACGT"

    return "".join(
        bases[int(value)] for value in array
    )


def test_inference():

    engine = GeneInsightEngine()

    encoded = (
        ROOT
        / "data"
        / "processed"
        / "encoded"
    )

    manifest_path = verify_file(
        encoded / "encoding_manifest.json",
        engine.identity["encoding_manifest_sha256"]
    )

    manifest = read_json(manifest_path)

    split = encoded / "validation"

    arrays = {}

    for name in (
        "reference",
        "alternate",
        "source_rows"
    ):

        path = verify_file(
            split / f"{name}.npy",
            manifest["splits"]["validation"]
            ["files"][name]["sha256"]
        )

        arrays[name] = np.load(
            path,
            mmap_mode="r",
            allow_pickle=False
        )

    prediction_path = (
        ROOT
        / "artifacts"
        / "stage11"
        / "validation_scores"
        / "joint_hybrid.npz"
    )

    metadata = read_json(
        prediction_path.with_suffix(".json")
    )

    verify_file(
        prediction_path,
        metadata["sha256"]
    )

    with np.load(
        prediction_path,
        allow_pickle=False
    ) as cached:

        expected_scores = cached["scores"]

        require(
            np.array_equal(
                cached["source_rows"],
                arrays["source_rows"]
            ),
            "Validation prediction alignment mismatch."
        )

    require(
        len(expected_scores) >= 10,
        "Insufficient validation examples."
    )

    rng = np.random.default_rng(42)

    indices = rng.choice(
        len(expected_scores),
        size=10,
        replace=False
    )

    errors = []

    print("\nREAL MODEL INFERENCE TEST")
    print("-" * 65)

    for index in indices:

        reference = decode_sequence(
            arrays["reference"][index]
        )

        alternate = decode_sequence(
            arrays["alternate"][index]
        )

        result = engine.predict(
            reference,
            alternate
        )

        expected = float(expected_scores[index])
        actual = result["raw_score"]

        error = abs(expected - actual)

        errors.append(error)

        print(
            f"Variant {index:>7} | "
            f"{result['mutation']} | "
            f"{result['classification']:>10} | "
            f"Error: {error:.8f}"
        )

        require(
            error <= 1e-4,
            "Application and notebook predictions differ."
        )

        require(
            0 <= result["calibrated_score"] <= 1,
            "Invalid calibrated score."
        )

    print("-" * 65)

    print("Test cases:", len(indices))
    print("Maximum absolute error:", max(errors))
    print("Notebook prediction parity: PASS")


def test_invalid_inputs():

    invalid_pairs = [
        ("A" * 201, "A" * 201),
        ("A" * 200, "C" * 200),
        ("N" * 201, "A" * 201),
        ("A" * 201, "C" + "A" * 200),
        ("A" * 201, "C" * 201),
    ]

    for reference, alternate in invalid_pairs:

        try:
            validate_pair(reference, alternate)
        except ValueError:
            continue

        raise AssertionError(
            "Invalid DNA input was accepted."
        )

    print("Invalid DNA input tests: PASS")


if __name__ == "__main__":

    test_invalid_inputs()
    test_inference()

    print("\nFINAL STATUS: PASS")


