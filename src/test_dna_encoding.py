
import numpy as np

from dna_encoding import (
    BASES,
    CENTER,
    WINDOW_SIZE,
    FEATURE_NAMES,
    encode_sequences,
    one_hot_encode,
    mutation_aware_input,
    extract_features,
    validate_pair
)


def main():

    print("=" * 60)
    print("DNA ENCODING UNIT TESTS")
    print("=" * 60)

    # Test every possible SNV substitution.

    references = []
    alternates = []
    substitutions = []

    for ref in BASES:

        for alt in BASES:

            if ref == alt:
                continue

            references.append(
                "A" * 100 + ref + "T" * 100
            )

            alternates.append(
                "A" * 100 + alt + "T" * 100
            )

            substitutions.append(
                (ref, alt)
            )

    ref_codes = encode_sequences(
        references
    )

    alt_codes = encode_sequences(
        alternates
    )

    # Test integer encoding.

    assert ref_codes.shape == (12, 201)
    assert alt_codes.shape == (12, 201)

    assert ref_codes.dtype == np.uint8

    assert np.all(ref_codes <= 3)
    assert np.all(alt_codes <= 3)

    for i, (ref, alt) in enumerate(
        substitutions
    ):

        assert (
            ref_codes[i, CENTER]
            == BASES.index(ref)
        )

        assert (
            alt_codes[i, CENTER]
            == BASES.index(alt)
        )

    print("[PASS] Integer encoding")

    # Test mutation positions.

    mask = validate_pair(
        ref_codes,
        alt_codes
    )

    assert np.all(mask.sum(axis=1) == 1)
    assert np.all(mask[:, CENTER])

    print("[PASS] Mutation position")

    # Test one-hot encoding.

    one_hot = one_hot_encode(
        ref_codes
    )

    assert one_hot.shape == (12, 201, 4)

    assert np.all(
        one_hot.sum(axis=2) == 1
    )

    assert np.array_equal(
        one_hot.argmax(axis=2),
        ref_codes
    )

    print("[PASS] One-hot encoding")

    # Test CNN input.

    cnn_input = mutation_aware_input(
        ref_codes,
        alt_codes
    )

    assert cnn_input.shape == (
        12, 201, 13
    )

    assert cnn_input.dtype == np.float32

    assert np.all(
        cnn_input[:, :, 8:12].sum(axis=2) == 0
    )

    assert np.all(
        np.abs(
            cnn_input[:, :, 8:12]
        ).sum(axis=(1, 2)) == 2
    )

    assert np.array_equal(
        cnn_input[:, :, 12],
        mask
    )

    print("[PASS] Mutation-aware CNN input")

    # Test statistical features.

    features = extract_features(
        ref_codes,
        alt_codes
    )

    assert features.shape == (12, 27)

    assert len(FEATURE_NAMES) == 27

    assert np.isfinite(features).all()

    assert np.array_equal(
        features[:, :12],
        np.eye(12)
    )

    for i, (ref, alt) in enumerate(
        substitutions
    ):

        transition = (
            ref + alt in {
                "AG", "GA", "CT", "TC"
            }
        )

        assert features[i, 12] == int(
            transition
        )

        expected_delta = (
            int(alt in "GC")
            - int(ref in "GC")
        ) / WINDOW_SIZE

        assert np.isclose(
            features[i, 15],
            expected_delta
        )

        assert np.isclose(
            features[i, 18],
            expected_delta * WINDOW_SIZE / 21
        )

    assert np.all(
        features[:, 19:23].sum(axis=1) == 1
    )

    assert np.all(
        features[:, 23:27].sum(axis=1) == 1
    )

    print("[PASS] Statistical features")
    print("[PASS] All 12 substitution types")

    # Test invalid inputs.

    invalid_sequences = [
        "A" * 200,
        "A" * 200 + "N",
        "A" * 202
    ]

    for sequence in invalid_sequences:

        try:

            encode_sequences([sequence])

        except ValueError:

            pass

        else:

            raise AssertionError(
                "Invalid DNA was accepted."
            )

    # Identical sequences must be rejected.

    try:

        validate_pair(
            ref_codes,
            ref_codes
        )

    except ValueError:

        pass

    else:

        raise AssertionError(
            "Identical DNA pair accepted."
        )

    print("[PASS] Invalid sequence rejection")

    print("\nARRAY SHAPES")

    print("Reference:", ref_codes.shape)
    print("Alternate:", alt_codes.shape)
    print("One-hot:", one_hot.shape)
    print("CNN input:", cnn_input.shape)
    print("Features:", features.shape)

    print("\nFINAL STATUS: PASS")


if __name__ == "__main__":

    main()

