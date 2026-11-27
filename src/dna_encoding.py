
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

WINDOW_SIZE = 201
CENTER = 100

BASES = "ACGT"

LOCAL_RADIUS = 10

LOCAL_START = CENTER - LOCAL_RADIUS
LOCAL_END = CENTER + LOCAL_RADIUS + 1

# ASCII lookup table.
# Invalid nucleotides receive the value 255.

LOOKUP = np.full(
    256, 255, dtype=np.uint8
)

for index, base in enumerate(BASES):

    LOOKUP[ord(base)] = index
    LOOKUP[ord(base.lower())] = index


# ============================================================
# FEATURE DEFINITIONS
# ============================================================

SUBSTITUTIONS = [
    (ref, alt)
    for ref in BASES
    for alt in BASES
    if ref != alt
]

SUBSTITUTION_NAMES = [
    f"sub_{ref}_to_{alt}"
    for ref, alt in SUBSTITUTIONS
]

SUBSTITUTION_LOOKUP = np.full(
    (4, 4), -1, dtype=np.int8
)

for index, (ref, alt) in enumerate(
    SUBSTITUTIONS
):

    SUBSTITUTION_LOOKUP[
        BASES.index(ref),
        BASES.index(alt)
    ] = index


FEATURE_NAMES = SUBSTITUTION_NAMES + [
    "is_transition",
    "reference_gc",
    "alternate_gc",
    "delta_gc",
    "reference_local_gc",
    "alternate_local_gc",
    "delta_local_gc"
] + [
    f"left_neighbor_{base}"
    for base in BASES
] + [
    f"right_neighbor_{base}"
    for base in BASES
]

N_FEATURES = len(FEATURE_NAMES)

EYE = np.eye(
    4, dtype=np.float32
)


# ============================================================
# INTEGER ENCODING
# ============================================================

def encode_sequences(sequences):

    cleaned = [
        str(sequence).strip().upper()
        for sequence in sequences
    ]

    if not cleaned:

        return np.empty(
            (0, WINDOW_SIZE),
            dtype=np.uint8
        )

    if any(
        len(sequence) != WINDOW_SIZE
        for sequence in cleaned
    ):

        raise ValueError(
            "Every DNA sequence must have 201 bases."
        )

    try:

        raw = "".join(cleaned).encode("ascii")

    except UnicodeEncodeError as error:

        raise ValueError(
            "DNA contains invalid characters."
        ) from error

    ascii_array = np.frombuffer(
        raw, dtype=np.uint8
    )

    encoded = LOOKUP[ascii_array]

    encoded = encoded.reshape(
        len(cleaned),
        WINDOW_SIZE
    )

    if np.any(encoded > 3):

        raise ValueError(
            "DNA contains nucleotides other than A, C, G, T."
        )

    return encoded


# ============================================================
# ENCODED ARRAY VALIDATION
# ============================================================

def validate_codes(encoded):

    encoded = np.asarray(encoded)

    if (
        encoded.ndim != 2
        or encoded.shape[1] != WINDOW_SIZE
    ):

        raise ValueError(
            "Expected shape: (N, 201)."
        )

    if encoded.dtype.kind not in "iu":

        raise ValueError(
            "Nucleotide codes must be integers."
        )

    if np.any(
        (encoded < 0) | (encoded > 3)
    ):

        raise ValueError(
            "Nucleotide codes must be between 0 and 3."
        )

    return encoded


def validate_pair(ref_codes, alt_codes):

    ref_codes = validate_codes(
        ref_codes
    )

    alt_codes = validate_codes(
        alt_codes
    )

    if ref_codes.shape != alt_codes.shape:

        raise ValueError(
            "Reference and alternate shapes differ."
        )

    mutation_mask = (
        ref_codes != alt_codes
    )

    if not np.all(
        mutation_mask.sum(axis=1) == 1
    ):

        raise ValueError(
            "Each variant must contain exactly one mutation."
        )

    if not np.all(
        mutation_mask[:, CENTER]
    ):

        raise ValueError(
            "Mutation must be at index 100."
        )

    return mutation_mask


# ============================================================
# ONE-HOT ENCODING
# ============================================================

def one_hot_encode(encoded):

    encoded = validate_codes(encoded)

    return EYE[encoded]


# ============================================================
# MUTATION-AWARE CNN REPRESENTATION
# ============================================================

def mutation_aware_input(
    ref_codes,
    alt_codes
):

    mask = validate_pair(
        ref_codes,
        alt_codes
    )

    ref_one_hot = one_hot_encode(
        ref_codes
    )

    alt_one_hot = one_hot_encode(
        alt_codes
    )

    difference = (
        alt_one_hot - ref_one_hot
    )

    mask = mask.astype(
        np.float32
    )[:, :, None]

    combined = np.concatenate(
        [
            ref_one_hot,
            alt_one_hot,
            difference,
            mask
        ],
        axis=2
    )

    return combined


# ============================================================
# GC CONTENT
# ============================================================

def gc_content(encoded):

    gc_mask = (
        (encoded == 1)
        | (encoded == 2)
    )

    return gc_mask.mean(
        axis=1,
        dtype=np.float32
    )


# ============================================================
# STATISTICAL FEATURES
# ============================================================

def extract_features(
    ref_codes,
    alt_codes
):

    validate_pair(
        ref_codes,
        alt_codes
    )

    n = len(ref_codes)

    features = np.zeros(
        (n, N_FEATURES),
        dtype=np.float32
    )

    rows = np.arange(n)

    ref_base = ref_codes[:, CENTER]
    alt_base = alt_codes[:, CENTER]

    substitution_ids = SUBSTITUTION_LOOKUP[
        ref_base, alt_base
    ]

    if np.any(substitution_ids < 0):

        raise ValueError(
            "Invalid nucleotide substitution."
        )

    # Columns 0-11:
    # Twelve substitution types.

    features[
        rows, substitution_ids
    ] = 1.0

    # Column 12:
    # Transition indicator.
    # A/G are even codes; C/T are odd codes.

    features[:, 12] = (
        ref_base % 2 == alt_base % 2
    )

    # Columns 13-15:
    # Full-window GC content.

    ref_gc = gc_content(ref_codes)
    alt_gc = gc_content(alt_codes)

    features[:, 13] = ref_gc
    features[:, 14] = alt_gc
    features[:, 15] = alt_gc - ref_gc

    # Columns 16-18:
    # Local 21-base GC content.

    ref_local = ref_codes[
        :, LOCAL_START:LOCAL_END
    ]

    alt_local = alt_codes[
        :, LOCAL_START:LOCAL_END
    ]

    ref_local_gc = gc_content(
        ref_local
    )

    alt_local_gc = gc_content(
        alt_local
    )

    features[:, 16] = ref_local_gc
    features[:, 17] = alt_local_gc

    features[:, 18] = (
        alt_local_gc - ref_local_gc
    )

    # Columns 19-22:
    # Left neighbouring nucleotide.

    features[:, 19:23] = EYE[
        ref_codes[:, CENTER - 1]
    ]

    # Columns 23-26:
    # Right neighbouring nucleotide.

    features[:, 23:27] = EYE[
        ref_codes[:, CENTER + 1]
    ]

    return features

