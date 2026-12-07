"""Canonical emotion and profile definitions.

The ordering in this module is part of the persisted-state and checkpoint
format.  Do not duplicate these tables elsewhere; import them instead.
"""

EMOTION_NAMES = (
    "sadness",
    "joy",
    "love",
    "anger",
    "fear",
    "surprise",
)
EMOTION_TO_ID = {name: index for index, name in enumerate(EMOTION_NAMES)}
NUM_EMOTIONS = len(EMOTION_NAMES)

PROFILE_NAMES = {
    0: "depressed",
    1: "anxious",
    2: "healthy",
    3: "impulsive",
    4: "resilient",
}
PROFILE_IDS = {name: index for index, name in PROFILE_NAMES.items()}
NUM_PROFILES = len(PROFILE_NAMES)

# Signed valence used to summarize an emotion mixture. Surprise is deliberately
# neutral: its valence depends on context and should not be hard-coded positive.
EMOTION_VALENCE = (-0.8, 1.0, 0.9, -0.7, -0.8, 0.0)

# Map EmpatheticDialogues annotations to the six model classes.
DIALOGUE_EMOTION_GROUPS = {
    "sadness": ("sad", "lonely", "devastated", "guilty", "ashamed", "disappointed",
                "nostalgic", "sentimental"),
    "joy": ("joyful", "excited", "grateful", "content", "hopeful", "prepared",
            "anticipating", "confident", "proud"),
    "love": ("caring", "faithful", "trusting"),
    "anger": ("angry", "furious", "annoyed", "disgusted", "jealous", "commanding"),
    "fear": ("anxious", "nervous", "terrified", "apprehensive", "afraid",
             "embarrassed", "worried"),
    "surprise": ("surprised", "impressed"),
}
DIALOGUE_EMOTION_IDS = {
    label: EMOTION_TO_ID[emotion]
    for emotion, labels in DIALOGUE_EMOTION_GROUPS.items()
    for label in (emotion, *labels)
}

# Expected [serotonin, dopamine, norepinephrine] levels for each profile.
EXPECTED_NT_LEVELS = (
    (0.3, 0.4, 0.6),  # depressed
    (0.6, 0.5, 0.8),  # anxious
    (0.8, 0.7, 0.5),  # healthy
    (0.5, 0.6, 0.7),  # impulsive
    (0.7, 0.5, 0.6),  # resilient
)

# Resting intensities. Values are independent rather than a probability
# distribution so mixed emotions can coexist.
PROFILE_EMOTION_BASELINES = (
    (0.24, 0.03, 0.03, 0.05, 0.08, 0.02),  # depressed
    (0.07, 0.04, 0.03, 0.08, 0.22, 0.03),  # anxious
    (0.04, 0.12, 0.09, 0.03, 0.04, 0.04),  # healthy
    (0.04, 0.05, 0.03, 0.12, 0.08, 0.04),  # impulsive
    (0.04, 0.10, 0.08, 0.03, 0.04, 0.04),  # resilient
)

# Per-interaction retention. Higher values mean that an emotion decays more
# slowly toward its profile baseline.
PROFILE_EMOTION_RETENTION = (
    (0.93, 0.62, 0.72, 0.64, 0.84, 0.32),  # depressed
    (0.84, 0.68, 0.72, 0.63, 0.93, 0.38),  # anxious
    (0.78, 0.72, 0.80, 0.55, 0.70, 0.32),  # healthy
    (0.77, 0.68, 0.72, 0.68, 0.72, 0.42),  # impulsive
    (0.64, 0.77, 0.81, 0.45, 0.57, 0.28),  # resilient
)

# Profile-conditioned response gain. This changes emotional reactivity, not
# the emotion detected in the input text.
PROFILE_EMOTION_GAINS = (
    (1.35, 0.72, 0.75, 1.00, 1.08, 0.90),  # depressed
    (1.00, 0.88, 0.88, 1.12, 1.50, 1.05),  # anxious
    (1.00, 1.00, 1.00, 1.00, 1.00, 1.00),  # healthy
    (0.95, 1.00, 0.95, 1.60, 1.12, 1.20),  # impulsive
    (0.72, 1.10, 1.08, 0.72, 0.72, 0.90),  # resilient
)

# Synthetic training targets for the change in [serotonin, dopamine,
# norepinephrine] per unit of transient emotion above baseline.
# These coefficients describe the simulation, not measured physiology.
EMOTION_NEUROMOD_SHIFTS = (
    (-0.12, -0.18, 0.02),  # sadness
    (0.08, 0.18, 0.02),    # joy
    (0.10, 0.10, 0.00),    # love
    (-0.02, 0.03, 0.22),   # anger
    (-0.03, -0.06, 0.26),  # fear
    (0.00, 0.04, 0.16),    # surprise
)


def validate_configuration():
    """Raise ValueError when a canonical table has an invalid shape/value."""
    if len(EMOTION_VALENCE) != NUM_EMOTIONS:
        raise ValueError("Each emotion must have a valence")
    if len(EXPECTED_NT_LEVELS) != NUM_PROFILES or any(len(row) != 3 for row in EXPECTED_NT_LEVELS):
        raise ValueError("Each profile must have three baseline gate targets")
    if len(EMOTION_NEUROMOD_SHIFTS) != NUM_EMOTIONS or any(len(row) != 3 for row in EMOTION_NEUROMOD_SHIFTS):
        raise ValueError("Each emotion must have three gate shifts")

    tables = {
        "PROFILE_EMOTION_BASELINES": PROFILE_EMOTION_BASELINES,
        "PROFILE_EMOTION_RETENTION": PROFILE_EMOTION_RETENTION,
        "PROFILE_EMOTION_GAINS": PROFILE_EMOTION_GAINS,
    }
    for name, table in tables.items():
        if len(table) != NUM_PROFILES:
            raise ValueError(f"{name} must contain {NUM_PROFILES} profiles")
        if any(len(row) != NUM_EMOTIONS for row in table):
            raise ValueError(f"{name} rows must contain {NUM_EMOTIONS} emotions")

    if any(not 0.0 <= value < 1.0 for row in PROFILE_EMOTION_RETENTION for value in row):
        raise ValueError("Retention values must be in [0, 1)")


validate_configuration()
