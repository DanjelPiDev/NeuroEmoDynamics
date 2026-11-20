"""Immutable snapshot of the emotional state, safe to hand to other threads."""

from dataclasses import asdict, dataclass

from config.emotions import (
    EMOTION_NAMES,
    EMOTION_VALENCE,
    EXPECTED_NT_LEVELS,
    PROFILE_EMOTION_BASELINES,
    PROFILE_IDS,
)

NEURO_NAMES = ("serotonin", "dopamine", "norepinephrine")


def _mean(value):
    if value is None:
        return None
    if hasattr(value, "detach"):
        return float(value.detach().float().mean().item())
    return float(value)


def _clamp01(value):
    return min(1.0, max(0.0, value))


def neuro_levels(serotonin, dopamine, norepinephrine):
    """Collapse the model's per-neuron gates into three values in [0, 1].

    Serotonin and dopamine are sigmoid gates already; norepinephrine is a gain
    of 1 + sigmoid(...), so it is shifted from [1, 2] down to [0, 1].
    """
    sero, dopa, nore = _mean(serotonin), _mean(dopamine), _mean(norepinephrine)
    if None in (sero, dopa, nore):
        return None
    return (_clamp01(sero), _clamp01(dopa), _clamp01(nore - 1.0))


def neuro_from_model(model, profile_state):
    """Neuromodulator levels for the current profile state, without a forward pass.

    Mirrors the gate formulas in NeuroEmoDynamics.forward, so the levels stay
    current after profile switches, resets and state loads.
    """
    import torch

    gates = model.neuromod_gates
    with torch.no_grad():
        vec = profile_state.unsqueeze(0)
        return neuro_levels(
            torch.sigmoid(gates["serotonin"](vec)),
            torch.sigmoid(gates["dopamine"](vec)),
            1.0 + torch.sigmoid(gates["norepinephrine"](vec)),
        )


@dataclass(frozen=True)
class EmotionSnapshot:
    profile: str                 # base profile the emotions decay towards
    dominant_mood: str           # closest profile of the slow 256-d state
    dominant_emotion: str
    emotions: tuple              # six intensities in EMOTION_NAMES order, [0, 1]
    emotion_trend: tuple         # change caused by the last interaction
    baseline: tuple              # resting intensities of `profile`
    valence: float               # mood valence of the current emotion mix, [-1, 1]
    valence_trend: float         # mean text valence of recent interactions
    neuro: tuple = None          # (serotonin, dopamine, norepinephrine) or None

    @classmethod
    def from_esm(cls, esm, neuro=None):
        emotions = esm.get_emotion_summary()
        trend = esm.get_emotion_trend()
        profile = esm.initial_profile
        return cls(
            profile=profile,
            dominant_mood=esm.get_dominant_mood(),
            dominant_emotion=esm.get_dominant_emotion(),
            emotions=tuple(round(emotions[name], 4) for name in EMOTION_NAMES),
            emotion_trend=tuple(round(trend[name], 4) for name in EMOTION_NAMES),
            baseline=tuple(PROFILE_EMOTION_BASELINES[PROFILE_IDS[profile]]),
            valence=round(esm.get_internal_valence(), 4),
            valence_trend=round(esm.get_valence_trend(), 4),
            neuro=tuple(round(v, 4) for v in neuro) if neuro is not None else None,
        )

    @classmethod
    def from_values(cls, profile="healthy", emotions=None, neuro=None):
        """Build a snapshot without a model, e.g. to test the Unreal side."""
        baseline = PROFILE_EMOTION_BASELINES[PROFILE_IDS[profile]]
        values = dict(zip(EMOTION_NAMES, baseline))
        values.update(emotions or {})
        intensities = tuple(_clamp01(float(values[name])) for name in EMOTION_NAMES)
        total = max(sum(intensities), 1e-8)
        valence = sum(i * v for i, v in zip(intensities, EMOTION_VALENCE)) / total
        return cls(
            profile=profile,
            dominant_mood=profile,
            dominant_emotion=EMOTION_NAMES[max(range(len(intensities)), key=intensities.__getitem__)],
            emotions=intensities,
            emotion_trend=tuple(i - b for i, b in zip(intensities, baseline)),
            baseline=tuple(baseline),
            valence=round(valence, 4),
            valence_trend=0.0,
            neuro=tuple(neuro) if neuro is not None else EXPECTED_NT_LEVELS[PROFILE_IDS[profile]],
        )

    def to_dict(self):
        data = asdict(self)
        data["emotions"] = dict(zip(EMOTION_NAMES, self.emotions))
        data["emotion_trend"] = dict(zip(EMOTION_NAMES, self.emotion_trend))
        data["baseline"] = dict(zip(EMOTION_NAMES, self.baseline))
        data["neuro"] = dict(zip(NEURO_NAMES, self.neuro)) if self.neuro is not None else None
        return data
