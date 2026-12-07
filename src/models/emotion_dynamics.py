"""Emotion transitions shared by the session and synthetic training histories."""

import torch
import torch.nn.functional as F

EMOTION_EVENT_GAIN = 0.35


def decay_emotions(state, baseline, retention, steps):
    """Decay independent emotion intensities toward their regulation baseline."""
    return baseline + retention.pow(steps) * (state - baseline)


def apply_emotion_event(state, probabilities, gains, strength=1.0):
    """Add evidence for each emotion and bound the resulting intensities."""
    return (state + EMOTION_EVENT_GAIN * strength * probabilities * gains).clamp(0, 1)


def sample_emotion_history(baseline, retention, gains, generator=None):
    """Simulate a short history whose events are independent of any text label."""
    batch_size, num_emotions = baseline.shape
    options = {"device": baseline.device, "generator": generator}
    event_counts = torch.randint(4, (batch_size, 1), **options)
    state = baseline
    for turn in range(3):
        event = torch.randint(num_emotions, (batch_size,), **options)
        probabilities = F.one_hot(event, num_emotions).to(baseline.dtype)
        strength = 0.5 + torch.rand((batch_size, 1), **options)
        elapsed = 1.0 + 3.0 * torch.rand((batch_size, 1), **options)
        next_state = apply_emotion_event(
            decay_emotions(state, baseline, retention, elapsed),
            probabilities, gains, strength,
        )
        state = torch.where(turn < event_counts, next_state, state)
    return state
