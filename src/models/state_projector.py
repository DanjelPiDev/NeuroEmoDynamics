import torch
import torch.nn as nn

from config.emotions import (
    DIALOGUE_EMOTION_IDS, EMOTION_NEUROMOD_SHIFTS, EMOTION_VALENCE, EXPECTED_NT_LEVELS,
    NUM_EMOTIONS, PROFILE_EMOTION_BASELINES, PROFILE_EMOTION_GAINS, PROFILE_EMOTION_RETENTION,
)
from models.emotion_dynamics import apply_emotion_event, decay_emotions, sample_emotion_history


class StateVectorProjector(nn.Module):
    """Projects SNN state vectors into Llama3's embedding space as virtual tokens.

    Input vector layout:
        - profile state: 256 dims
        - serotonin_mean: 1 dim
        - dopamine_mean: 1 dim
        - norepinephrine_mean: 1 dim
        - emotion_probs: 6 dims (softmax over 6 emotion classes)
        - valence: 1 dim (-1 to +1)
        - habituation_factor: 1 dim (-0.3 to 1.0)
        - current internal emotion intensities: 6 dims (v2)
        - last emotion update: 6 dims (v2)

    Output: (num_virtual_tokens, hidden_size) embeddings for Llama3.
    """

    # Checkpoint dimensions are fixed by their feature schema.
    LEGACY_STATE_DIM = 267
    STATE_DIM = 279

    def __init__(self, hidden_size=4096, num_virtual_tokens=4, state_dim=STATE_DIM):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_virtual_tokens = num_virtual_tokens

        self.projector = nn.Sequential(
            nn.Linear(state_dim, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, num_virtual_tokens * hidden_size),
        )
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, state_vector):
        """
        Args:
            state_vector: (batch_size, state_dim) or (state_dim,)

        Returns:
            (batch_size, num_virtual_tokens, hidden_size)
        """
        if state_vector.dim() == 1:
            state_vector = state_vector.unsqueeze(0)

        state_vector = state_vector.to(dtype=self.projector[0].weight.dtype)

        projected = self.projector(state_vector)
        projected = projected.view(-1, self.num_virtual_tokens, self.hidden_size)
        return self.norm(projected)


def _nt_mean(value, batch_size, device):
    """Reduce a neuromodulator gate to (batch_size, 1).

    The UI runs NED on a batch of identical copies, so gates can arrive as
    (16, N) while the emotional state has batch size 1; extra rows are averaged.
    """
    if not isinstance(value, torch.Tensor):
        return torch.tensor([[float(value)]], device=device).expand(batch_size, 1)
    value = value.to(device=device, dtype=torch.float32)
    if value.dim() == 2:
        means = value.mean(dim=-1, keepdim=True)
        if means.shape[0] == batch_size:
            return means
        return means.mean(dim=0, keepdim=True).expand(batch_size, 1)
    return value.mean().view(1, 1).expand(batch_size, 1)


def build_state_vector(emotional_state, serotonin, dopamine, norepinephrine,
                       emotion_probs, valence, habituation_factor, *,
                       emotion_state=None, emotion_trend=None):
    """Assemble individual SNN outputs into a single state vector.

    Args:
        emotional_state: (256,) or (B, 256) continuous profile embedding
        serotonin: (B, 512) or scalar mean
        dopamine: (B, 1024) or scalar mean
        norepinephrine: (B, 256) or scalar mean
        emotion_probs: (6,) or (B, 6) softmax probabilities
        valence: float or (B,) tensor
        habituation_factor: float or (B,) tensor

    Returns:
        (B, 279) with emotion_state and emotion_trend, otherwise the legacy
        (B, 267) vector.
    """
    device = emotional_state.device

    if emotional_state.dim() == 1:
        emotional_state = emotional_state.unsqueeze(0)
    B = emotional_state.shape[0]

    # Reduce NT vectors to scalar means
    sero_mean = _nt_mean(serotonin, B, device)
    dopa_mean = _nt_mean(dopamine, B, device)
    # NED outputs norepinephrine as a 1 + sigmoid gain; the LoRA is trained on the [0, 1] level.
    ne_mean = _nt_mean(norepinephrine, B, device) - 1.0

    def columns(value, width):
        return torch.as_tensor(value, device=device, dtype=torch.float32).reshape(-1, width).expand(B, -1)

    pieces = [
        emotional_state.float(), sero_mean, dopa_mean, ne_mean,
        columns(emotion_probs, NUM_EMOTIONS), columns(valence, 1), columns(habituation_factor, 1),
    ]
    if (emotion_state is None) != (emotion_trend is None):
        raise ValueError("emotion_state and emotion_trend must be supplied together")
    if emotion_state is not None:
        pieces.extend((columns(emotion_state, NUM_EMOTIONS), columns(emotion_trend, NUM_EMOTIONS)))
    return torch.cat(pieces, dim=1)


def emotion_label_to_state_vector(emotion_label, profile_embeddings, device="cpu",
                                  noise_std=0.05):
    """Convert an empathetic_dialogues emotion label to a synthetic SNN state vector.

    Used during training to create (state_vector, conversation) pairs from the dataset.

    Args:
        emotion_label: str, e.g. "sad", "anxious", "joyful"
        profile_embeddings: (5, 256) tensor from NED model
        device: torch device
        noise_std: noise to add for diversity

    Returns:
        (279,) state vector
    """
    profile_id = torch.randint(len(profile_embeddings), ()).item()
    profile = profile_embeddings[profile_id].to(device=device, dtype=torch.float32)
    profile = profile + torch.randn_like(profile) * noise_std

    probs = profile.new_full((NUM_EMOTIONS,), 1 / NUM_EMOTIONS)
    label_id = DIALOGUE_EMOTION_IDS.get(emotion_label.lower().strip())
    if label_id is not None:
        probs.fill_(0.03)
        probs[label_id] = 1 - 0.03 * (NUM_EMOTIONS - 1)

    baseline = profile.new_tensor([PROFILE_EMOTION_BASELINES[profile_id]])
    retention = profile.new_tensor([PROFILE_EMOTION_RETENTION[profile_id]])
    gains = profile.new_tensor([PROFILE_EMOTION_GAINS[profile_id]])
    prior = sample_emotion_history(baseline, retention, gains)
    habituation = (0.8 + 0.2 * torch.randn((), device=device)).clamp(0, 1)
    state = apply_emotion_event(decay_emotions(prior, baseline, retention, 1), probs, gains, habituation)
    trend = state - prior
    levels = profile.new_tensor(EXPECTED_NT_LEVELS[profile_id])
    levels = (levels + (state - baseline).squeeze(0) @ profile.new_tensor(EMOTION_NEUROMOD_SHIFTS)).clamp(0, 1)
    serotonin, dopamine, norepinephrine = levels.unbind()
    return build_state_vector(
        profile, serotonin, dopamine, 1 + norepinephrine, probs,
        probs @ profile.new_tensor(EMOTION_VALENCE), habituation,
        emotion_state=state, emotion_trend=trend,
    ).squeeze(0)
