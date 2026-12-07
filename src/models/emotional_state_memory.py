import json
import math
import time
from collections import deque

import torch
import torch.nn.functional as F

from config.emotions import (
    EMOTION_NAMES,
    EMOTION_TO_ID,
    EMOTION_VALENCE,
    NUM_EMOTIONS,
    PROFILE_EMOTION_BASELINES,
    PROFILE_EMOTION_GAINS,
    PROFILE_EMOTION_RETENTION,
    PROFILE_IDS,
    PROFILE_NAMES,
)
from models.emotion_dynamics import apply_emotion_event, decay_emotions

STATE_VERSION = 2

# Habituation constants
HABITUATION_SIMILARITY_THRESHOLD = 0.85
HABITUATION_DECAY_SECONDS = 86400
HABITUATION_RATE = 0.3
HABITUATION_FLOOR = -0.3

# Compatibility exports for callers that used the old binary valence grouping.
POSITIVE_EMOTIONS = {
    index for index, value in enumerate(EMOTION_VALENCE) if value > 0
}
NEGATIVE_EMOTIONS = {
    index for index, value in enumerate(EMOTION_VALENCE) if value < 0
}


class EmotionalStateMemory:
    """Track slow profile state and fast, mixed emotional intensities.

    `profile_state` is a 256-dimensional, slowly moving regulation-profile
    embedding. `emotion_state` independently tracks the six transient emotion
    intensities, so sadness, anger and fear no longer collapse into one
    "depressed" state.
    """

    def __init__(self, model, initial_profile="depressed", momentum=0.85, device="cpu"):
        if initial_profile not in PROFILE_IDS:
            raise ValueError(f"Unknown profile: {initial_profile}")

        self.device = device
        self.momentum = momentum
        self.num_profiles = model.num_profiles

        with torch.no_grad():
            self.profile_embeddings = (
                model.profile_embedding.weight.detach().clone().to(device)
            )

        initial_id = PROFILE_IDS[initial_profile]
        self.profile_state = self.profile_embeddings[initial_id].clone()
        self.initial_profile = initial_profile
        self.emotion_state = self._profile_emotion_tensor(
            PROFILE_EMOTION_BASELINES, initial_profile
        )
        self.emotion_trend = torch.zeros(NUM_EMOTIONS, device=device)
        self.last_update_timestamp = time.time()
        self._pending_emotion_state = None

        self.interaction_history = deque(maxlen=200)
        self.message_memory = {}
        self._next_memory_id = 0
        self.user_facts = []
        self.self_facts = []

    @property
    def emotional_state(self):
        """Backward-compatible alias for the former 256-d profile state."""
        return self.profile_state

    @emotional_state.setter
    def emotional_state(self, value):
        self.profile_state = value

    def _profile_emotion_tensor(self, table, profile=None):
        profile = profile or self.initial_profile
        return torch.tensor(
            table[PROFILE_IDS[profile]],
            dtype=torch.float32,
            device=self.device,
        )

    def compute_habituation(self, text_embedding):
        """Return impact factor and repetition count for a text embedding."""
        now = time.time()
        emb = text_embedding.detach().cpu()
        if emb.dim() > 1:
            emb = emb.mean(dim=0)
        emb = emb.unsqueeze(0)

        best_sim = -1.0
        best_key = None
        for key, mem in self.message_memory.items():
            stored_emb = torch.tensor(
                mem["embedding"], dtype=torch.float32
            ).unsqueeze(0)
            sim = F.cosine_similarity(emb, stored_emb, dim=1).item()
            if sim > best_sim:
                best_sim = sim
                best_key = key

        if best_sim >= HABITUATION_SIMILARITY_THRESHOLD and best_key is not None:
            mem = self.message_memory[best_key]
            elapsed = now - mem["last_seen"]
            decay = int(elapsed / HABITUATION_DECAY_SECONDS)
            decayed_count = max(1, mem["count"] - decay)

            mem["count"] = decayed_count + 1
            mem["last_seen"] = now
            old = torch.tensor(mem["embedding"], dtype=torch.float32)
            mem["embedding"] = (0.9 * old + 0.1 * emb.squeeze(0)).tolist()
        else:
            best_key = str(self._next_memory_id)
            self._next_memory_id += 1
            self.message_memory[best_key] = {
                "embedding": emb.squeeze(0).tolist(),
                "count": 1,
                "last_seen": now,
            }

        effective_count = self.message_memory[best_key]["count"]
        factor = max(
            1.0 - (effective_count - 1) * HABITUATION_RATE,
            HABITUATION_FLOOR,
        )
        return factor, effective_count

    def current_emotions(self, now=None):
        """Return the current intensities including idle time since the last event."""
        now = time.time() if now is None else now
        elapsed_steps = max(0.0, now - self.last_update_timestamp) / 60.0
        return decay_emotions(
            self.emotion_state,
            self._profile_emotion_tensor(PROFILE_EMOTION_BASELINES),
            self._profile_emotion_tensor(PROFILE_EMOTION_RETENTION),
            elapsed_steps,
        )

    def _next_emotion_state(self, probs, self_ref, habituation_factor):
        """Advance one interaction using the intensities left after idle decay."""
        baseline = self._profile_emotion_tensor(PROFILE_EMOTION_BASELINES)
        retention = self._profile_emotion_tensor(PROFILE_EMOTION_RETENTION)
        gains = self._profile_emotion_tensor(PROFILE_EMOTION_GAINS)

        decayed = decay_emotions(self.current_emotions(), baseline, retention, steps=1)
        probs = probs.to(self.device)
        strength = (1.0 + self_ref) * max(0.0, habituation_factor)
        state = apply_emotion_event(decayed, probs, gains, strength)

        # Repeated positive statements can become mildly annoying. Repeated
        # negative statements are treated as numbed rather than inverted into
        # an implausible positive emotion.
        if habituation_factor < 0:
            valence_weights = torch.tensor(
                EMOTION_VALENCE, device=self.device, dtype=probs.dtype
            )
            positive_mass = probs[valence_weights > 0].sum()
            state[EMOTION_TO_ID["anger"]] += (
                abs(habituation_factor) * positive_mass * 0.2 * (1.0 + self_ref)
            )

        return state.clamp_(0.0, 1.0)

    def compute_emotional_impact(
        self,
        text_logits,
        neurotransmitters,
        self_ref_score,
        text_embedding=None,
    ):
        """Compute slow profile shift and a pending six-emotion update.

        The return signature remains compatible with version 1. `update()`
        commits the pending transient emotion state.
        """
        _ = neurotransmitters
        probs = F.softmax(text_logits.detach().float().mean(dim=0), dim=0)
        self_ref = self_ref_score.detach().mean().item()
        valence_weights = torch.tensor(
            EMOTION_VALENCE, dtype=probs.dtype, device=probs.device
        )
        valence = torch.dot(probs, valence_weights).item()

        habituation_factor = 1.0
        habituation_count = 0
        if text_embedding is not None:
            habituation_factor, habituation_count = self.compute_habituation(
                text_embedding
            )

        self._pending_emotion_state = self._next_emotion_state(
            probs, self_ref, habituation_factor
        )

        # Older saves can hold a mixture of profiles. Relax that mixture
        # toward the selected regulation profile independently of text valence.
        profile_baseline = self.profile_embeddings[PROFILE_IDS[self.initial_profile]]
        return (
            profile_baseline,
            valence,
            self_ref,
            habituation_factor,
            habituation_count,
        )

    def update(self, shift_vector, text="", valence=0.0):
        """Commit slow profile and fast emotion state updates."""
        self.profile_state = (
            self.momentum * self.profile_state
            + (1 - self.momentum) * shift_vector
        )

        if self._pending_emotion_state is not None:
            self.emotion_trend = (
                self._pending_emotion_state - self.emotion_state
            )
            self.emotion_state = self._pending_emotion_state
            self._pending_emotion_state = None

        self.last_update_timestamp = time.time()
        self.interaction_history.append({
            "text": text,
            "valence": valence,
            "timestamp": self.last_update_timestamp,
            "emotion_state": self.emotion_state.detach().cpu().tolist(),
        })

    def get_profile_vec(self, batch_size=1):
        return self.profile_state.unsqueeze(0).expand(batch_size, -1)

    def get_emotion_vec(self, batch_size=1):
        return self.current_emotions().unsqueeze(0).expand(batch_size, -1)

    def get_emotion_delta(self, batch_size=1):
        """Return deviations from the selected profile's resting intensities."""
        baseline = self._profile_emotion_tensor(PROFILE_EMOTION_BASELINES)
        return self.get_emotion_vec(batch_size) - baseline

    def get_mood_summary(self):
        state = self.profile_state.unsqueeze(0)
        similarities = F.cosine_similarity(
            state, self.profile_embeddings, dim=1
        )
        sims = similarities.cpu().detach()
        sims = (sims - sims.min()) / (sims.max() - sims.min() + 1e-8)
        return {
            PROFILE_NAMES[index]: sims[index].item()
            for index in range(self.num_profiles)
        }

    def get_dominant_mood(self):
        summary = self.get_mood_summary()
        return max(summary, key=summary.get)

    def get_emotion_summary(self):
        state = self.current_emotions().detach().cpu()
        return {
            name: state[index].item()
            for index, name in enumerate(EMOTION_NAMES)
        }

    def get_dominant_emotion(self):
        return EMOTION_NAMES[int(self.current_emotions().argmax().item())]

    def get_emotion_trend(self):
        trend = self.emotion_trend.detach().cpu()
        return {
            name: trend[index].item()
            for index, name in enumerate(EMOTION_NAMES)
        }

    def get_internal_valence(self):
        state = self.current_emotions()
        weights = torch.tensor(
            EMOTION_VALENCE,
            dtype=state.dtype,
            device=state.device,
        )
        return (torch.dot(state, weights) / state.sum().clamp_min(1e-8)).item()

    def get_valence_trend(self, last_n=10):
        recent = list(self.interaction_history)[-last_n:]
        if not recent:
            return 0.0
        return sum(item["valence"] for item in recent) / len(recent)

    def reset(self, profile="depressed"):
        if profile not in PROFILE_IDS:
            raise ValueError(f"Unknown profile: {profile}")
        pid = PROFILE_IDS[profile]
        self.profile_state = self.profile_embeddings[pid].clone()
        self.initial_profile = profile
        self.emotion_state = self._profile_emotion_tensor(
            PROFILE_EMOTION_BASELINES, profile
        )
        self.emotion_trend.zero_()
        self._pending_emotion_state = None
        self.last_update_timestamp = time.time()
        self.interaction_history.clear()

    def clear_memory(self):
        self.message_memory.clear()
        self._next_memory_id = 0

    def save(self, path, conversation_history=None):
        profile_state = self.profile_state.detach().cpu().tolist()
        data = {
            "state_version": STATE_VERSION,
            "profile_state": profile_state,
            # Legacy alias for readers that still expect the version-1 key.
            "emotional_state": profile_state,
            "emotion_state": self.emotion_state.detach().cpu().tolist(),
            "emotion_trend": self.emotion_trend.detach().cpu().tolist(),
            "last_update_timestamp": self.last_update_timestamp,
            "initial_profile": self.initial_profile,
            "momentum": self.momentum,
            "history": [
                {
                    "text": item["text"],
                    "valence": item["valence"],
                    "timestamp": item["timestamp"],
                    "emotion_state": item.get("emotion_state"),
                }
                for item in self.interaction_history
            ],
            "message_memory": self.message_memory,
            "next_memory_id": self._next_memory_id,
            "user_facts": self.user_facts,
            "self_facts": self.self_facts,
        }
        if conversation_history is not None:
            data["conversation_history"] = conversation_history
        with open(path, "w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=2)

    def load(self, path):
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)
        if not isinstance(data, dict):
            raise ValueError("Emotional state must be a JSON object")

        version = data.get("state_version", 1)
        if version not in (1, STATE_VERSION):
            raise ValueError(f"Unsupported emotional state version: {version}")

        profile_data = data.get(
            "profile_state", data.get("emotional_state")
        )
        if profile_data is None:
            raise ValueError("State file contains no profile state")
        profile_state = torch.tensor(
            profile_data, dtype=torch.float32, device=self.device
        )
        if profile_state.shape != self.profile_embeddings.shape[1:] or not profile_state.isfinite().all():
            raise ValueError("Invalid regulation profile vector")

        profile = data.get("initial_profile", "depressed")
        if profile not in PROFILE_IDS:
            raise ValueError(f"Unknown profile: {profile}")
        momentum = float(data.get("momentum", self.momentum))
        if not 0 <= momentum <= 1:
            raise ValueError("Profile momentum must be in [0, 1]")

        if version == STATE_VERSION:
            if "emotion_state" not in data or "emotion_trend" not in data:
                raise ValueError("Version 2 state requires emotion intensities and trend")
            emotion_state = torch.tensor(
                data["emotion_state"], dtype=torch.float32, device=self.device
            )
            emotion_trend = torch.tensor(
                data["emotion_trend"], dtype=torch.float32, device=self.device
            )
        else:
            # Version-1 migration: initialize transients at the selected
            # profile baseline while preserving the learned 256-d state.
            emotion_state = self._profile_emotion_tensor(
                PROFILE_EMOTION_BASELINES, profile
            )
            emotion_trend = torch.zeros(
                NUM_EMOTIONS, device=self.device
            )

        last_update = float(data.get("last_update_timestamp", time.time()))
        if not math.isfinite(last_update):
            raise ValueError("Invalid emotion update timestamp")
        if any(
            values.shape != (NUM_EMOTIONS,) or not values.isfinite().all()
            for values in (emotion_state, emotion_trend)
        ):
            raise ValueError("Invalid emotion intensities or trend")

        self.profile_state = profile_state
        self.initial_profile = profile
        self.momentum = momentum
        self.emotion_state = emotion_state.clamp(0.0, 1.0)
        self.emotion_trend = emotion_trend
        self.last_update_timestamp = last_update
        self._pending_emotion_state = None
        self.interaction_history = deque(maxlen=200)
        for item in data.get("history", []):
            self.interaction_history.append(item)
        self.message_memory = data.get("message_memory", {})
        self._next_memory_id = data.get(
            "next_memory_id", len(self.message_memory)
        )
        self.user_facts = data.get("user_facts", [])
        self.self_facts = data.get("self_facts", [])
        return data.get("conversation_history")
