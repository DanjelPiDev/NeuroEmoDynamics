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

    def _next_emotion_state(self, probs, self_ref, habituation_factor):
        """Apply profile-dependent activation and decay to six emotions."""
        now = time.time()
        elapsed_seconds = max(0.0, now - self.last_update_timestamp)
        # One update always represents at least one interaction. Longer gaps
        # cause additional decay toward the profile baseline.
        elapsed_steps = max(1.0, min(elapsed_seconds / 60.0, 1440.0))

        baseline = self._profile_emotion_tensor(PROFILE_EMOTION_BASELINES)
        retention = self._profile_emotion_tensor(PROFILE_EMOTION_RETENTION)
        retention = retention.pow(elapsed_steps)
        gains = self._profile_emotion_tensor(PROFILE_EMOTION_GAINS)

        decayed = baseline + retention * (self.emotion_state - baseline)
        effective_habituation = max(0.0, habituation_factor)
        event_strength = 0.35 * (1.0 + self_ref) * effective_habituation
        event = probs.to(self.device) * gains * event_strength

        # Repeated positive statements can become mildly annoying. Repeated
        # negative statements are treated as numbed rather than inverted into
        # an implausible positive emotion.
        if habituation_factor < 0:
            valence_weights = torch.tensor(
                EMOTION_VALENCE, device=self.device, dtype=probs.dtype
            )
            positive_mass = probs.to(self.device)[valence_weights > 0].sum()
            event[EMOTION_TO_ID["anger"]] += (
                abs(habituation_factor) * positive_mass * 0.2 * (1.0 + self_ref)
            )

        return (decayed + event).clamp_(0.0, 1.0)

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
        probs = F.softmax(text_logits.detach().mean(dim=0), dim=0)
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

        healthy_emb = self.profile_embeddings[PROFILE_IDS["healthy"]]
        depressed_emb = self.profile_embeddings[PROFILE_IDS["depressed"]]
        resilient_emb = self.profile_embeddings[PROFILE_IDS["resilient"]]

        if valence > 0.05:
            target = 0.7 * healthy_emb + 0.3 * resilient_emb
        elif valence < -0.05:
            target = depressed_emb
        else:
            target = self.profile_state

        impact_strength = (
            abs(valence)
            * (1.0 + self_ref)
            * abs(habituation_factor)
        )
        if valence < 0:
            impact_strength *= 2.5

        shift_vector = (
            self.profile_state
            + impact_strength * (target - self.profile_state)
        )
        return (
            shift_vector,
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
        return self.emotion_state.unsqueeze(0).expand(batch_size, -1)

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
        state = self.emotion_state.detach().cpu()
        return {
            name: state[index].item()
            for index, name in enumerate(EMOTION_NAMES)
        }

    def get_dominant_emotion(self):
        return EMOTION_NAMES[int(self.emotion_state.argmax().item())]

    def get_emotion_trend(self):
        trend = self.emotion_trend.detach().cpu()
        return {
            name: trend[index].item()
            for index, name in enumerate(EMOTION_NAMES)
        }

    def get_internal_valence(self):
        weights = torch.tensor(
            EMOTION_VALENCE,
            dtype=self.emotion_state.dtype,
            device=self.emotion_state.device,
        )
        total = self.emotion_state.sum().clamp_min(1e-8)
        return torch.dot(self.emotion_state, weights).div(total).item()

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

        profile_data = data.get(
            "profile_state", data.get("emotional_state")
        )
        if profile_data is None:
            raise ValueError("State file contains no profile state")
        self.profile_state = torch.tensor(
            profile_data, dtype=torch.float32, device=self.device
        )

        self.initial_profile = data.get("initial_profile", "depressed")
        if self.initial_profile not in PROFILE_IDS:
            self.initial_profile = "depressed"
        self.momentum = data.get("momentum", self.momentum)

        emotion_data = data.get("emotion_state")
        if (
            data.get("state_version", 1) >= STATE_VERSION
            and isinstance(emotion_data, list)
            and len(emotion_data) == NUM_EMOTIONS
        ):
            self.emotion_state = torch.tensor(
                emotion_data, dtype=torch.float32, device=self.device
            ).clamp_(0.0, 1.0)
        else:
            # Version-1 migration: initialize transients at the selected
            # profile baseline while preserving the learned 256-d state.
            self.emotion_state = self._profile_emotion_tensor(
                PROFILE_EMOTION_BASELINES
            )

        trend_data = data.get("emotion_trend")
        if isinstance(trend_data, list) and len(trend_data) == NUM_EMOTIONS:
            self.emotion_trend = torch.tensor(
                trend_data, dtype=torch.float32, device=self.device
            )
        else:
            self.emotion_trend = torch.zeros(
                NUM_EMOTIONS, device=self.device
            )

        self.last_update_timestamp = data.get(
            "last_update_timestamp", time.time()
        )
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
