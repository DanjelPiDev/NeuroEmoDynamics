"""Headless NeuroEmoDynamics session: model, emotional state and chat, without Qt.

Mirrors the processing in `ui/ned_ui.py` so other front ends (the Unreal
bridge server) can run the same pipeline.
"""

import os
import time

import torch
from datasets import load_dataset
from safetensors.torch import load_file

from config.emotions import EMOTION_NAMES, PROFILE_IDS
from data.synthetic_data import generate_synthetic_data
from models.emotional_state_memory import EmotionalStateMemory
from models.llama_client import LlamaClient, find_llama_checkpoint_dir
from models.neuro_emotional_dynamics import NeuroEmoDynamics
from models.ollama_client import OllamaClient
from models.state_projector import build_state_vector
from utils.helper_functions import build_vocab, encode_text, pad_sequence
from utils.perspective_transform import transform_perspective

_SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CHECKPOINT = os.path.join(_SRC_DIR, "checkpoints", "neuro_emo_dynamics_v10q1.safetensors")
DEFAULT_STATE_PATH = os.path.join(_SRC_DIR, "checkpoints", "states", "autosave.json")
CHECKPOINT_ROOT = os.path.join(_SRC_DIR, "checkpoints")

# Same settings as the PyQt UI.
BATCH_SIZE = 16
TIMESTEPS = 10
INPUT_SIZE = 512
REWARD_SIZE = 1024
MAX_TEXT_LEN = 32
MAX_HISTORY = 40
FACT_EXTRACTION_INTERVAL = 5

# QLIF runtime buffers depend on the batch size and are rebuilt on the first forward pass.
QLIF_RUNTIME_BUFFERS = (
    ".V", ".spikes", ".ahp", ".refrac", ".adaptation_current",
    ".neuromodulator", ".spike_values", ".synaptic_efficiency",
    ".dynamic_spike_probability.adaptation", ".rate_ema",
)


class NEDSession:
    def __init__(self, checkpoint=DEFAULT_CHECKPOINT, profile="healthy", state_path=DEFAULT_STATE_PATH,
                 load_state=True, backend="llama", ollama_model="llama3", persona="a friend", device=None):
        if profile not in PROFILE_IDS:
            raise ValueError(f"Unknown profile: {profile}")
        self.checkpoint = checkpoint
        self.profile = profile
        self.state_path = state_path
        self.load_state = load_state
        self.backend = backend
        self.ollama_model = ollama_model
        self.persona = persona
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.vocab = None
        self.model = None
        self.esm = None
        self.client = None
        self.conversation_history = []
        self._replies_since_extraction = 0

    # ----- loading -----
    def load(self):
        texts = load_dataset("dair-ai/emotion", split="train")["text"]
        self.vocab = build_vocab(texts, min_freq=2, max_size=30000)
        self.model = self._load_model()
        self.esm = EmotionalStateMemory(self.model, initial_profile=self.profile, device=self.device)
        if self.load_state and os.path.isfile(self.state_path):
            history = self.esm.load(self.state_path)
            if history:
                self.conversation_history = history
            self.profile = self.esm.initial_profile

    def _load_model(self):
        model = NeuroEmoDynamics(self.vocab, num_classes=len(EMOTION_NAMES), batch_size=BATCH_SIZE).to(self.device)
        ckpt = load_file(self.checkpoint)

        emb_key = "text_encoder.embedding.weight"
        if emb_key in ckpt and ckpt[emb_key].shape != model.text_encoder.embedding.weight.shape:
            weight = model.text_encoder.embedding.weight
            rows = min(weight.shape[0], ckpt[emb_key].shape[0])
            cols = min(weight.shape[1], ckpt[emb_key].shape[1])
            with torch.no_grad():
                weight[:rows, :cols].copy_(ckpt[emb_key][:rows, :cols])
            del ckpt[emb_key]

        model_sd = model.state_dict()
        filtered = {
            key: value for key, value in ckpt.items()
            if key in model_sd and (model_sd[key].shape == value.shape
                                    or not key.endswith(QLIF_RUNTIME_BUFFERS))
        }
        model.load_state_dict(filtered, strict=False)
        if hasattr(model, "prev_feedback"):
            model.prev_feedback = torch.zeros(BATCH_SIZE, 512, device=self.device)
        model.eval()
        return model

    def load_chat_client(self):
        """Create (and for Llama-LoRA, load) the chat backend; slow on first call."""
        if self.client is None:
            if self.backend == "llama":
                self.client = LlamaClient(find_llama_checkpoint_dir(CHECKPOINT_ROOT), device=self.device)
                self.client.load()
            else:
                self.client = OllamaClient(model=self.ollama_model)
        return self.client

    # ----- interaction -----
    def process(self, text):
        """Run NED on a user message and commit the emotional state update."""
        transformed, was_transformed = transform_perspective(text)
        model_text = transformed if was_transformed else text

        # Sensory context follows the current mood, as in the UI.
        sensory_input, reward_signal = generate_synthetic_data(
            self.esm.get_dominant_mood(), TIMESTEPS, BATCH_SIZE, INPUT_SIZE, REWARD_SIZE, device=self.device
        )
        profile_vec = self.esm.get_profile_vec(BATCH_SIZE).to(self.device)
        profile_ids = torch.full((BATCH_SIZE,), PROFILE_IDS[self.profile], dtype=torch.long, device=self.device)
        encoded = pad_sequence(encode_text(model_text, self.vocab), MAX_TEXT_LEN, pad_value=self.vocab["<pad>"])
        text_tensor = torch.tensor([encoded] * BATCH_SIZE, dtype=torch.long, device=self.device)

        with torch.no_grad():
            text_embedding = self.model.text_encoder(text_tensor).mean(dim=0)
            _, _, _, aux_logits, serotonin, dopamine, norepinephrine, self_ref_score = self.model(
                sensory_input, reward_signal, text_tensor, profile_ids, profile_vec=profile_vec,
                emotion_delta=self.esm.get_emotion_delta(BATCH_SIZE),
            )

        probs = torch.softmax(aux_logits.float().mean(dim=0), dim=0)
        predicted = [EMOTION_NAMES[probs.argmax().item()]]
        shift_vector, valence, self_ref, hab_factor, hab_count = self.esm.compute_emotional_impact(
            aux_logits, (serotonin, dopamine, norepinephrine), self_ref_score, text_embedding=text_embedding
        )
        self.esm.update(shift_vector, text=text, valence=valence)
        with torch.no_grad():
            neuro = self.model.neuromodulate(self.esm.get_profile_vec(), self.esm.get_emotion_delta())
        self._append_history("user", text)

        return {
            "text": text,
            "transformed": transformed if was_transformed else None,
            "predicted": predicted,
            "probs": probs,
            "valence": valence,
            "self_ref": self_ref,
            "habituation_factor": hab_factor,
            "habituation_count": hab_count,
            "neuro": neuro,
        }

    def reply(self, processed):
        """Generate the chat reply for a processed message (blocking)."""
        client = self.load_chat_client()
        history = self.conversation_history[:-1]
        if isinstance(client, LlamaClient):
            serotonin, dopamine, norepinephrine = processed["neuro"]
            state_vec = build_state_vector(
                emotional_state=self.esm.profile_state,
                serotonin=serotonin,
                dopamine=dopamine,
                norepinephrine=norepinephrine,
                emotion_probs=processed["probs"],
                valence=processed["valence"],
                habituation_factor=processed["habituation_factor"],
                emotion_state=self.esm.get_emotion_vec(),
                emotion_trend=self.esm.emotion_trend,
            ).squeeze(0)
            response = client.chat(
                processed["text"], state_vec, history, persona=self.persona,
                user_facts=self.esm.user_facts, self_facts=self.esm.self_facts,
            )
        else:
            system_prompt = client.build_system_prompt(
                mood_summary=self.esm.get_mood_summary(),
                dominant_mood=self.esm.initial_profile,
                valence=processed["valence"],
                emotion=", ".join(processed["predicted"]),
                habituation_factor=processed["habituation_factor"],
                habituation_count=processed["habituation_count"],
                valence_trend=self.esm.get_valence_trend(),
                persona=self.persona,
                user_facts=self.esm.user_facts,
                self_facts=self.esm.self_facts,
                conversation_history=self.conversation_history,
                internal_emotions=self.esm.get_emotion_summary(),
                internal_valence=self.esm.get_internal_valence(),
            )
            response = client.chat(processed["text"], system_prompt, history)

        self._append_history("assistant", response)
        self._replies_since_extraction += 1
        if self._replies_since_extraction >= FACT_EXTRACTION_INTERVAL:
            self._replies_since_extraction = 0
            self.extract_facts()
        return response

    def extract_facts(self):
        if self.client is None or not self.conversation_history:
            return
        try:
            user_facts, self_facts = self.client.extract_facts(
                self.conversation_history, self.esm.user_facts, self.esm.self_facts
            )
        except Exception:
            return  # facts are a nice-to-have; never fail a conversation over them
        if user_facts:
            self.esm.user_facts = user_facts
        if self_facts:
            self.esm.self_facts = self_facts

    def reset(self, profile=None):
        profile = profile or self.profile
        if profile not in PROFILE_IDS:
            raise ValueError(f"Unknown profile: {profile}")
        self.profile = profile
        self.esm.reset(profile)
        self.model.prev_feedback.zero_()

    def save(self):
        os.makedirs(os.path.dirname(self.state_path), exist_ok=True)
        self.esm.save(self.state_path, conversation_history=self.conversation_history)

    def _append_history(self, role, content):
        self.conversation_history.append({"role": role, "content": content, "timestamp": time.time()})
        if len(self.conversation_history) > MAX_HISTORY:
            self.conversation_history = self.conversation_history[-MAX_HISTORY:]
