import os
import sys
import time

from PyQt5.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton, QVBoxLayout, QHBoxLayout,
    QFileDialog, QLineEdit, QComboBox, QMessageBox, QTextEdit, QGroupBox,
    QProgressBar, QSlider, QSplitter, QCheckBox
)
from PyQt5.QtCore import Qt, QThread, QTimer, QSignalBlocker, pyqtSignal

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../")))

from ui.style import set_dark_mode

import torch
import matplotlib
matplotlib.use('Qt5Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
import numpy as np

from models.neuro_emotional_dynamics import NeuroEmoDynamics
from config.emotions import EMOTION_NAMES, NUM_EMOTIONS, PROFILE_IDS
from models.emotional_state_memory import EmotionalStateMemory
from datasets import load_dataset
from data.synthetic_data import generate_synthetic_data
from utils.helper_functions import build_vocab
from utils.perspective_transform import transform_perspective, detect_second_person
from models.ollama_client import OllamaClient
from models.llama_client import LlamaClient, find_llama_checkpoint_dir
from models.state_projector import build_state_vector
from safetensors.torch import load_file

try:
    from bridge import UnrealBridge, EmotionSnapshot, neuro_from_model
except Exception as _bridge_error:  # optional feature, the UI must work without it
    UnrealBridge = None
    _BRIDGE_IMPORT_ERROR = str(_bridge_error)

_UI_DIR = os.path.dirname(os.path.abspath(__file__))
AUTOSAVE_PATH = os.path.join(_UI_DIR, "..", "checkpoints", "states", "autosave.json")
CHECKPOINT_ROOT = os.path.join(_UI_DIR, "..", "checkpoints")


def tokenize(text):
    return text.lower().split()


def encode_text(text, vocab):
    return [vocab.get(token, vocab["<unk>"]) for token in tokenize(text)]


def pad_sequence(seq, max_len, pad_value=0):
    if len(seq) < max_len:
        return seq + [pad_value] * (max_len - len(seq))
    else:
        return seq[:max_len]


vocab = None

device = "cuda" if torch.cuda.is_available() else "cpu"
batch_size = 16
timesteps = 10
input_size = 512
reward_size = 1024
max_text_len = 32

MOOD_COLORS = {
    "depressed": "#8B0000",
    "anxious": "#FF8C00",
    "healthy": "#228B22",
    "impulsive": "#FF4500",
    "resilient": "#4169E1",
}


def load_vocab():
    global vocab
    try:
        ds = load_dataset("dair-ai/emotion", split="train")
        texts = ds["text"]
        vocab = build_vocab(texts, min_freq=2, max_size=30000)
    except Exception as e:
        raise RuntimeError(f"Failed to load dataset and build vocab: {e}")


# ================= Chat Worker (background thread) =================
class ChatWorker(QThread):
    """Run LLM chat in a background thread so the UI doesn't freeze.

    Supports both OllamaClient (text system prompt) and LlamaClient (raw state vector).
    """
    finished = pyqtSignal(str)   # response text
    error = pyqtSignal(str)      # error message

    def __init__(self, client, user_message, history,
                 system_prompt=None, state_vector=None,
                 persona="a friend", user_facts=None, self_facts=None):
        super().__init__()
        self.client = client
        self.user_message = user_message
        self.history = history
        self.system_prompt = system_prompt
        self.state_vector = state_vector
        self.persona = persona
        self.user_facts = user_facts
        self.self_facts = self_facts

    def run(self):
        try:
            if isinstance(self.client, LlamaClient):
                response = self.client.chat(
                    self.user_message, self.state_vector, self.history,
                    persona=self.persona,
                    user_facts=self.user_facts,
                    self_facts=self.self_facts,
                )
            else:
                response = self.client.chat(
                    self.user_message, self.system_prompt, self.history
                )
            self.finished.emit(response)
        except Exception as e:
            self.error.emit(str(e))


class FactExtractorWorker(QThread):
    """Extract user + self facts from conversation in the background."""
    finished = pyqtSignal(list, list)  # (user_facts, self_facts)

    def __init__(self, client, conversation_history, existing_user_facts, existing_self_facts):
        super().__init__()
        self.client = client
        self.conversation_history = conversation_history
        self.existing_user_facts = existing_user_facts
        self.existing_self_facts = existing_self_facts

    def run(self):
        try:
            user_facts, self_facts = self.client.extract_facts(
                self.conversation_history,
                self.existing_user_facts,
                self.existing_self_facts,
            )
            self.finished.emit(user_facts, self_facts)
        except Exception:
            self.finished.emit(self.existing_user_facts or [], self.existing_self_facts or [])


# ================= Main Window =================
class MainWindow(QWidget):
    def __init__(self):
        super(MainWindow, self).__init__()
        self.setWindowTitle("Neuro Emotional Dynamics UI")
        self.resize(1000, 750)

        self.model = None
        self.esm = None
        self.figure_canvas = None
        self.ollama_client = None
        self.llama_client = None
        self._active_client = None  # points to whichever client is in use
        self.conversation_history = []  # [{"role": "user"/"assistant", "content": "..."}]
        self._chat_worker = None  # keep reference to prevent GC
        self._fact_worker = None
        self._message_count_since_extraction = 0
        self.unreal_bridge = None

        main_layout = QVBoxLayout()

        # ===== Top bar: Model loading + Profile selection =====
        top_layout = QHBoxLayout()

        self.load_model_btn = QPushButton("Load Model")
        self.load_model_btn.clicked.connect(self.load_model_file)
        top_layout.addWidget(self.load_model_btn)

        profile_label = QLabel("Base Profile:")
        top_layout.addWidget(profile_label)

        self.profile_combo = QComboBox()
        self.profile_combo.addItems(list(PROFILE_IDS))
        self.profile_combo.currentTextChanged.connect(self.on_profile_changed)
        top_layout.addWidget(self.profile_combo)

        # Momentum slider
        momentum_label = QLabel("Profile momentum:")
        top_layout.addWidget(momentum_label)

        self.momentum_slider = QSlider(Qt.Horizontal)
        self.momentum_slider.setMinimum(50)
        self.momentum_slider.setMaximum(99)
        self.momentum_slider.setValue(85)
        self.momentum_slider.setFixedWidth(120)
        self.momentum_slider.valueChanged.connect(self.on_momentum_changed)
        top_layout.addWidget(self.momentum_slider)

        self.momentum_label = QLabel("0.85")
        self.momentum_label.setFixedWidth(35)
        top_layout.addWidget(self.momentum_label)

        self.reset_btn = QPushButton("Reset State")
        self.reset_btn.clicked.connect(self.reset_emotional_state)
        top_layout.addWidget(self.reset_btn)

        self.save_state_btn = QPushButton("Save State")
        self.save_state_btn.clicked.connect(self.save_state)
        top_layout.addWidget(self.save_state_btn)

        self.load_state_btn = QPushButton("Load State")
        self.load_state_btn.clicked.connect(self.load_state)
        top_layout.addWidget(self.load_state_btn)

        self.clear_memory_btn = QPushButton("Clear Memory")
        self.clear_memory_btn.setToolTip("Wipe long-term message memory (habituation resets)")
        self.clear_memory_btn.clicked.connect(self.clear_message_memory)
        top_layout.addWidget(self.clear_memory_btn)

        main_layout.addLayout(top_layout)

        # ===== Chat Settings =====
        chat_settings_layout = QHBoxLayout()

        self.chat_enabled_cb = QCheckBox("Chat")
        self.chat_enabled_cb.setChecked(True)
        self.chat_enabled_cb.setToolTip("Enable/disable LLM chat responses")
        chat_settings_layout.addWidget(self.chat_enabled_cb)

        chat_settings_layout.addWidget(QLabel("Backend:"))
        self.chat_backend_combo = QComboBox()
        self.chat_backend_combo.addItems(["Llama-LoRA (Vektor)", "Ollama (Text-Prompt)"])
        self.chat_backend_combo.setFixedWidth(180)
        self.chat_backend_combo.setToolTip(
            "Llama-LoRA: Roher Zustandsvektor direkt an Llama3\n"
            "Ollama: Klassischer Text-System-Prompt"
        )
        self.chat_backend_combo.currentIndexChanged.connect(self._on_backend_changed)
        chat_settings_layout.addWidget(self.chat_backend_combo)

        chat_settings_layout.addWidget(QLabel("Model:"))
        self.ollama_model_input = QLineEdit("llama3")
        self.ollama_model_input.setFixedWidth(120)
        self.ollama_model_input.setToolTip("Ollama model name (only used for Ollama backend)")
        self.ollama_model_input.editingFinished.connect(self.on_ollama_model_changed)
        chat_settings_layout.addWidget(self.ollama_model_input)

        chat_settings_layout.addWidget(QLabel("Persona:"))
        self.persona_input = QLineEdit("a friend")
        self.persona_input.setToolTip("Who should the chatbot be? (e.g. 'a therapist', 'a sarcastic teenager')")
        chat_settings_layout.addWidget(self.persona_input)

        self.chat_status_label = QLabel("")
        self.chat_status_label.setFixedWidth(20)
        chat_settings_layout.addWidget(self.chat_status_label)

        self.unreal_cb = QCheckBox("UE5")
        if UnrealBridge is None:
            self.unreal_cb.setEnabled(False)
            self.unreal_cb.setToolTip(f"Unreal bridge unavailable: {_BRIDGE_IMPORT_ERROR}")
        else:
            self.unreal_cb.setToolTip(
                "Send emotions, replies and TTS audio to Unreal Engine (MetaHuman)\n"
                "OSC -> 127.0.0.1:8000, WebSocket server on 127.0.0.1:8765\n"
                "Configure via NED_BRIDGE_OSC, NED_BRIDGE_WS, NED_TTS (see src/bridge/README.md)"
            )
        self.unreal_cb.toggled.connect(self._on_unreal_toggled)
        chat_settings_layout.addWidget(self.unreal_cb)

        main_layout.addLayout(chat_settings_layout)

        # ===== Mood Indicator Panel =====
        mood_group = QGroupBox("Emotional State")
        mood_layout = QVBoxLayout()

        self.dominant_mood_label = QLabel("Regulation Profile: --")
        self.dominant_mood_label.setAlignment(Qt.AlignCenter)
        self.dominant_mood_label.setStyleSheet("font-size: 16px; font-weight: bold;")
        mood_layout.addWidget(self.dominant_mood_label)

        self.valence_label = QLabel("Internal valence: --")
        self.valence_label.setAlignment(Qt.AlignCenter)
        mood_layout.addWidget(self.valence_label)

        # Profile similarity bars
        self.mood_bars = {}
        bars_layout = QHBoxLayout()
        for profile_name in PROFILE_IDS:
            bar_container = QVBoxLayout()
            bar_label = QLabel(profile_name.capitalize())
            bar_label.setAlignment(Qt.AlignCenter)
            bar_label.setStyleSheet("font-size: 10px;")
            bar = QProgressBar()
            bar.setMinimum(0)
            bar.setMaximum(100)
            bar.setValue(0)
            bar.setTextVisible(True)
            bar.setFormat("%v%")
            color = MOOD_COLORS.get(profile_name, "#7a7a7a")
            bar.setStyleSheet(f"QProgressBar::chunk {{ background-color: {color}; }}")
            bar_container.addWidget(bar_label)
            bar_container.addWidget(bar)
            bars_layout.addLayout(bar_container)
            self.mood_bars[profile_name] = bar
        mood_layout.addLayout(bars_layout)
        mood_layout.addWidget(QLabel("Internal emotions (change since the previous turn)"))
        emotion_layout = QHBoxLayout()
        self.emotion_bars = {}
        for emotion in EMOTION_NAMES:
            column = QVBoxLayout()
            label = QLabel(emotion.capitalize())
            label.setAlignment(Qt.AlignCenter)
            column.addWidget(label)
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setValue(0)
            column.addWidget(bar)
            self.emotion_bars[emotion] = bar
            emotion_layout.addLayout(column)
        mood_layout.addLayout(emotion_layout)
        mood_group.setLayout(mood_layout)
        main_layout.addWidget(mood_group)
        self.emotion_timer = QTimer(self)
        self.emotion_timer.timeout.connect(self.update_emotion_display)
        self.emotion_timer.start(2000)

        # ===== Middle: Splitter with Chat + Plot =====
        splitter = QSplitter(Qt.Horizontal)

        # Chat history
        chat_group = QGroupBox("Interaction History")
        chat_layout = QVBoxLayout()
        self.chat_history = QTextEdit()
        self.chat_history.setReadOnly(True)
        chat_layout.addWidget(self.chat_history)
        chat_group.setLayout(chat_layout)
        splitter.addWidget(chat_group)

        # Plot widget
        plot_group = QGroupBox("Membrane Voltage")
        self.plot_layout = QVBoxLayout()
        plot_group.setLayout(self.plot_layout)
        splitter.addWidget(plot_group)

        splitter.setSizes([500, 500])
        main_layout.addWidget(splitter)

        # ===== Bottom: Text input =====
        input_layout = QHBoxLayout()

        self.text_input = QLineEdit()
        self.text_input.setPlaceholderText("Type something... (e.g. 'You look great today')")
        self.text_input.returnPressed.connect(self.run_processing)
        input_layout.addWidget(self.text_input)

        self.run_processing_btn = QPushButton("Send")
        self.run_processing_btn.clicked.connect(self.run_processing)
        input_layout.addWidget(self.run_processing_btn)

        main_layout.addLayout(input_layout)

        # ===== Result label =====
        self.result_label = QLabel("Perceived text emotion: --")
        self.result_label.setAlignment(Qt.AlignCenter)
        main_layout.addWidget(self.result_label)

        self.setLayout(main_layout)

        try:
            load_vocab()
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))

    def on_profile_changed(self, profile_name):
        if self.esm is not None:
            self.esm.reset(profile_name)
            self.model.prev_feedback.zero_()
            self.update_mood_display()
            self.chat_history.append(
                f'<i style="color: #888;">-- Emotional state reset to: {profile_name} --</i>'
            )
            self._unreal_publish("profile")

    def on_momentum_changed(self, value):
        momentum = value / 100.0
        self.momentum_label.setText(f"{momentum:.2f}")
        if self.esm is not None:
            self.esm.momentum = momentum

    def reset_emotional_state(self):
        if self.esm is not None:
            profile = self.profile_combo.currentText()
            self.esm.reset(profile)
            self.model.prev_feedback.zero_()
            self.update_mood_display()
            self.chat_history.append(
                f'<i style="color: #888;">-- Emotional state reset to: {profile} --</i>'
            )
            self._unreal_publish("reset")

    def save_state(self):
        if self.esm is None:
            QMessageBox.warning(self, "Warning", "No emotional state to save!")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Emotional State", "", "JSON files (*.json)"
        )
        if path:
            self.esm.save(path, conversation_history=self.conversation_history)
            QMessageBox.information(self, "Saved", "Emotional state saved.")

    def load_state(self):
        if self.esm is None:
            QMessageBox.warning(self, "Warning", "Please load a model first!")
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Emotional State", "", "JSON files (*.json)"
        )
        if path:
            try:
                self._restore_session(path)
            except (OSError, ValueError, TypeError) as exc:
                QMessageBox.warning(self, "Load State", str(exc))
                return
            self.update_mood_display()
            self.chat_history.append(
                '<i style="color: #888;">-- Emotional state loaded from file --</i>'
            )
            self._unreal_publish("load")

    def _restore_session(self, path):
        history = self.esm.load(path)
        self.conversation_history = history or []
        self.model.prev_feedback.zero_()
        with QSignalBlocker(self.profile_combo), QSignalBlocker(self.momentum_slider):
            self.profile_combo.setCurrentText(self.esm.initial_profile)
            self.momentum_slider.setValue(round(self.esm.momentum * 100))
        self.momentum_label.setText(f"{self.esm.momentum:.2f}")

    def clear_message_memory(self):
        if self.esm is None:
            QMessageBox.warning(self, "Warning", "No emotional state loaded!")
            return
        self.esm.clear_memory()
        self.chat_history.append(
            '<i style="color: #888;">-- Long-term message memory cleared --</i>'
        )

    def _on_backend_changed(self, index):
        """Switch between Llama-LoRA and Ollama backends."""
        self.ollama_model_input.setEnabled(index == 1)  # only for Ollama
        self._update_chat_status()

    def on_ollama_model_changed(self):
        model_name = self.ollama_model_input.text().strip()
        if model_name:
            self.ollama_client = OllamaClient(model=model_name)
            self._update_chat_status()

    def _use_llama_lora(self):
        """Check if we're in Llama-LoRA mode."""
        return self.chat_backend_combo.currentIndex() == 0

    def _update_chat_status(self):
        if self._use_llama_lora():
            if os.path.exists(os.path.join(find_llama_checkpoint_dir(CHECKPOINT_ROOT), "config.json")):
                self.chat_status_label.setText("\u2705")
                self.chat_status_label.setToolTip("Llama-LoRA checkpoint found")
            else:
                self.chat_status_label.setText("\u274c")
                self.chat_status_label.setToolTip(
                    "Llama-LoRA checkpoint not found. Run train_llama_lora.py first."
                )
        else:
            if self.ollama_client and self.ollama_client.is_available():
                self.chat_status_label.setText("\u2705")
                self.chat_status_label.setToolTip(
                    f"Connected to Ollama ({self.ollama_client.model})"
                )
            else:
                self.chat_status_label.setText("\u274c")
                self.chat_status_label.setToolTip(
                    "Ollama not available. Run: ollama serve"
                )

    def _init_chat_client(self):
        """Lazily initialize the active chat client."""
        if self._use_llama_lora():
            if self.llama_client is None:
                self.llama_client = LlamaClient(find_llama_checkpoint_dir(CHECKPOINT_ROOT), device=device)
            self._active_client = self.llama_client
        else:
            if self.ollama_client is None:
                model_name = self.ollama_model_input.text().strip() or "llama3"
                self.ollama_client = OllamaClient(model=model_name)
            self._active_client = self.ollama_client
        self._update_chat_status()

    def _on_chat_response(self, response):
        """Handle successful chat response (called from worker thread)."""
        self.conversation_history.append({
            "role": "assistant", "content": response, "timestamp": time.time()
        })
        # Keep conversation history bounded
        if len(self.conversation_history) > 40:
            self.conversation_history = self.conversation_history[-40:]

        self.chat_history.append(
            f'<b style="color: #4a9fc4;">NED:</b> {response}'
        )
        self.chat_history.append("")  # spacer
        self._set_input_enabled(True)
        self._unreal_speak(response)

        # Extract facts every 5 exchanges (background, non-blocking)
        self._message_count_since_extraction += 1
        if self._message_count_since_extraction >= 5 and self._active_client:
            self._message_count_since_extraction = 0
            existing_user = self.esm.user_facts if self.esm else []
            existing_self = self.esm.self_facts if self.esm else []
            self._fact_worker = FactExtractorWorker(
                self._active_client, list(self.conversation_history),
                existing_user, existing_self,
            )
            self._fact_worker.finished.connect(self._on_facts_extracted)
            self._fact_worker.start()

    def _on_facts_extracted(self, user_facts, self_facts):
        """Store extracted facts in ESM (called from background thread)."""
        if self.esm is not None:
            if user_facts:
                self.esm.user_facts = user_facts
            if self_facts:
                self.esm.self_facts = self_facts

    def _on_chat_error(self, error_msg):
        """Handle chat error (called from worker thread)."""
        self.chat_history.append(
            f'<i style="color: #aa4444;">  [Chat unavailable: {error_msg}]</i>'
        )
        self.chat_history.append("")  # spacer
        self._set_input_enabled(True)

    def _set_input_enabled(self, enabled):
        self.text_input.setEnabled(enabled)
        self.run_processing_btn.setEnabled(enabled)
        if enabled:
            self.text_input.setFocus()

    def update_mood_display(self):
        if self.esm is None:
            return

        summary = self.esm.get_mood_summary()
        for profile_name, bar in self.mood_bars.items():
            pct = int(summary.get(profile_name, 0) * 100)
            bar.setValue(pct)

        dominant = self.esm.get_dominant_mood()
        color = MOOD_COLORS.get(dominant, "#ffffff")
        self.dominant_mood_label.setText(f"Regulation Profile: {self.esm.initial_profile.capitalize()}")
        self.dominant_mood_label.setStyleSheet(
            f"font-size: 16px; font-weight: bold; color: {color};"
        )

        self.update_emotion_display()

    def update_emotion_display(self):
        if self.esm is None:
            return
        summary = self.esm.get_emotion_summary()
        trend = self.esm.get_emotion_trend()
        for emotion, bar in self.emotion_bars.items():
            bar.setValue(round(summary[emotion] * 100))
            bar.setFormat(f"%p% ({trend[emotion] * 100:+.0f} pp)")
        self.valence_label.setText(
            f"Internal valence: {self.esm.get_internal_valence():+.3f}  |  "
            f"Recent text valence: {self.esm.get_valence_trend():+.3f}"
        )

    def load_model_file(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select Model Checkpoint", "checkpoints",
            "SafeTensor files (*.safetensors);;All Files (*)"
        )
        if not file_path:
            return

        try:
            model_instance = NeuroEmoDynamics(vocab, num_classes=NUM_EMOTIONS, batch_size=batch_size).to(device)

            ckpt = load_file(file_path)

            emb_key = "text_encoder.embedding.weight"
            if emb_key in ckpt:
                w_ckpt = ckpt[emb_key]
                w = model_instance.text_encoder.embedding.weight
                if w_ckpt.shape != w.shape:
                    with torch.no_grad():
                        n = min(w.shape[0], w_ckpt.shape[0])
                        d = min(w.shape[1], w_ckpt.shape[1])
                        w[:n, :d].copy_(w_ckpt[:n, :d])
                    del ckpt[emb_key]

            # QLIF runtime buffers (V, spikes, ahp, refrac, etc.) are batch-size-dependent
            # and get resized on first forward pass anyway — skip them during loading
            qlif_runtime_buffers = {
                ".V", ".spikes", ".ahp", ".refrac", ".adaptation_current",
                ".neuromodulator", ".spike_values", ".synaptic_efficiency",
                ".dynamic_spike_probability.adaptation", ".rate_ema",
            }

            model_sd = model_instance.state_dict()
            filtered = {}
            skipped_buffers = []
            for k, v in ckpt.items():
                if k not in model_sd:
                    continue
                if model_sd[k].shape != v.shape:
                    # Check if it's a QLIF runtime buffer (shape mismatch is expected)
                    if any(k.endswith(buf) for buf in qlif_runtime_buffers):
                        skipped_buffers.append(k)
                        continue
                filtered[k] = v

            missing_after_filter = [k for k in model_sd.keys()
                                    if k not in filtered and k not in skipped_buffers]
            unexpected = [k for k in ckpt.keys() if k not in model_sd]

            model_instance.load_state_dict(filtered, strict=False)

            if hasattr(model_instance, "prev_feedback"):
                model_instance.prev_feedback = torch.zeros(batch_size, 512, device=device)

            model_instance.eval()
            self.model = model_instance

            # Initialize Emotional State Memory
            initial_profile = self.profile_combo.currentText()
            momentum = self.momentum_slider.value() / 100.0
            self.esm = EmotionalStateMemory(
                model=self.model,
                initial_profile=initial_profile,
                momentum=momentum,
                device=device,
            )
            self.update_mood_display()

            # Auto-load saved state if available
            if os.path.isfile(AUTOSAVE_PATH):
                try:
                    self._restore_session(AUTOSAVE_PATH)
                    self.update_mood_display()
                    self.chat_history.append(
                        '<i style="color: #888;">-- Autosave restored --</i>'
                    )
                except Exception as e:
                    self.chat_history.append(
                        f'<i style="color: #aa4444;">-- Failed to load autosave: {e} --</i>'
                    )
            self._unreal_publish("model_loaded")

            msg = []
            if unexpected:
                msg.append(f"Unexpected: {len(unexpected)}")
            if missing_after_filter:
                msg.append(f"Missing: {len(missing_after_filter)}")
            info = " ( " + ", ".join(msg) + " )" if msg else ""
            QMessageBox.information(self, "Success", f"Model loaded successfully{info}!")

        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load model: {e}")

    def run_processing(self):
        if self.model is None:
            QMessageBox.warning(self, "Warning", "Please load a model first!")
            return

        input_text = self.text_input.text().strip()
        if not input_text:
            QMessageBox.warning(self, "Warning", "Please enter some text!")
            return

        selected_profile = self.profile_combo.currentText()

        try:
            # Perspective transformation: "Du siehst gut aus" → "ich sehe gut aus"
            is_second_person = detect_second_person(input_text)
            transformed_text, was_transformed = transform_perspective(input_text)
            model_text = transformed_text if was_transformed else input_text

            # Log to chat
            self.chat_history.append(f'<b style="color: #cc8427;">You:</b> {input_text}')
            if was_transformed:
                self.chat_history.append(
                    f'<i style="color: #6a9fb5;">  [Internalized: "{transformed_text}"]</i>'
                )

            # Generate sensory context from the current regulation profile.
            sensory_profile = self.esm.get_dominant_mood() if self.esm else selected_profile
            sensory_input, reward_signal = generate_synthetic_data(
                sensory_profile, timesteps, batch_size, input_size, reward_size, device=device
            )

            # The internal state from the previous turn conditions this pass.
            profile_vec = self.esm.get_profile_vec(batch_size).to(device) if self.esm else None
            emotion_delta = self.esm.get_emotion_delta(batch_size) if self.esm else None
            profile_ids = torch.full((batch_size,), PROFILE_IDS[selected_profile],
                                     dtype=torch.long, device=device)

            # Encode the (possibly transformed) text
            encoded = encode_text(model_text, vocab)
            encoded = pad_sequence(encoded, max_text_len, pad_value=vocab["<pad>"])
            text_input_tensor = torch.tensor([encoded] * batch_size, dtype=torch.long, device=device)

            with torch.no_grad():
                # Get text embedding for habituation matching (same call the model makes internally)
                text_embedding = self.model.text_encoder(text_input_tensor).mean(dim=0)  # (1024,)

                _, voltages, _, aux_logits, serotonin, dopamine, norepinephrine, self_ref_score = self.model(
                    sensory_input, reward_signal, text_input_tensor, profile_ids, profile_vec=profile_vec,
                    emotion_delta=emotion_delta,
                )

            probs = torch.softmax(aux_logits.float().mean(dim=0), dim=0)
            perceived_emotion = EMOTION_NAMES[probs.argmax().item()]
            prob_str = ", ".join(
                f"{emotion}: {prob:.1%}" for emotion, prob in zip(EMOTION_NAMES, probs.tolist())
            )

            self.result_label.setStyleSheet("QLabel { color: #cc8427; font-weight: bold; }")
            self.result_label.setText(f"Perceived: {perceived_emotion}  |  {prob_str}")

            # Shift the internal state using the text-only emotion evidence.
            if self.esm is not None:
                shift_vector, valence, self_ref, hab_factor, hab_count = self.esm.compute_emotional_impact(
                    aux_logits, (serotonin, dopamine, norepinephrine), self_ref_score,
                    text_embedding=text_embedding
                )
                self.esm.update(shift_vector, text=input_text, valence=valence)
                self.update_mood_display()
                self._unreal_publish("input")

                # Log emotional response with habituation info
                mood = self.esm.get_dominant_mood()
                color = MOOD_COLORS.get(mood, "#ffffff")
                hab_label = (
                    f"fresh" if hab_count <= 1 else
                    f"x{hab_count} ({hab_factor:+.1f})"
                )
                self.chat_history.append(
                    f'<span style="color: {color};">  Perceived: {perceived_emotion} '
                    f'| Valence: {valence:+.3f} | Self-ref: {self_ref:.2f} '
                    f'| Habit: {hab_label} '
                    f'| Internal: {self.esm.get_dominant_emotion()}</span>'
                )

            # ===== Ollama Chat Response =====
            self.conversation_history.append({
                "role": "user", "content": input_text, "timestamp": time.time()
            })
            if len(self.conversation_history) > 40:
                self.conversation_history = self.conversation_history[-40:]

            chat_on = self.chat_enabled_cb.isChecked()
            if chat_on and self.esm is not None:
                self._init_chat_client()
                persona = self.persona_input.text().strip() or "a friend"
                self._set_input_enabled(False)

                if self._use_llama_lora():
                    # Use one post-update state for the emotion and gate features.
                    with torch.no_grad():
                        serotonin, dopamine, norepinephrine = self.model.neuromodulate(
                            self.esm.get_profile_vec(), self.esm.get_emotion_delta()
                        )
                    state_vec = build_state_vector(
                        emotional_state=self.esm.profile_state,
                        serotonin=serotonin,
                        dopamine=dopamine,
                        norepinephrine=norepinephrine,
                        emotion_probs=probs,
                        valence=valence,
                        habituation_factor=hab_factor,
                        emotion_state=self.esm.get_emotion_vec(),
                        emotion_trend=self.esm.emotion_trend,
                    ).squeeze(0)

                    self._chat_worker = ChatWorker(
                        self._active_client, input_text,
                        self.conversation_history[:-1],
                        state_vector=state_vec,
                        persona=persona,
                        user_facts=self.esm.user_facts,
                        self_facts=self.esm.self_facts,
                    )
                else:
                    # Fallback: classic Ollama text prompt
                    mood_summary = self.esm.get_mood_summary()
                    system_prompt = self.ollama_client.build_system_prompt(
                        mood_summary=mood_summary,
                        dominant_mood=self.esm.initial_profile,
                        valence=valence,
                        emotion=perceived_emotion,
                        habituation_factor=hab_factor,
                        habituation_count=hab_count,
                        valence_trend=self.esm.get_valence_trend(),
                        persona=persona,
                        user_facts=self.esm.user_facts,
                        self_facts=self.esm.self_facts,
                        conversation_history=self.conversation_history,
                        internal_emotions=self.esm.get_emotion_summary(),
                        internal_valence=self.esm.get_internal_valence(),
                    )
                    self._chat_worker = ChatWorker(
                        self._active_client, input_text,
                        self.conversation_history[:-1],
                        system_prompt=system_prompt,
                    )

                self._chat_worker.finished.connect(self._on_chat_response)
                self._chat_worker.error.connect(self._on_chat_error)
                self._chat_worker.start()
            else:
                self.chat_history.append("")  # spacer

            # Plot membrane voltage
            avg_voltage = voltages[:, 0, :].mean(dim=1).cpu().numpy()
            time_steps_arr = np.arange(len(avg_voltage))
            fig, ax = plt.subplots(figsize=(5, 3))
            ax.plot(time_steps_arr, avg_voltage, label="Average Voltage", color="#cc8427")
            ax.set_title("Average Membrane Voltage Over Time")
            ax.set_xlabel("Time Step")
            ax.set_ylabel("Voltage")
            ax.legend()
            fig.tight_layout()
            self.update_plot(fig)

            # Clear input for next message
            self.text_input.clear()
            self.text_input.setFocus()

        except Exception as e:
            QMessageBox.critical(self, "Error", f"An error occurred during processing: {e}")

    # ===== Unreal Engine bridge (optional) =====
    def _on_unreal_toggled(self, checked):
        if not checked:
            self._stop_unreal_bridge()
            return
        try:
            self.unreal_bridge = UnrealBridge()
            self.unreal_bridge.start()
        except Exception as e:
            self.unreal_bridge = None
            self.unreal_cb.blockSignals(True)
            self.unreal_cb.setChecked(False)
            self.unreal_cb.blockSignals(False)
            self.chat_history.append(
                f'<i style="color: #aa4444;">-- UE5 bridge failed to start: {e} --</i>'
            )
            return
        cfg = self.unreal_bridge.config
        self.chat_history.append(
            f'<i style="color: #888;">-- UE5 bridge on (OSC: {cfg.osc}, '
            f'WebSocket: {cfg.websocket}, TTS: {cfg.tts_backend}) --</i>'
        )
        self._unreal_publish("connect")

    def _stop_unreal_bridge(self):
        if self.unreal_bridge is not None:
            try:
                self.unreal_bridge.stop()
            except Exception:
                pass
            self.unreal_bridge = None

    def _unreal_snapshot(self):
        neuro = neuro_from_model(self.model, self.esm.profile_state, self.esm.get_emotion_delta())
        return EmotionSnapshot.from_esm(self.esm, neuro=neuro)

    def _unreal_publish(self, reason):
        """Send the current state to Unreal. Bridge errors never reach the UI flow."""
        if self.unreal_bridge is None or self.esm is None:
            return
        try:
            self.unreal_bridge.publish_state(self._unreal_snapshot(), reason=reason)
        except Exception as e:
            self.chat_history.append(
                f'<i style="color: #aa4444;">  [UE5 bridge: {e}]</i>'
            )

    def _unreal_speak(self, text):
        if self.unreal_bridge is None or self.esm is None:
            return
        try:
            self.unreal_bridge.speak(text, self._unreal_snapshot())
        except Exception as e:
            self.chat_history.append(
                f'<i style="color: #aa4444;">  [UE5 bridge: {e}]</i>'
            )

    def closeEvent(self, event):
        """Auto-save emotional state + conversation on window close."""
        self._stop_unreal_bridge()
        if self.esm is not None:
            try:
                # Final fact extraction (synchronous, blocking — OK on close)
                if self._active_client and self.conversation_history:
                    try:
                        user_facts, self_facts = self._active_client.extract_facts(
                            self.conversation_history,
                            self.esm.user_facts,
                            self.esm.self_facts,
                        )
                        if user_facts:
                            self.esm.user_facts = user_facts
                        if self_facts:
                            self.esm.self_facts = self_facts
                    except Exception:
                        pass
                os.makedirs(os.path.dirname(AUTOSAVE_PATH), exist_ok=True)
                self.esm.save(AUTOSAVE_PATH, conversation_history=self.conversation_history)
            except Exception:
                pass  # don't block closing on save failure
        super().closeEvent(event)

    def update_plot(self, fig):
        if self.figure_canvas is not None:
            self.plot_layout.removeWidget(self.figure_canvas)
            self.figure_canvas.setParent(None)

        self.figure_canvas = FigureCanvas(fig)
        self.plot_layout.addWidget(self.figure_canvas)
        self.figure_canvas.draw()


if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = MainWindow()

    set_dark_mode(app)

    window.show()
    sys.exit(app.exec_())
