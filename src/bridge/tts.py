"""Text-to-speech backends that colour the voice with the current emotions."""

import base64
import os
import re
import subprocess
import sys
import time
import wave
from dataclasses import dataclass
from xml.sax.saxutils import escape

from config.emotions import EMOTION_NAMES

# Prosody offsets at full intensity: (rate %, pitch %, volume delta).
EMOTION_PROSODY = {
    "sadness": (-25, -10, -25),
    "joy": (10, 10, 5),
    "love": (-8, 4, -10),
    "anger": (12, -4, 15),
    "fear": (18, 12, -10),
    "surprise": (8, 15, 5),
}
BASE_VOLUME = 85

_GERMAN_HINTS = {
    "ich", "du", "der", "die", "das", "und", "nicht", "ist", "ein", "eine", "mit",
    "auf", "ja", "nein", "wie", "was", "dich", "mir", "dir", "sehr", "auch", "es",
}
_ENGLISH_HINTS = {
    "i", "you", "the", "and", "not", "is", "a", "an", "with", "on", "yes", "no",
    "how", "what", "me", "my", "very", "too", "it", "are", "to", "of",
}


def detect_language(text):
    words = re.findall(r"[a-zäöüß']+", text.lower())
    german = sum(word in _GERMAN_HINTS for word in words)
    english = sum(word in _ENGLISH_HINTS for word in words)
    if any(ch in text for ch in "äöüÄÖÜß"):
        german += 2
    return "de-DE" if german > english else "en-US"


def clean_for_speech(text):
    """Drop roleplay actions (*smiles*), markdown and emoji the TTS would read out."""
    text = re.sub(r"\*[^*\n]{0,80}\*", " ", text)
    text = re.sub(r"[*_#`~]", "", text)
    text = "".join(ch for ch in text if ord(ch) <= 0xFFFF)
    return re.sub(r"\s+", " ", text).strip()


def emotion_prosody(snapshot):
    rate = pitch = volume = 0.0
    for name, intensity in zip(EMOTION_NAMES, snapshot.emotions):
        d_rate, d_pitch, d_volume = EMOTION_PROSODY[name]
        rate += intensity * d_rate
        pitch += intensity * d_pitch
        volume += intensity * d_volume
    return (
        int(max(-40, min(40, rate))),
        int(max(-20, min(20, pitch))),
        int(max(40, min(100, BASE_VOLUME + volume))),
    )


@dataclass(frozen=True)
class SpeechAudio:
    path: str
    sample_rate: int
    channels: int
    duration: float
    lang: str
    backend: str

    def to_dict(self, embed=False):
        data = {
            "path": self.path.replace("\\", "/"),
            "format": "wav",
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "duration": round(self.duration, 3),
            "lang": self.lang,
            "backend": self.backend,
        }
        if embed:
            with open(self.path, "rb") as file:
                data["data_b64"] = base64.b64encode(file.read()).decode("ascii")
        return data


def _read_wav_info(path, lang, backend):
    with wave.open(path, "rb") as wav:
        frames, rate, channels = wav.getnframes(), wav.getframerate(), wav.getnchannels()
    return SpeechAudio(path, rate, channels, frames / float(rate), lang, backend)


class _FileBackend:
    name = "base"

    def __init__(self, out_dir, lang="auto", keep_files=20):
        self.out_dir = os.path.abspath(out_dir)
        self.lang = lang
        self.keep_files = keep_files
        os.makedirs(self.out_dir, exist_ok=True)

    def _resolve_lang(self, text):
        return detect_language(text) if self.lang == "auto" else self.lang

    def _new_path(self, seq):
        return os.path.join(self.out_dir, f"ned_{seq:05d}_{int(time.time() * 1000)}.wav")

    def _cleanup(self):
        files = sorted(
            (f for f in os.listdir(self.out_dir) if f.startswith("ned_") and f.endswith(".wav")),
            key=lambda f: os.path.getmtime(os.path.join(self.out_dir, f)),
        )
        for name in files[:-self.keep_files]:
            try:
                os.remove(os.path.join(self.out_dir, name))
            except OSError:
                pass  # Unreal may still have the file open

    def synthesize(self, text, snapshot, seq):
        raise NotImplementedError


class NullTTS:
    """No audio: Unreal only receives text and emotions."""
    name = "none"

    def synthesize(self, text, snapshot, seq):
        return None


class SapiTTS(_FileBackend):
    """Windows SAPI voices via System.Speech; emotions map to SSML prosody.

    Needs no Python packages. German needs a de-DE voice (e.g. "Microsoft Hedda").
    """
    name = "sapi"

    def __init__(self, out_dir, lang="auto", voice=None, keep_files=20):
        if sys.platform != "win32":
            raise RuntimeError("SAPI TTS is only available on Windows")
        super().__init__(out_dir, lang, keep_files)
        self.voice = voice

    def _ssml(self, text, lang, snapshot):
        rate, pitch, volume = emotion_prosody(snapshot)
        body = (
            f'<prosody rate="{rate:+d}%" pitch="{pitch:+d}%" volume="{volume}">'
            f"{escape(text)}</prosody>"
        )
        if self.voice:
            body = f'<voice name="{escape(self.voice)}">{body}</voice>'
        return (
            '<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" '
            f'xml:lang="{lang}">{body}</speak>'
        )

    def synthesize(self, text, snapshot, seq):
        text = clean_for_speech(text)
        if not text:
            return None
        lang = self._resolve_lang(text)
        wav_path = self._new_path(seq)
        ssml_path = wav_path[:-4] + ".ssml"
        with open(ssml_path, "w", encoding="utf-8") as file:
            file.write(self._ssml(text, lang, snapshot))

        def quote(path):
            return path.replace("'", "''")

        script = (
            "Add-Type -AssemblyName System.Speech;"
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer;"
            f"$s.SetOutputToWaveFile('{quote(wav_path)}');"
            f"$s.SpeakSsml([IO.File]::ReadAllText('{quote(ssml_path)}'));"
            "$s.Dispose()"
        )
        encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
        try:
            result = subprocess.run(
                ["powershell.exe", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
                capture_output=True,
                timeout=120,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        finally:
            try:
                os.remove(ssml_path)
            except OSError:
                pass
        if result.returncode != 0 or not os.path.isfile(wav_path):
            error = result.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"SAPI synthesis failed: {error[:300]}")

        self._cleanup()
        return _read_wav_info(wav_path, lang, self.name)


class XttsTTS(_FileBackend):
    """Coqui XTTS-v2 voice cloning with one reference clip per emotion.

    `voices_dir` holds `neutral.wav` plus optional `<emotion>.wav` clips of the
    same speaker (6-15 s each). Requires `pip install coqui-tts`; the model is
    downloaded and loaded on the first synthesis, not at startup.
    """
    name = "xtts"
    MODEL = "tts_models/multilingual/multi-dataset/xtts_v2"
    # How far above its resting level an emotion must be to switch reference clip.
    EMOTION_SWITCH_DELTA = 0.15

    def __init__(self, out_dir, voices_dir, lang="auto", device=None, keep_files=20):
        super().__init__(out_dir, lang, keep_files)
        self.voices_dir = os.path.abspath(voices_dir)
        if not os.path.isfile(os.path.join(self.voices_dir, "neutral.wav")):
            raise FileNotFoundError(f"XTTS needs {os.path.join(self.voices_dir, 'neutral.wav')}")
        self.device = device
        self._model = None

    def _load(self):
        if self._model is None:
            import torch
            from TTS.api import TTS

            device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            self._model = TTS(self.MODEL).to(device)
        return self._model

    def _reference_clip(self, snapshot):
        elevated = [
            (intensity - rest, name)
            for name, intensity, rest in zip(EMOTION_NAMES, snapshot.emotions, snapshot.baseline)
        ]
        delta, name = max(elevated)
        candidate = os.path.join(self.voices_dir, f"{name}.wav")
        if delta >= self.EMOTION_SWITCH_DELTA and os.path.isfile(candidate):
            return candidate
        return os.path.join(self.voices_dir, "neutral.wav")

    def synthesize(self, text, snapshot, seq):
        text = clean_for_speech(text)
        if not text:
            return None
        lang = self._resolve_lang(text)
        wav_path = self._new_path(seq)
        self._load().tts_to_file(
            text=text,
            speaker_wav=self._reference_clip(snapshot),
            language=lang.split("-")[0],
            file_path=wav_path,
        )
        self._cleanup()
        return _read_wav_info(wav_path, lang, self.name)


def create_tts(backend, out_dir, lang="auto", voice=None, voices_dir=None):
    backend = (backend or "none").lower()
    if backend == "none":
        return NullTTS()
    if backend == "sapi":
        return SapiTTS(out_dir, lang=lang, voice=voice)
    if backend == "xtts":
        return XttsTTS(out_dir, voices_dir or os.path.join(out_dir, "voices"), lang=lang)
    raise ValueError(f"Unknown TTS backend: {backend}")
