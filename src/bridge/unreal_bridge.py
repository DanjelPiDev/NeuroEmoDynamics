"""Send the emotional state, chat replies and TTS audio to Unreal Engine.

State updates go out immediately; replies are synthesized on a TTS worker
thread first. A single sender thread keeps message order and never blocks the
caller (the Qt UI thread).

Only `state` messages carry the face state. `speak` messages arrive later
(after TTS) and must not roll the face back to an older state, so they only
carry text, audio and the emotions the voice was coloured with.
"""

import itertools
import json
import logging
import os
import queue
import sys
import tempfile
import threading
import time
from dataclasses import dataclass

from config.emotions import EMOTION_NAMES, PROFILE_NAMES
from bridge.osc import OscSender
from bridge.snapshot import NEURO_NAMES
from bridge.tts import create_tts

log = logging.getLogger(__name__)

PROTOCOL_VERSION = 1
OSC_PREFIX = "/ned"
OSC_TEXT_LIMIT = 6000  # bytes; long replies are only complete over WebSocket

_SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_VOICES_DIR = os.path.join(_SRC_DIR, "checkpoints", "voices")
DEFAULT_AUDIO_DIR = os.path.join(tempfile.gettempdir(), "ned_bridge")


def _parse_endpoint(value, default_host, default_port):
    """'host:port', 'port', '' (default) or 'off' -> (host, port) or None."""
    if value is None or value.strip() == "":
        return default_host, default_port
    value = value.strip()
    if value.lower() in ("off", "none", "0", "false"):
        return None
    if ":" in value:
        host, port = value.rsplit(":", 1)
        return host or default_host, int(port)
    return default_host, int(value)


@dataclass
class BridgeConfig:
    osc: tuple = ("127.0.0.1", 8000)       # Unreal OSC server address, None = off
    websocket: tuple = ("127.0.0.1", 8765)  # local WebSocket server, None = off
    tts_backend: str = "sapi" if sys.platform == "win32" else "none"
    tts_lang: str = "auto"                  # "auto", "de-DE", "en-US", ...
    tts_voice: str = None                   # SAPI voice name, e.g. "Microsoft Hedda Desktop"
    voices_dir: str = DEFAULT_VOICES_DIR    # XTTS reference clips
    audio_dir: str = DEFAULT_AUDIO_DIR
    embed_audio: bool = False               # base64 WAV inside WebSocket messages

    @classmethod
    def from_env(cls):
        env = os.environ.get
        defaults = cls()
        return cls(
            osc=_parse_endpoint(env("NED_BRIDGE_OSC"), *defaults.osc),
            websocket=_parse_endpoint(env("NED_BRIDGE_WS"), *defaults.websocket),
            tts_backend=env("NED_TTS", defaults.tts_backend),
            tts_lang=env("NED_TTS_LANG", defaults.tts_lang),
            tts_voice=env("NED_TTS_VOICE") or None,
            voices_dir=env("NED_TTS_VOICES_DIR", defaults.voices_dir),
            audio_dir=env("NED_BRIDGE_AUDIO_DIR", defaults.audio_dir),
            embed_audio=env("NED_BRIDGE_EMBED_AUDIO", "0").lower() in ("1", "true", "yes"),
        )


class UnrealBridge:
    def __init__(self, config=None, on_message=None):
        self.config = config or BridgeConfig.from_env()
        # callable(dict) for requests sent by Unreal (user_message, set_profile, reset);
        # called on the WebSocket thread.
        self.on_message = on_message
        self._osc = None
        self._ws = None
        self._tts = None
        self._seq = itertools.count(1)
        self._send_queue = queue.Queue()
        self._tts_queue = queue.Queue()
        self._threads = []
        self._last_state = None
        self._last_status = None
        self.running = False

    # ----- lifecycle -----
    def start(self):
        if self.running:
            return
        cfg = self.config
        self._tts = create_tts(
            cfg.tts_backend, cfg.audio_dir, lang=cfg.tts_lang,
            voice=cfg.tts_voice, voices_dir=cfg.voices_dir,
        )
        if cfg.osc is not None:
            self._osc = OscSender(*cfg.osc)
        if cfg.websocket is not None:
            # Imported lazily so OSC-only setups work without the websockets package.
            from bridge.ws_server import WebSocketBroadcaster

            self._ws = WebSocketBroadcaster(*cfg.websocket, on_connect=self._greet, on_message=self._receive)
            try:
                self._ws.start()
            except Exception:
                self._close_transports()
                raise
        if self._osc is None and self._ws is None:
            raise RuntimeError("Both OSC and WebSocket are disabled")

        self.running = True
        self._threads = [
            threading.Thread(target=self._tts_loop, name="ned-tts", daemon=True),
            threading.Thread(target=self._send_loop, name="ned-send", daemon=True),
        ]
        for thread in self._threads:
            thread.start()
        log.info("Unreal bridge started (osc=%s, ws=%s, tts=%s)",
                 cfg.osc, cfg.websocket, self._tts.name)

    def stop(self):
        if not self.running:
            return
        self.running = False
        self._tts_queue.put(None)
        for thread in self._threads:
            thread.join(timeout=5.0)
        self._threads = []
        self._close_transports()

    def _close_transports(self):
        if self._ws is not None:
            self._ws.stop()
            self._ws = None
        if self._osc is not None:
            self._osc.close()
            self._osc = None

    # ----- public API (call from any thread) -----
    def publish_state(self, snapshot, reason="update"):
        if not self.running:
            return
        message = {"type": "state", "seq": next(self._seq), "time": time.time(), "reason": reason}
        message.update(snapshot.to_dict())
        self._last_state = message
        self._send_queue.put((message, snapshot))

    def speak(self, text, snapshot):
        """Synthesize `text` with the voice coloured by `snapshot`, then send it."""
        if not self.running:
            return
        self._tts_queue.put((next(self._seq), text, snapshot))

    def publish_status(self, status, detail=""):
        """Tell Unreal what the backend is doing: loading, ready, thinking, error."""
        if not self.running:
            return
        message = {"type": "status", "seq": next(self._seq), "time": time.time(),
                   "status": status, "detail": detail}
        self._last_status = message
        self._send_queue.put((message, None))

    def flush(self, timeout=30.0):
        """Wait until queued speech is synthesized and every message is sent."""
        deadline = time.monotonic() + timeout
        for q in (self._tts_queue, self._send_queue):
            while q.unfinished_tasks and time.monotonic() < deadline:
                time.sleep(0.02)

    def wait_for_client(self, timeout=10.0):
        deadline = time.monotonic() + timeout
        while self._ws is not None and time.monotonic() < deadline:
            if self._ws.client_count:
                return True
            time.sleep(0.05)
        return False

    @property
    def client_count(self):
        return self._ws.client_count if self._ws is not None else 0

    # ----- internals -----
    def _greet(self, send):
        send({
            "type": "hello",
            "protocol": PROTOCOL_VERSION,
            "emotion_names": list(EMOTION_NAMES),
            "neuro_names": list(NEURO_NAMES),
            "profile_names": [PROFILE_NAMES[i] for i in sorted(PROFILE_NAMES)],
            "accepts": ["user_message", "set_profile", "reset"] if self.on_message else [],
        })
        if self._last_status is not None:
            send(self._last_status)
        if self._last_state is not None:
            send(self._last_state)

    def _receive(self, text):
        try:
            message = json.loads(text)
        except ValueError:
            log.warning("Ignoring non-JSON message from Unreal")
            return
        if not isinstance(message, dict) or "type" not in message:
            return
        if self.on_message is None:
            log.info("Ignoring %s from Unreal (no handler)", message["type"])
            return
        self.on_message(message)

    def _tts_loop(self):
        while True:
            job = self._tts_queue.get()
            try:
                if job is None:
                    self._send_queue.put(None)
                    return
                seq, text, snapshot = job
                audio, error = None, None
                try:
                    audio = self._tts.synthesize(text, snapshot, seq)
                except Exception as exc:
                    error = str(exc)
                    log.warning("TTS failed, sending text without audio: %s", exc)
                message = {
                    "type": "speak",
                    "seq": seq,
                    "time": time.time(),
                    "text": text,
                    "voice_emotions": dict(zip(EMOTION_NAMES, snapshot.emotions)),
                    "audio": audio.to_dict(embed=self.config.embed_audio) if audio else None,
                }
                if error:
                    message["error"] = error
                self._send_queue.put((message, snapshot))
            finally:
                self._tts_queue.task_done()

    def _send_loop(self):
        while True:
            item = self._send_queue.get()
            try:
                if item is None:
                    return
                message, snapshot = item
                if self._osc is not None:
                    self._send_osc(message, snapshot)
                if self._ws is not None:
                    self._ws.broadcast(message)
            except Exception as exc:
                log.warning("Failed to send %s to Unreal: %s", item[0].get("type"), exc)
            finally:
                self._send_queue.task_done()

    def _send_osc(self, message, snapshot):
        osc, p = self._osc, OSC_PREFIX
        if message["type"] == "status":
            osc.send(f"{p}/status", message["status"], message["detail"][:200])
            return
        if message["type"] == "speak":
            audio = message.get("audio") or {}
            osc.send(
                f"{p}/speak", message["seq"], audio.get("path", ""),
                float(audio.get("duration", 0.0)), audio.get("lang", ""),
            )
            text = message["text"].encode("utf-8")[:OSC_TEXT_LIMIT].decode("utf-8", "ignore")
            osc.send(f"{p}/text", message["seq"], text)
            return
        osc.send(f"{p}/emotions", *map(float, snapshot.emotions))
        osc.send(f"{p}/emotion_trend", *map(float, snapshot.emotion_trend))
        osc.send(f"{p}/valence", float(snapshot.valence), float(snapshot.valence_trend))
        if snapshot.neuro is not None:
            osc.send(f"{p}/neuro", *map(float, snapshot.neuro))
        osc.send(f"{p}/mood", snapshot.profile, snapshot.dominant_mood, snapshot.dominant_emotion)
