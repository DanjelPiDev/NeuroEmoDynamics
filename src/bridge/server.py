"""Headless NeuroEmoDynamics backend for Unreal, so the whole chat can run in-game.

    cd src
    python -m bridge.server                                  # Llama-LoRA, continues autosave.json
    python -m bridge.server --backend ollama --ollama-model llama3
    python -m bridge.server --fresh --profile depressed      # ignore the saved state

Unreal sends {"type": "user_message", "text": ...}, {"type": "set_profile", "profile": ...}
and {"type": "reset"}; the server answers with status, state and speak messages.
Replaces the PyQt UI for in-game use; do not run both (they share port 8765).
"""

import argparse
import logging
import queue

from config.emotions import PROFILE_IDS
from bridge import BridgeConfig, EmotionSnapshot, UnrealBridge, neuro_from_model
from models.ned_session import DEFAULT_CHECKPOINT, DEFAULT_STATE_PATH, NEDSession

log = logging.getLogger("bridge.server")


class NEDServer:
    def __init__(self, session, bridge_config=None):
        self.session = session
        self.requests = queue.Queue()
        self.bridge = UnrealBridge(bridge_config, on_message=self.requests.put)
        self._loaded = False

    def snapshot(self):
        esm = self.session.esm
        neuro = neuro_from_model(self.session.model, esm.profile_state, esm.get_emotion_delta())
        return EmotionSnapshot.from_esm(esm, neuro=neuro)

    def run(self, preload_chat=True):
        # Start the bridge first so Unreal can show the loading progress.
        self.bridge.start()
        try:
            self.bridge.publish_status("loading", "NED model")
            self.session.load()
            self._loaded = True
            self.bridge.publish_state(self.snapshot(), reason="connect")
            if preload_chat:
                self.bridge.publish_status("loading", "language model")
                self.session.load_chat_client()
            self.bridge.publish_status("ready")
            log.info("Ready (profile %s). Waiting for Unreal; Ctrl+C quits.", self.session.profile)

            while True:
                try:
                    request = self.requests.get(timeout=0.5)  # timeout keeps Ctrl+C responsive on Windows
                except queue.Empty:
                    continue
                self.handle(request)
        except KeyboardInterrupt:
            log.info("Stopping")
        finally:
            if self._loaded:
                self.session.save()
            self.bridge.stop()

    def handle(self, request):
        kind = request.get("type")
        try:
            if kind == "user_message":
                self._chat(str(request.get("text", "")).strip())
            elif kind in ("set_profile", "reset"):
                profile = request.get("profile") if kind == "set_profile" else None
                if profile is not None and profile not in PROFILE_IDS:
                    raise ValueError(f"Unknown profile: {profile}")
                self.session.reset(profile)
                log.info("State reset to %s", self.session.profile)
                self.bridge.publish_state(self.snapshot(), reason="profile" if profile else "reset")
                self.bridge.publish_status("ready")
            else:
                log.info("Ignoring request %r", kind)
        except Exception as exc:
            log.exception("Request %r failed", kind)
            self.bridge.publish_status("error", str(exc))

    def _chat(self, text):
        if not text:
            return
        log.info("User: %s", text)
        self.bridge.publish_status("thinking")
        processed = self.session.process(text)
        self.bridge.publish_state(self.snapshot(), reason="input")
        log.info("Emotion: %s | valence %+.2f | mood %s", ", ".join(processed["predicted"]),
                 processed["valence"], self.session.esm.get_dominant_mood())

        reply = self.session.reply(processed)
        log.info("NED: %s", reply)
        self.bridge.speak(reply, self.snapshot())
        self.bridge.publish_status("ready")
        self.session.save()  # a crash or closed console should not lose the conversation


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backend", choices=("llama", "ollama"), default="llama")
    parser.add_argument("--ollama-model", default="llama3")
    parser.add_argument("--persona", default="a friend")
    parser.add_argument("--profile", default="healthy", choices=sorted(PROFILE_IDS),
                        help="base profile when no saved state is loaded")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--state", default=DEFAULT_STATE_PATH, help="state file to continue and autosave")
    parser.add_argument("--fresh", action="store_true", help="start from the profile instead of the saved state")
    parser.add_argument("--no-preload", action="store_true", help="load the language model on the first message")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")

    session = NEDSession(
        checkpoint=args.checkpoint, profile=args.profile, state_path=args.state,
        load_state=not args.fresh, backend=args.backend, ollama_model=args.ollama_model,
        persona=args.persona,
    )
    NEDServer(session, BridgeConfig.from_env()).run(preload_chat=not args.no_preload)


if __name__ == "__main__":
    main()
