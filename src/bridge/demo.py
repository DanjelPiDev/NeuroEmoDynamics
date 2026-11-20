"""Send a hand-made emotional state and reply to Unreal, without model or UI.

    cd src
    python -m bridge.demo "Hallo! Schön, dich zu sehen." --profile healthy --emotion joy=0.8
"""

import argparse
import logging

from config.emotions import EMOTION_NAMES, PROFILE_IDS
from bridge import BridgeConfig, EmotionSnapshot, UnrealBridge


def _emotion_arg(value):
    name, _, amount = value.partition("=")
    if name not in EMOTION_NAMES:
        raise argparse.ArgumentTypeError(f"unknown emotion '{name}', use one of {EMOTION_NAMES}")
    return name, float(amount or 1.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("text", nargs="?", default="", help="reply to speak; empty = state only")
    parser.add_argument("--profile", default="healthy", choices=sorted(PROFILE_IDS))
    parser.add_argument("--emotion", action="append", type=_emotion_arg, default=[],
                        metavar="NAME=VALUE", help="e.g. --emotion joy=0.8 (repeatable)")
    parser.add_argument("--wait-client", type=float, default=5.0,
                        help="seconds to wait for a WebSocket client before sending")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    snapshot = EmotionSnapshot.from_values(args.profile, dict(args.emotion))
    bridge = UnrealBridge(BridgeConfig.from_env())
    bridge.start()
    try:
        if bridge.config.websocket is not None and not bridge.wait_for_client(args.wait_client):
            print("No WebSocket client connected; sending over OSC only.")
        bridge.publish_state(snapshot, reason="demo")
        if args.text:
            bridge.speak(args.text, snapshot)
        bridge.flush(timeout=120)
    finally:
        bridge.stop()


if __name__ == "__main__":
    main()
