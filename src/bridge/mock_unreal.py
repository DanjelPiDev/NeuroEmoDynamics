"""Stand-in for the Unreal side: prints everything the bridge sends.

    cd src
    python -m bridge.mock_unreal --play
"""

import argparse
import json
import os
import socket
import sys
import threading
import time

from bridge.osc import decode_message


def _fmt(value):
    if isinstance(value, float):
        return f"{value:.3f}"
    if isinstance(value, str) and len(value) > 60:
        return repr(value[:57] + "...")
    return repr(value) if isinstance(value, str) else str(value)


def run_osc(port, stop):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", port))
    sock.settimeout(0.2)
    print(f"[osc] listening on 127.0.0.1:{port}")
    while not stop.is_set():
        try:
            data, _ = sock.recvfrom(65535)
        except socket.timeout:
            continue
        address, args = decode_message(data)
        print(f"[osc] {address} {' '.join(_fmt(a) for a in args)}")
    sock.close()


def run_ws(url, stop, play):
    from websockets.exceptions import ConnectionClosed
    from websockets.sync.client import connect

    while not stop.is_set():
        try:
            with connect(url, open_timeout=2, compression=None) as ws:
                print(f"[ws] connected to {url}")
                while not stop.is_set():
                    try:
                        raw = ws.recv(timeout=0.2)
                    except TimeoutError:
                        continue
                    _print_ws(json.loads(raw), play)
        except (OSError, ConnectionClosed, TimeoutError):
            time.sleep(0.5)


def _print_ws(msg, play):
    kind = msg.get("type")
    if kind == "hello":
        print(f"[ws] hello protocol={msg['protocol']} emotions={msg['emotion_names']}")
        return
    if kind == "state":
        emotions = " ".join(f"{k}={v:.2f}" for k, v in msg["emotions"].items())
        print(f"[ws] state #{msg['seq']} ({msg['reason']}) profile={msg['profile']} "
              f"mood={msg['dominant_mood']} valence={msg['valence']:+.2f} | {emotions}")
        if msg.get("neuro"):
            print("     neuro " + " ".join(f"{k}={v:.2f}" for k, v in msg["neuro"].items()))
    elif kind == "speak":
        audio = msg.get("audio")
        print(f"[ws] speak #{msg['seq']} text: {msg['text']!r}")
        if audio:
            print(f"     audio: {audio['path']} ({audio['duration']:.2f}s, {audio['lang']}, "
                  f"{audio['backend']}, embedded={'data_b64' in audio})")
            if play and sys.platform == "win32" and os.path.isfile(audio["path"]):
                import winsound
                winsound.PlaySound(audio["path"], winsound.SND_FILENAME | winsound.SND_ASYNC)
        if msg.get("error"):
            print(f"     error: {msg['error']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--osc-port", type=int, default=8000, help="0 disables OSC")
    parser.add_argument("--ws", default="ws://127.0.0.1:8765", help="'off' disables WebSocket")
    parser.add_argument("--play", action="store_true", help="play received WAV files")
    parser.add_argument("--seconds", type=float, default=0, help="exit after N seconds")
    args = parser.parse_args()

    stop = threading.Event()
    threads = []
    if args.osc_port:
        threads.append(threading.Thread(target=run_osc, args=(args.osc_port, stop), daemon=True))
    if args.ws.lower() != "off":
        threads.append(threading.Thread(target=run_ws, args=(args.ws, stop, args.play), daemon=True))
    for thread in threads:
        thread.start()

    try:
        deadline = time.monotonic() + args.seconds if args.seconds else None
        while deadline is None or time.monotonic() < deadline:
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    stop.set()
    for thread in threads:
        thread.join(timeout=2.0)


if __name__ == "__main__":
    main()
