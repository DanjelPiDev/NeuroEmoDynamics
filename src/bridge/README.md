# Unreal Engine Bridge (MetaHuman)

Sends the emotional state, the chat replies and TTS audio from NeuroEmoDynamics to
Unreal Engine 5. In UE you use it to drive a MetaHuman face (emotion layer) and lip sync.

```
NED UI ──► EmotionSnapshot ──► UnrealBridge ──► OSC (UDP)          ──► UE OSC Server
                                    │       └─► WebSocket server   ◄── UE WebSockets client
                                    └─► TTS worker (SAPI / XTTS) ──► WAV file
```

## Usage

In the UI, enable the **UE5** checkbox in the chat settings row. It is off by default, so the
UI behaves as before when the box is unchecked.

To test without UE or the model:

```bash
cd src
python -m bridge.mock_unreal --play          # terminal 1: prints everything, plays the audio
python -m bridge.demo "Hallo! Schön, dich zu sehen." --profile healthy --emotion joy=0.8
```

## In-game chat (without the PyQt UI)

`bridge.server` runs NED headless: model, emotional state, LLM and TTS. Unreal sends the
messages; the chat panel of the `NEDBridge` UE plugin shows the conversation, status and emotions.

```bash
cd src
python -m bridge.server                                   # Llama-LoRA, continues checkpoints/states/autosave.json
python -m bridge.server --backend ollama --ollama-model llama3
python -m bridge.server --fresh --profile depressed       # ignore the saved state
```

Startup takes a few minutes (NED model plus language model, loaded in 4-bit). Unreal shows
"lädt ...", then "bereit". The state is saved after every reply. Do not run the server and the
PyQt UI with **UE5** checked at the same time, since both use port 8765. NED's emotion
recognition was trained on English text (dair-ai/emotion); German input is recognised poorly.

## Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `NED_BRIDGE_OSC` | `127.0.0.1:8000` | Address of the UE OSC server, `off` disables it |
| `NED_BRIDGE_WS` | `127.0.0.1:8765` | Local WebSocket server that UE connects to, `off` disables it |
| `NED_TTS` | `sapi` (Windows) | `sapi`, `xtts` or `none` |
| `NED_TTS_LANG` | `auto` | `auto` (German/English heuristic), `de-DE`, `en-US`, ... |
| `NED_TTS_VOICE` | – | SAPI voice name, e.g. `Microsoft Hedda Desktop` |
| `NED_TTS_VOICES_DIR` | `src/checkpoints/voices` | XTTS reference clips: `neutral.wav` + optional `<emotion>.wav` |
| `NED_BRIDGE_AUDIO_DIR` | `%TEMP%/ned_bridge` | Where WAV files are written (the newest 20 are kept) |
| `NED_BRIDGE_EMBED_AUDIO` | `0` | `1` = base64 WAV inside the WebSocket message (for UE on another PC) |

**TTS backends**
- `sapi`: Windows voices, no extra packages. The emotions control rate, pitch and volume through
  SSML. It sounds robotic, but it is good enough to test the pipeline.
- `xtts`: Coqui XTTS-v2 (`pip install coqui-tts`). It picks the reference clip of the most
  strongly elevated emotion (more than 0.15 above the resting level), otherwise `neutral.wav`.
  This gives the best voice quality and needs a GPU. **Untested so far.**
- `none`: no audio, only text + emotions.

## Protocol (version 1)

Emotion order everywhere: `sadness, joy, love, anger, fear, surprise`.
Neurotransmitter order: `serotonin, dopamine, norepinephrine`. All values are in [0, 1];
norepinephrine is mapped from the model gain [1, 2] to [0, 1]. The levels are computed
directly from the model's gates for the current profile state, so they are also correct
after a profile switch or reset.

> **Known issue:** In `neuro_emo_dynamics_v10q1` the norepinephrine gate is saturated at about
> 0 for every profile. The cause: `train_ned_model.py` compared the gain (range [1, 2]) with
> target values in [0, 1]. The training script is fixed, but until the model is retrained
> `norepinephrine` stays effectively 0. Serotonin and dopamine match the profile targets.

Only `state` drives the face. `speak` arrives later (after TTS) and contains only text + audio,
so a reply cannot roll the face back to an older state.

### OSC (to the UE OSC server)

Sent with every `state` message:

| Address | Arguments |
|---|---|
| `/ned/emotions` | 6 × float: current intensities |
| `/ned/emotion_trend` | 6 × float: change caused by the last message (good for brief reactions) |
| `/ned/valence` | float valence [-1, 1], float valence trend |
| `/ned/neuro` | 3 × float |
| `/ned/mood` | string base profile, string dominant mood, string dominant emotion |

With every `speak` message (reply, after TTS):

| Address | Arguments |
|---|---|
| `/ned/speak` | int seq, string WAV path (`""` without audio), float duration in s, string language |
| `/ned/text` | int seq, string reply text (cut to 6000 bytes) |

### WebSocket (JSON, server → UE)

On connect: `hello`, then the last `status` and the last `state` (if there are any).

```json
{"type": "hello", "protocol": 1, "emotion_names": ["sadness", "..."], "neuro_names": ["serotonin", "..."],
 "profile_names": ["depressed", "anxious", "healthy", "impulsive", "resilient"],
 "accepts": ["user_message", "set_profile", "reset"]}
```

`accepts` is empty when the PyQt UI is the backend (it only streams state and replies).

`status` (server only): `loading` (with `detail`), `ready`, `thinking`, `error` (with `detail`).

```json
{"type": "status", "seq": 3, "time": 1792876590.0, "status": "loading", "detail": "language model"}
```

`state`: the face state. Sent when a user message has been processed, and on
profile/reset/load. `reason` is one of `input`, `profile`, `reset`, `load`, `model_loaded`, `connect`.

```json
{
  "type": "state", "seq": 11, "time": 1792876595.4, "reason": "input",
  "profile": "depressed", "dominant_mood": "depressed", "dominant_emotion": "sadness",
  "emotions": {"sadness": 0.8, "joy": 0.03, "love": 0.03, "anger": 0.05, "fear": 0.3, "surprise": 0.02},
  "emotion_trend": {"sadness": 0.56, "...": 0.0},
  "baseline": {"sadness": 0.24, "...": 0.03},
  "valence": -0.7, "valence_trend": -0.2,
  "neuro": {"serotonin": 0.3, "dopamine": 0.4, "norepinephrine": 0.0}
}
```

`speak`: the reply, sent once the TTS has finished. `voice_emotions` is only for reference
(what the voice was coloured with). `audio` is `null` and `error` is set if TTS failed.

```json
{
  "type": "speak", "seq": 12, "time": 1792876597.1,
  "text": "…",
  "voice_emotions": {"sadness": 0.8, "...": 0.02},
  "audio": {"path": "C:/…/ned_00012_….wav", "format": "wav", "sample_rate": 22050,
            "channels": 1, "duration": 7.14, "lang": "de-DE", "backend": "sapi"}
}
```

### WebSocket (JSON, UE → server)

```json
{"type": "user_message", "text": "I had a rough day."}
{"type": "set_profile", "profile": "anxious"}
{"type": "reset"}
```

Per message the server answers: `status thinking` → `state` (reason `input`) → `status ready` →
`speak` (after TTS). Errors come back as `status error`.

## Unreal side (outline)

- Receive: OSC plugin (`Create OSC Server`, port 8000) or the `WebSockets` module
  (`ws://127.0.0.1:8765`). For the full text and JSON, WebSocket is the better choice.
- Emotions → additive ARKit/MetaHuman curves in the face AnimBP; blend with `FInterpTo`.
  While a reply is playing (`duration`), damp the emotion's mouth curves; lip sync owns the mouth.
- Audio → load the WAV at runtime (e.g. the RuntimeAudioImporter plugin) and pass it to lip sync
  (Audio2Face-3D or MetaHuman Animator real-time audio).
- Neurotransmitters → idle/body: blink rate, breathing, head posture.
