# NeuroEmoDynamics: A Neurocognitive Profiling Quantum Spiking Neural Network (QSNN)

> This project is created purely out of interest and curiosity.

> **Hint**: 4 Epochs is enough to get a good result, but you can train it for longer if you want (maybe add some dropouts etc.).

NeuroEmoDynamics is a biologically inspired quantum spiking neural network (QSNN) designed to simulate complex cognitive and
emotional states. It combines custom [QLIF-Neurons](https://github.com/DanjelPiDev/QLIF-Neurons) with neuromodulatory simulation,
text-based emotion analysis, continuous emotional state tracking, and LLM-powered conversational AI -- all wrapped in an
interactive PyQt5 desktop application.

## Features

### Biologically Inspired Brain Architecture

The network models 7 brain regions using QLIF neuron layers:

| Region | Neurons | Role | Neuromodulation |
|--------|---------|------|-----------------|
| **Prefrontal Cortex (PFC)** | 512 | Sensory input processing, executive control | Serotonin (gain) |
| **Amygdala** | 256 | Emotional response, fear processing | Norepinephrine (gain) |
| **Hippocampus** | 256 | Memory formation, context | Adaptive threshold |
| **Thalamus** | 256 | Sensory relay, filtering | Serotonin (gain) |
| **Striatum** | 1024 | Decision-making, reward integration | Dopamine (prob_slope) |
| **Raphe, VTA, Locus Coeruleus** | -- | Neuromodulator source regions | -- |

- **Cross-Connectivity** integrates information across amygdala, hippocampus, and thalamus.
- **Feedback loops** from the striatum back to PFC simulate reward prediction and learning (clamped to [-10, 10]).

### QLIF-Neuron Model

Uses an enhanced Quantum Leaky Integrate-and-Fire (QLIF) model with:
- Neuromodulation mechanisms (serotonin, dopamine, norepinephrine) that regulate different regions.
- Adaptive thresholds and noise integration.
- **Quantum mode**: Stochastic spiking with dynamic spike probability based on neuron adaptation state, adding biological realism and uncertainty.
- See [QLIF-Neurons](https://github.com/DanjelPiDev/QLIF-Neurons) for more information.

### Psychological Profiles

Five regulation profiles with different resting levels, response gains, and recovery rates. The table lists synthetic baseline targets for the model's neuromodulatory gates.

| Profile | Serotonin | Dopamine | Norepinephrine | Characteristics |
|---------|-----------|----------|----------------|-----------------|
| **Depressed** | 0.3 | 0.4 | 0.6 | Low motivation, sadness bias |
| **Anxious** | 0.6 | 0.5 | 0.8 | Stronger fear response and slower fear recovery |
| **Healthy** | 0.8 | 0.7 | 0.5 | Balanced, joy/love bias |
| **Impulsive** | 0.5 | 0.6 | 0.7 | Stronger anger response |
| **Resilient** | 0.7 | 0.5 | 0.6 | Stable, recovery-oriented |

Training samples profiles independently of text labels. By default, 30% of batches use **profile interpolation** to train on mixtures of regulation profiles.

### Emotional State Memory (ESM)

The memory keeps a 256-dimensional regulation profile and six independent transient intensities for sadness, joy, love, anger, fear, and surprise. Several emotions can remain active together. Intensities recover toward their profile baselines across turns and during idle time.

- **Profile momentum** (default 0.85) controls how a restored profile mixture settles toward the selected profile.
- **Habituation** reduces the effect of repeated messages. Frequent positive repetition can add mild irritation.
- **Self-reference** increases the strength of the response to an input.
- **Valence** summarizes internal emotions and incoming text separately. Surprise has a neutral default valence.
- **Persistence** stores intensities and their last change in version-2 JSON. Older states retain the profile, history, and facts and start transients at the profile baseline.

### Text Processing & Emotional Override

- **Text Encoder**: Embedding + Bidirectional LSTM producing a 1024-dim representation.
- **Separate text evidence**: A text-only prediction drives the emotional state. The QSNN also produces a fused emotion prediction from text and simulated neural activity.
- **Self-reference detection**: Identifies first-person pronouns to amplify self-directed statements.
- **Perspective transform**: Converts second-person to first-person (e.g., "You look great" -> "I look great") to simulate internalization.

### Conversational AI (Two Backends)

#### Ollama (Text-Prompt Based)
- Sends the current internal intensities, regulation profile, and perceived text emotion to a local Ollama instance.
- The LLM generates responses conditioned on the emotional state description.
- Supports configurable model names and persona.
- **Fact extraction**: Periodically extracts user/self facts from conversation to maintain persistent context.

#### Llama-LoRA (State-Vector Based)
- Runs Llama3-8B-Instruct locally with a fine-tuned LoRA adapter.
- A **StateVectorProjector** maps the 279-dimensional v2 state vector into 4 virtual prefix tokens. It contains separate slots for the perceived emotion probabilities, internal intensities, and their last update. The legacy adapter continues to use the original 267 features.
- The LLM processes `[virtual_tokens] [context] [user_message]`, conditioning its response on the numerical emotional state.
- Advantage: Direct state encoding instead of lossy text approximation.

### Interactive Desktop UI (PyQt5)

- **Profile selector** to switch between the 5 psychological profiles.
- **Profile momentum slider** (0.50 -- 0.99) controls profile recovery.
- **Emotional state display**: Regulation profile, six intensity bars with changes from the last turn, and separate internal and text valence.
- **Chat interface** with annotated interaction history (detected emotions, valence, habituation, mood shifts).
- **Membrane voltage plot**: Real-time visualization of average striatum voltage.
- **State management**: Save, load, and reset emotional state. Auto-save/restore on exit/launch.
- **Chat backend toggle**: Switch between Llama-LoRA and Ollama at runtime.

### 3D Brain Visualization

- Interactive Plotly visualization with 11 anatomically positioned brain regions.
- Connection lines showing weight magnitude.
- Neuromodulator pathways (serotonin, dopamine, norepinephrine) highlighted.
- Run `model_neuron_plot.py` with a trained model, then open `interactive_viz.html`.

<div align="center">
    <img src="images/NAV.png" alt="Interactive Visualization" width="1000"/>
</div>

## Project Structure

```
src/
├── models/
│   ├── neuro_emotional_dynamics.py    # Core QSNN architecture (7 brain regions)
│   ├── emotional_state_memory.py      # Continuous state tracking + habituation
│   ├── text_encoder.py                # Bidirectional LSTM text encoding
│   ├── ollama_client.py               # Ollama LLM integration
│   ├── llama_client.py                # Local Llama3 + LoRA integration
│   ├── state_projector.py             # State vector -> Llama embeddings
│   ├── model_neuron_plot.py           # 3D brain visualization (Plotly)
│   └── train/
│       ├── train_ned_model.py         # Main NED training script
│       └── train_llama_lora.py        # Llama3 LoRA fine-tuning
├── ui/
│   ├── ned_ui.py                      # PyQt5 interactive GUI
│   └── style.py                       # Dark mode styling
├── data/
│   ├── emotion_dataset.py             # dair-ai/emotion dataset wrapper
│   ├── sst2_dataset.py                # SST-2 dataset wrapper
│   └── synthetic_data.py              # Profile-based synthetic data generator
├── utils/
│   ├── helper_functions.py            # Tokenization, vocab building
│   └── perspective_transform.py       # 2nd person -> 1st person conversion
└── checkpoints/
    ├── neuro_emo_dynamics_v10q1.safetensors   # Trained model
    ├── llama_lora/                             # LoRA adapter + projector
    └── states/                                 # Saved emotional states
```

## Installation

```bash
# Clone the repository
git clone https://github.com/DanjelPiDev/NeuroEmoDynamics.git
cd NeuroEmoDynamics

# Install dependencies
pip install -r requirements.txt
# For two sibling checkouts, use the current QLIF implementation.
python -m pip install -e ../snn-o1
```

**Additional requirements:**
- For Ollama backend: [Ollama](https://ollama.com/) must be installed and running (`ollama serve`).
- For Llama-LoRA backend: A pre-trained LoRA adapter in `src/checkpoints/llama_lora/`. Training and inference need a CUDA build of PyTorch (e.g. `pip install torch==2.6.0+cu124 --index-url https://download.pytorch.org/whl/cu124`); the base model is loaded in 4-bit, so ~10 GB VRAM are enough.

## Usage

### Training the Model

```bash
cd src
python -m models.train.train_ned_model
```

Training uses the [dair-ai/emotion](https://huggingface.co/datasets/dair-ai/emotion) dataset and evaluates the fused and text-only classifiers separately. Synthetic histories generate the conditioning state independently of the current text label and teach the emotion projection to shift the neuromodulator gates.

The trainer writes `checkpoints/neuro_emo_dynamics_v11.safetensors` by default (relative to `src/`). Select it in the UI or pass it to the bridge server with `--checkpoint`. The shipped v10 checkpoint still loads. Its new projection starts at zero, so the emotion state begins modulating its gates once trained weights are loaded.

### Training the Llama LoRA Adapter (Optional)

```bash
cd src
python -m models.train.train_llama_lora            # 1 epoch
python -m models.train.train_llama_lora --resume   # continue after Ctrl+C or a crash
```

Fine-tunes Llama3-8B-Instruct on [facebook/empathetic_dialogues](https://huggingface.co/datasets/facebook/empathetic_dialogues) with state vector conditioning via a learned projector.
Uses QLoRA (4-bit NF4 base model), pads each batch only to its longest sample and groups batches by length.
A resumable checkpoint is written to `checkpoints/llama_lora_v2/last/` every 400 steps and on Ctrl+C. Validation runs
every 400 steps; training stops early after 3 evaluations without improvement. On an RTX 4080 SUPER a step takes
0.4-1.4 s (depending on other GPU load), so one epoch (~2,300 steps) takes roughly 15-45 minutes at 9-13 GB VRAM.

Train NED v11 first or pass another NED checkpoint with `--ned-checkpoint`. The app selects the v2 adapter once it has a saved config and falls back to the shipped adapter otherwise.

### Running the UI

```bash
cd src
python ui/ned_ui.py
```

Run the emotion regression tests from `src/` with `python -m unittest discover -s ../tests`.

## How It Works

### 1. Profile-Based Neuromodulation

The profile defines the resting gate levels. A trainable projection of the current six-emotion deviation changes these gates for the next QSNN pass. The gate names and targets are simulation parameters.

### 2. Text Processing & Emotional Override

The text encoder produces six emotion probabilities from the input. An angry text can raise anger under any regulation profile. The profile controls the reaction strength and recovery.

### 3. Spiking Network & Decision Making

PFC processes sensory input and modulates emotional states. Feedback from the amygdala, hippocampus, and thalamus refines responses. The striatum integrates all signals to produce final emotion classification (6 classes).

### 4. Emotional State Evolution

Each turn updates all six intensities. Between messages the state decays toward its baseline, so a new reaction can overlap with emotions left over from prior turns.

### 5. Conversational Response

Based on the current emotional state, one of two backends generates a response:
- **Ollama**: Receives a text description of the current internal state and the latest perceived emotion.
- **Llama-LoRA**: Receives the raw state vector as virtual prefix tokens, conditioning the response directly on the numerical emotional state.

## References

This project uses the dataset **[facebook/empathetic_dialogues](https://huggingface.co/datasets/facebook/empathetic_dialogues)** from Hugging Face.

```bibtex
@inproceedings{rashkin-etal-2019-towards,
    title = "Towards Empathetic Open-domain Conversation Models: A New Benchmark and Dataset",
    author = "Rashkin, Hannah  and
      Smith, Eric Michael  and
      Li, Margaret  and
      Boureau, Y-Lan",
    booktitle = "Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics",
    month = jul,
    year = "2019",
    address = "Florence, Italy",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/P19-1534",
    doi = "10.18653/v1/P19-1534",
    pages = "5370--5381",
}
```

## License

[AGPL-3.0 License](./LICENSE)
