import torch
import matplotlib

from models.neuro_emotional_dynamics import NeuroEmoDynamics

matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import numpy as np
from datasets import load_dataset
from data.synthetic_data import generate_synthetic_data
from utils.helper_functions import build_vocab

from safetensors.torch import load_file


def simple_tokenize(text):
    return text.lower().split()


def encode_text(text, vocab):
    return [vocab.get(token, vocab["<unk>"]) for token in simple_tokenize(text)]


def pad_sequence(seq, max_len, pad_value=0):
    return seq + [pad_value] * (max_len - len(seq)) if len(seq) < max_len else seq[:max_len]


# Load emotion dataset and build vocab from the "text" field.
ds = load_dataset("emotion", split="train")
texts = ds["text"]
labels = ds["label"]
vocab = build_vocab(texts, min_freq=2, max_size=30000)

device = "cuda" if torch.cuda.is_available() else "cpu"
batch_size = 16
timesteps = 10
input_size = 512
reward_size = 1024
max_text_len = 32
num_of_classes = 6

# Load the trained model checkpoint (update the path as necessary)
model = NeuroEmoDynamics(vocab, num_classes=num_of_classes, batch_size=batch_size)
state_dict = load_file("checkpoints/neuro_emo_dynamics_v4.safetensors")
model.load_state_dict(state_dict)
model.eval()

# Synthetic spiking input using a valid emotion profile
profile_for_synthetic = "depressed"
profile_to_idx = {
    'depressed': 0,
    'anxious': 1,
    'healthy': 2,
    'impulsive': 3,
    'resilient': 4
}
profile_id = profile_to_idx[profile_for_synthetic]
profile_ids = torch.full((batch_size,), profile_id, dtype=torch.long, device=device)

sensory_input, reward_signal = generate_synthetic_data(
    profile_for_synthetic, timesteps, batch_size, input_size, reward_size, device=device
)

# Prepare text input (sample sentence)
sample_sentence = "Today I feel really good!"

encoded = encode_text(sample_sentence, vocab)
encoded = pad_sequence(encoded, max_text_len, pad_value=vocab["<pad>"])
text_input = torch.tensor([encoded] * batch_size, dtype=torch.long, device=device)

with torch.no_grad():
    spikes, voltages, logits, serotonin, dopamine, norepinephrine = model(
        sensory_input, reward_signal, text_input, profile_ids
    )

print("Classification logits:", logits)

# Get predicted class index for each sample in the batch
predicted_classes = logits.argmax(dim=1).cpu().numpy()

# Print all predictions
label_to_emotion = {0: "sadness", 1: "joy", 2: "love", 3: "anger", 4: "fear", 5: "surprise"}
predicted_emotions = [label_to_emotion[idx] for idx in predicted_classes]

print("Predicted emotions:", predicted_emotions)

avg_voltage = voltages[:, 0, :].mean(dim=1).cpu().numpy()
time_steps = np.arange(timesteps)
plt.figure(figsize=(10, 4))
plt.plot(time_steps, avg_voltage, label="Average Voltage")
plt.title("Average Membrane Voltage Over Time")
plt.xlabel("Time Step")
plt.ylabel("Voltage")
plt.legend()
plt.tight_layout()
plt.show()
