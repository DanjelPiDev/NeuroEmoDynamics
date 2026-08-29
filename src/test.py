import os

import torch
import matplotlib.pyplot as plt
import numpy as np
import matplotlib
matplotlib.use('TkAgg')

# Import your network – adjust this import if your file structure is different.
from models.psych_profile_network import PsychProfileNetwork


def generate_test_input(timesteps, batch_size, input_size, reward_size, device):
    """
    Generate simple synthetic sensory input and reward signal for testing.
    """
    sensory_input = torch.randn(timesteps, batch_size, input_size, device=device)
    reward_signal = torch.randn(batch_size, reward_size, device=device)
    return sensory_input, reward_signal


def plot_neuronal_behavior(profile, model, timesteps, device):
    """
    Run a forward pass on test input and plot:
      - Average membrane voltage over time.
      - A raster plot (heatmap) of spikes for a subset of neurons.
    """
    # For testing, we use a single sample (batch_size=1)
    batch_size = 1
    input_size = 512    # As used in the prefrontal layer.
    reward_size = 1024  # As used for neuromodulatory input.

    # Generate test input
    sensory_input, reward_signal = generate_test_input(timesteps, batch_size, input_size, reward_size, device)

    # Forward pass through the network
    model.eval()
    with torch.no_grad():
        spikes, voltages = model(sensory_input, reward_signal)

    # Both spikes and voltages have shape (timesteps, batch_size, neurons).
    # We'll take the first (and only) sample in the batch:
    voltages = voltages[:, 0, :]  # (timesteps, neurons)
    spikes = spikes[:, 0, :].float()  # Convert bool to float

    # Compute average voltage and average spike rate over neurons
    avg_voltage = voltages.mean(dim=1).cpu().numpy()
    avg_spike_rate = spikes.mean(dim=1).cpu().numpy()
    time = np.arange(timesteps)

    # Create a figure with two subplots
    fig, axs = plt.subplots(2, 1, figsize=(12, 8))
    fig.suptitle(f"Neuronal Behavior for Profile: {profile.capitalize()}", fontsize=16)

    # Plot average membrane voltage over time
    axs[0].plot(time, avg_voltage, label='Average Voltage', color='blue')
    axs[0].set_xlabel('Time Step')
    axs[0].set_ylabel('Voltage')
    axs[0].set_title('Average Membrane Voltage')
    axs[0].legend()

    # Plot a spike raster (only the first 50 neurons for clarity)
    raster_data = spikes[:, :50].cpu().numpy().T  # shape (neurons, timesteps)
    axs[1].imshow(raster_data, aspect='auto', cmap='gray_r', origin='lower')
    axs[1].set_xlabel('Time Step')
    axs[1].set_ylabel('Neuron Index (First 50)')
    axs[1].set_title('Spike Raster')

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(f"neuronal_behavior_{profile}.png")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    timesteps = 100  # Number of time steps to simulate.
    profiles = ["healthy", "depressed", "anxious", "impulsive", "resilient"]

    for profile in profiles:
        print(f"Loading model for profile: {profile}")
        # Create a new instance of your network and load the saved state dictionary.
        model = PsychProfileNetwork().to(device)
        model_path = f"checkpoints/model_{profile}.pt"
        state_dict = torch.load(model_path, map_location=device)
        model.load_state_dict(state_dict)

        # Plot the neuronal behavior for this model.
        plot_neuronal_behavior(profile, model, timesteps, device)


if __name__ == "__main__":
    main()
