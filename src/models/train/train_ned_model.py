import argparse
import json
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from safetensors.torch import save_file
from sklearn.metrics import roc_auc_score
from torch import optim
from torch.utils.data import DataLoader, Subset

from config.emotions import (
    EMOTION_NAMES, EMOTION_NEUROMOD_SHIFTS, EXPECTED_NT_LEVELS, NUM_EMOTIONS,
    NUM_PROFILES, PROFILE_EMOTION_BASELINES, PROFILE_EMOTION_GAINS,
    PROFILE_EMOTION_RETENTION, PROFILE_NAMES,
)
from data.emotion_dataset import EmotionDataset
from data.synthetic_data import generate_synthetic_data
from models.emotion_dynamics import sample_emotion_history
from models.neuro_emotional_dynamics import NeuroEmoDynamics
from utils.helper_functions import build_vocab


DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / "checkpoints" / "neuro_emo_dynamics_v11.safetensors"


def hybrid_loss(logits, targets, neurotransmitters, expected_levels,
                class_weights=None, ls=0.05, alpha=0.8, beta=0.1,
                foc_gamma=2.0, foc_lambda=0.1):
    """Supervise text classification and neuromodulation with separate targets."""
    ce = F.cross_entropy(logits, targets, weight=class_weights, label_smoothing=ls)

    serotonin, dopamine, norepinephrine = neurotransmitters
    levels = torch.stack(
        [serotonin.float().mean(1), dopamine.float().mean(1), norepinephrine.float().mean(1) - 1.0],
        dim=1,
    )
    neuromod_loss = F.mse_loss(levels, expected_levels)

    pt = F.softmax(logits.float(), dim=1).gather(1, targets[:, None]).squeeze(1)
    focal = ((1.0 - pt) ** foc_gamma).mean()

    return alpha * ce + beta * neuromod_loss + foc_lambda * focal


def sample_profile_ids(batch_size, device, generator=None):
    """Draw regulation profiles independently of the current text labels."""
    return torch.randint(NUM_PROFILES, (batch_size,), device=device, generator=generator)


def sample_training_context(profile_ids, profile_weights=None, generator=None):
    """Build emotion feedback and its synthetic neuromodulator training targets."""
    def mix(table):
        table = torch.tensor(table, dtype=torch.float32, device=profile_ids.device)
        return table[profile_ids] if profile_weights is None else profile_weights @ table

    baseline = mix(PROFILE_EMOTION_BASELINES)
    state = sample_emotion_history(
        baseline, mix(PROFILE_EMOTION_RETENTION), mix(PROFILE_EMOTION_GAINS), generator,
    )
    emotion_delta = state - baseline
    shifts = emotion_delta.new_tensor(EMOTION_NEUROMOD_SHIFTS)
    levels = (mix(EXPECTED_NT_LEVELS) + emotion_delta @ shifts).clamp(0, 1)
    return emotion_delta, levels


def interpolate_profiles(model, profile_ids, interp_prob=0.3, device="cpu"):
    """With probability interp_prob, create interpolated profile vectors.

    This teaches the model to handle continuous emotional states (not just
    the 5 discrete profiles), which is essential for the ESM at inference time.

    Returns:
        profile_vec: (B, 256) continuous profile vectors
        profile_weights: (B, 5) soft mixture weights (for loss computation)
        used_interpolation: bool
    """
    B = profile_ids.size(0)

    if torch.rand(1).item() > interp_prob:
        # Use discrete embeddings (normal training)
        return None, None, False

    # Create soft mixture weights centered on the assigned profile
    # Start with one-hot, then add noise and normalize
    weights = F.one_hot(profile_ids, num_classes=NUM_PROFILES).float()

    # Add Dirichlet-like noise: keeps primary profile dominant but adds blending
    noise = torch.rand(B, NUM_PROFILES, device=device) * 0.4
    weights = weights * 0.7 + noise * 0.3  # 70% primary, 30% noise blend
    weights = weights / weights.sum(dim=1, keepdim=True)  # normalize to sum=1

    # Compute interpolated profile vectors
    profile_vec = weights @ model.profile_embedding.weight

    return profile_vec.to(device), weights.to(device), True


def take_smoke_subset(dataset, size):
    """Keep every class represented in a small offline smoke run."""
    by_class = [[] for _ in range(NUM_EMOTIONS)]
    for idx, label in enumerate(dataset.labels):
        by_class[label].append(idx)
    indices = []
    for offset in range(max(map(len, by_class))):
        for bucket in by_class:
            if offset < len(bucket):
                indices.append(bucket[offset])
            if len(indices) == size:
                return Subset(dataset, indices)
    return Subset(dataset, indices)


def train_model(num_epochs=10, batch_size=16, timesteps=50, lr=1e-3,
                lambda_aux=0.5, interp_prob=0.3, output=DEFAULT_OUTPUT,
                train_samples=None, val_samples=None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    if device == "cuda":
        torch.backends.cudnn.benchmark = True

    # Load dataset (using Hugging Face's datasets)
    dataset = load_dataset("dair-ai/emotion", "split")
    texts = dataset["train"]["text"]
    labels = dataset["train"]["label"]

    if tuple(dataset["train"].features["label"].names) != EMOTION_NAMES:
        raise ValueError("Dataset label order does not match config.emotions.EMOTION_NAMES")

    # Class weights
    counts = Counter(labels)
    total = sum(counts.values())
    inv_freq = [total / counts[i] for i in range(NUM_EMOTIONS)]
    class_weights = torch.tensor(inv_freq, device=device, dtype=torch.float)

    # Prepare datasets and vocabulary
    vocab = build_vocab(texts, min_freq=2, max_size=30000)
    train_dataset = EmotionDataset(split="train", vocab=vocab, max_len=32)
    val_dataset = EmotionDataset(split="validation", vocab=vocab, max_len=32)
    if train_samples is not None:
        train_dataset = take_smoke_subset(train_dataset, train_samples)
    if val_samples is not None:
        val_dataset = take_smoke_subset(val_dataset, val_samples)
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # Initialize model
    model = NeuroEmoDynamics(
        vocab,
        num_classes=NUM_EMOTIONS,
        num_profiles=NUM_PROFILES,
        batch_size=batch_size
    ).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    use_amp = (device == "cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    clip_max_norm = 1.0

    for epoch in range(num_epochs):
        model.train()
        _total_loss = 0.0
        _interp_batches = 0

        for batch in train_dataloader:
            text_in = batch["text"].to(device)
            batch_labels = batch["label"].to(device)

            profile_ids = sample_profile_ids(text_in.size(0), device)

            # Profile interpolation: with interp_prob chance, use blended profiles
            profile_vec, profile_weights, used_interp = interpolate_profiles(
                model, profile_ids, interp_prob=interp_prob, device=device
            )
            if used_interp:
                _interp_batches += 1
            emotion_delta, expected_levels = sample_training_context(profile_ids, profile_weights)

            sensory_inputs = []
            reward_signals = []
            for pid in profile_ids.tolist():
                profile = PROFILE_NAMES[pid]
                si, rs = generate_synthetic_data(
                    profile=profile,
                    timesteps=timesteps,
                    batch_size=1,
                    input_size=512,
                    reward_size=1024,
                    device=device
                )
                sensory_inputs.append(si)
                reward_signals.append(rs)
            sensory_input = torch.cat(sensory_inputs, dim=1)
            reward_signal = torch.cat(reward_signals, dim=0)

            optimizer.zero_grad(set_to_none=True)

            # ===== Forward + Loss autocast =====
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                _, _, logits, aux_logits, serotonin, dopamine, norepinephrine, _ = model(
                    sensory_input, reward_signal, text_in, profile_ids,
                    profile_vec=profile_vec, emotion_delta=emotion_delta, carry_feedback=False,
                )

                primary_loss = hybrid_loss(
                    logits=logits,
                    targets=batch_labels,
                    neurotransmitters=(serotonin, dopamine, norepinephrine),
                    expected_levels=expected_levels,
                    class_weights=class_weights, ls=0.05,
                )
                aux_loss = F.cross_entropy(aux_logits, batch_labels, label_smoothing=0.05)
                total_loss = primary_loss + lambda_aux * aux_loss

            # ===== Backward (scaled) =====
            scaler.scale(total_loss).backward()

            # ===== Unscale + Clip + Step =====
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_max_norm)

            scaler.step(optimizer)
            scaler.update()

            _total_loss += total_loss.item()

        scheduler.step()
        avg_train_loss = _total_loss / len(train_dataloader)
        interp_pct = _interp_batches / len(train_dataloader) * 100

        # ================ Validation ================
        model.eval()
        val_losses = []
        all_preds = []
        all_text_preds = []
        all_targets = []
        val_rng = torch.Generator(device=device).manual_seed(13)
        with torch.no_grad():
            for batch in val_dataloader:
                text_in = batch["text"].to(device)
                batch_labels = batch["label"].to(device)

                profile_ids = sample_profile_ids(text_in.size(0), device, generator=val_rng)
                emotion_delta, expected_levels = sample_training_context(profile_ids, generator=val_rng)

                sensory_inputs = []
                reward_signals = []
                for pid in profile_ids.tolist():
                    profile = PROFILE_NAMES[pid]
                    si, rs = generate_synthetic_data(
                        profile=profile,
                        timesteps=timesteps,
                        batch_size=1,
                        input_size=512,
                        reward_size=1024,
                        device=device
                    )
                    sensory_inputs.append(si)
                    reward_signals.append(rs)
                sensory_input = torch.cat(sensory_inputs, dim=1)
                reward_signal = torch.cat(reward_signals, dim=0)

                with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                    _, _, logits, aux_logits, serotonin, dopamine, norepinephrine, _ = model(
                        sensory_input, reward_signal, text_in, profile_ids,
                        emotion_delta=emotion_delta, carry_feedback=False,
                    )

                    primary_loss = hybrid_loss(
                        logits=logits,
                        targets=batch_labels,
                        neurotransmitters=(serotonin, dopamine, norepinephrine),
                        expected_levels=expected_levels,
                        class_weights=class_weights, ls=0.05,
                    )
                    aux_loss = F.cross_entropy(aux_logits, batch_labels, label_smoothing=0.05)
                    loss = primary_loss + lambda_aux * aux_loss

                val_losses.append(loss.item())

                probs = F.softmax(logits.float(), dim=1)  # bf16 under autocast; numpy needs fp32
                all_preds.append(probs.cpu())
                all_text_preds.append(F.softmax(aux_logits.float(), dim=1).cpu())
                all_targets.append(batch_labels.cpu())

        avg_val_loss = sum(val_losses) / len(val_losses)
        all_preds = torch.cat(all_preds, dim=0).numpy()
        all_text_preds = torch.cat(all_text_preds, dim=0).numpy()
        all_targets = torch.cat(all_targets, dim=0).numpy()
        try:
            val_auc = roc_auc_score(all_targets, all_preds, multi_class="ovr")
            text_auc = roc_auc_score(all_targets, all_text_preds, multi_class="ovr")
        except ValueError as e:
            val_auc = float('nan')
            text_auc = float('nan')
            print(f"Error computing AUC: {e}")

        print(f"Epoch {epoch + 1}: Train Loss {avg_train_loss:.4f} | Val Loss {avg_val_loss:.4f} "
              f"| Val AUC {val_auc:.4f} | Text-only AUC {text_auc:.4f} | Interp {interp_pct:.0f}%")

        if (epoch + 1) % 10 == 0:
            print(f"Saving model at epoch [{epoch + 1}]...")
            epoch_path = output.with_name(f"{output.stem}_{epoch + 1}{output.suffix}")
            save_file(model.state_dict(), epoch_path)
            with epoch_path.with_suffix(".json").open("w", encoding="utf-8") as f:
                json.dump({
                    "epoch": epoch + 1,
                    "train_loss": avg_train_loss,
                    "val_loss": avg_val_loss,
                    "val_auc": val_auc,
                    "text_only_auc": text_auc,
                }, f)
            print("Model saved!")

    save_file(model.state_dict(), output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train NeuroEmoDynamics with independent regulation profiles")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--timesteps", type=int, default=16)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-samples", type=int, help="Limit the training split for a smoke run")
    parser.add_argument("--val-samples", type=int, help="Limit the validation split for a smoke run")
    args = parser.parse_args()
    if any(value <= 0 for value in vars(args).values() if isinstance(value, int)):
        parser.error("Numeric options must be positive")
    train_model(
        num_epochs=args.epochs, batch_size=args.batch_size, timesteps=args.timesteps,
        output=args.output, train_samples=args.train_samples, val_samples=args.val_samples,
    )
