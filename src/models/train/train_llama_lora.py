"""
Fine-tune Llama3-8B-Instruct with QLoRA to understand raw SNN state vectors.

The state vector (279 dims) is projected into Llama3's embedding space as
virtual prefix tokens. The model learns to condition its responses on the
emotional state encoded in these vectors.

The base model is loaded in 4-bit (NF4) so it fits completely on a 16 GB GPU.
Batches are padded only to their longest sample and grouped by length. The
training state is saved every SAVE_EVERY optimizer steps and on Ctrl+C, so a
run can be continued with --resume.

Dataset: facebook/empathetic_dialogues

Usage:
    cd src
    python -m models.train.train_llama_lora
    python -m models.train.train_llama_lora --resume
    python -m models.train.train_llama_lora --max-steps 20 --train-samples 2000 \
        --eval-samples 200 --output-dir <scratch dir>     # smoke test
"""

import argparse
import json
import math
import os
import random
import shutil
import sys
import time

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from transformers import (
    AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from models.state_projector import StateVectorProjector, emotion_label_to_state_vector

LLAMA_MODEL_ID = "meta-llama/Meta-Llama-3-8B-Instruct"
NED_CHECKPOINT = os.path.join(
    os.path.dirname(__file__), "..", "..", "checkpoints", "neuro_emo_dynamics_v11.safetensors"
)

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "checkpoints", "llama_lora_v2")
NUM_EPOCHS = 1
BATCH_SIZE = 16         # pairs are short (~33 tokens on average), so no accumulation needed
GRAD_ACCUM_STEPS = 1
LR = 2e-4
MAX_SEQ_LEN = 256       # upper bound only; batches are padded to their longest sample
NUM_VIRTUAL_TOKENS = 4
WARMUP_RATIO = 0.05
SAVE_EVERY = 400        # optimizer steps between resumable checkpoints (~1 GB each)
EVAL_EVERY = 400        # optimizer steps between validation runs
EVAL_SAMPLES = 1000     # validation subset used during training
EARLY_STOP_PATIENCE = 3  # evaluations without improvement before stopping
LOG_EVERY = 20
SEED = 42

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class EmpatheticDialoguesDataset(Dataset):
    """Wraps facebook/empathetic_dialogues for state-vector-conditioned training.

    Text is tokenized once up front. Each sample:
        - state_vector: (279,) synthetic profile, text evidence and emotion history
        - input_ids: "[user_message][listener_response]<eos>" (unpadded)
        - labels: -100 for user tokens, token ids for response tokens
    """

    def __init__(self, split, tokenizer, profile_embeddings, max_len=MAX_SEQ_LEN, limit=None):
        self.profile_embeddings = profile_embeddings.detach().cpu()

        raw = load_dataset("facebook/empathetic_dialogues", split=split, trust_remote_code=True)

        samples = []
        convs = {}
        for row in raw:
            cid = row["conv_id"]
            if cid not in convs:
                convs[cid] = {"emotion": row["context"], "utterances": []}
            convs[cid]["utterances"].append(row["utterance"])

        for conv in convs.values():
            emotion = conv["emotion"].strip().lower()
            utts = conv["utterances"]
            for i in range(0, len(utts) - 1, 2):
                user_msg = utts[i].strip().replace("_comma_", ",")
                response = utts[i + 1].strip().replace("_comma_", ",")
                if user_msg and response:
                    samples.append((emotion, user_msg, response))

        if limit is not None and limit < len(samples):
            samples = random.Random(SEED).sample(samples, limit)

        users = tokenizer([s[1] for s in samples], add_special_tokens=False)["input_ids"]
        responses = tokenizer([s[2] for s in samples], add_special_tokens=False)["input_ids"]
        eos = tokenizer.eos_token_id

        self.examples = []
        for (emotion, _, _), user_tokens, response_tokens in zip(samples, users, responses):
            user_tokens, response_tokens = self._truncate(user_tokens, response_tokens, max_len - 1)
            input_ids = user_tokens + response_tokens + [eos]
            labels = [-100] * len(user_tokens) + response_tokens + [eos]
            self.examples.append((emotion, input_ids, labels))
        self.lengths = [len(example[1]) for example in self.examples]

        print(f"[{split}] {len(self.examples)} conversation pairs from {len(convs)} conversations, "
              f"mean length {sum(self.lengths) / max(len(self.lengths), 1):.1f} tokens")

    @staticmethod
    def _truncate(user_tokens, response_tokens, max_text_len):
        if len(user_tokens) + len(response_tokens) <= max_text_len:
            return user_tokens, response_tokens
        max_user = max_text_len - len(response_tokens)
        if max_user < 10:
            half = max_text_len // 2
            return user_tokens[:half], response_tokens[:max_text_len - half]
        return user_tokens[:max_user], response_tokens

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        emotion, input_ids, labels = self.examples[idx]
        state_vector = emotion_label_to_state_vector(emotion, self.profile_embeddings, device="cpu")
        return {"state_vector": state_vector.float(), "input_ids": input_ids, "labels": labels}


def make_collate(pad_id):
    """Pad each batch only to its longest sample."""
    def collate(batch):
        max_len = max(len(item["input_ids"]) for item in batch)
        input_ids, attention_mask, labels = [], [], []
        for item in batch:
            pad = max_len - len(item["input_ids"])
            input_ids.append(item["input_ids"] + [pad_id] * pad)
            attention_mask.append([1] * len(item["input_ids"]) + [0] * pad)
            labels.append(item["labels"] + [-100] * pad)
        return {
            "state_vector": torch.stack([item["state_vector"] for item in batch]),
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
    return collate


def length_grouped_batches(lengths, batch_size, seed, chunk_batches=50):
    """Shuffle, then sort inside chunks so each batch holds samples of similar length.

    Deterministic for a given seed, which lets a resumed run skip exactly the
    batches it has already seen.
    """
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(lengths), generator=generator).tolist()
    chunk = batch_size * chunk_batches
    batches = []
    for start in range(0, len(order), chunk):
        part = sorted(order[start:start + chunk], key=lengths.__getitem__, reverse=True)
        batches += [part[i:i + batch_size] for i in range(0, len(part), batch_size)]
    permutation = torch.randperm(len(batches), generator=generator).tolist()
    return [batches[i] for i in permutation]


class StateConditionedLlama(nn.Module):
    """Wraps a LoRA-adapted Llama model with a state vector projector.

    During forward:
    1. Project state_vector → virtual token embeddings
    2. Get text token embeddings from Llama's embed_tokens
    3. Concatenate [virtual_tokens | text_tokens]
    4. Run through Llama with the combined embeddings
    """

    def __init__(self, llama_model, projector):
        super().__init__()
        self.llama = llama_model
        self.projector = projector

    def forward(self, state_vector, input_ids, attention_mask, labels=None):
        B = input_ids.shape[0]
        device = input_ids.device

        text_embeds = self.llama.get_input_embeddings()(input_ids)  # (B, seq_len, hidden)
        # The projector trains in fp32; the 4-bit base model computes in bf16.
        virtual_embeds = self.projector(state_vector.to(device)).to(text_embeds.dtype)
        num_vt = virtual_embeds.shape[1]

        inputs_embeds = torch.cat([virtual_embeds, text_embeds], dim=1)

        vt_mask = torch.ones(B, num_vt, dtype=attention_mask.dtype, device=device)
        full_attention_mask = torch.cat([vt_mask, attention_mask], dim=1)

        if labels is not None:
            vt_labels = torch.full((B, num_vt), -100, dtype=labels.dtype, device=device)
            full_labels = torch.cat([vt_labels, labels], dim=1)
        else:
            full_labels = None

        return self.llama(
            inputs_embeds=inputs_embeds,
            attention_mask=full_attention_mask,
            labels=full_labels,
        )


def load_ned_profile_embeddings(checkpoint=NED_CHECKPOINT):
    """Load profile embeddings directly from the NED checkpoint file."""
    state_dict = load_file(checkpoint)
    profile_embeddings = state_dict["profile_embedding.weight"].detach().clone()
    print(f"Loaded NED profile embeddings: {profile_embeddings.shape}")
    return profile_embeddings


def load_quantized_llama():
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        LLAMA_MODEL_ID,
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def to_device(batch):
    return {key: value.to(DEVICE, non_blocking=True) for key, value in batch.items()}


@torch.no_grad()
def evaluate(wrapped_model, dataset, batch_size, collate):
    """Token-weighted validation loss with fixed state-vector noise, so runs compare fairly."""
    wrapped_model.eval()
    rng_state = torch.get_rng_state()
    torch.manual_seed(SEED)
    order = sorted(range(len(dataset)), key=dataset.lengths.__getitem__)
    batches = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    total_loss, total_tokens = 0.0, 0
    for batch in DataLoader(dataset, batch_sampler=batches, collate_fn=collate):
        outputs = wrapped_model(**to_device(batch))
        tokens = int((batch["labels"] != -100).sum())
        total_loss += outputs.loss.item() * tokens
        total_tokens += tokens
    torch.set_rng_state(rng_state)
    wrapped_model.train()
    return total_loss / max(total_tokens, 1)


def write_config(output_dir, hidden_size, best_val_loss):
    config = {
        "llama_model_id": LLAMA_MODEL_ID,
        "num_virtual_tokens": NUM_VIRTUAL_TOKENS,
        "hidden_size": hidden_size,
        "state_dim": StateVectorProjector.STATE_DIM,
        "lora_r": LORA_R,
        "lora_alpha": LORA_ALPHA,
        "max_seq_len": MAX_SEQ_LEN,
        "load_in_4bit": True,
        "bnb_4bit_quant_type": "nf4",
        "best_val_loss": best_val_loss,
    }
    with open(os.path.join(output_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)


def save_best(output_dir, model, projector, tokenizer, hidden_size, val_loss):
    model.save_pretrained(os.path.join(output_dir, "lora_adapter"))
    torch.save(projector.state_dict(), os.path.join(output_dir, "projector.pt"))
    tokenizer.save_pretrained(os.path.join(output_dir, "tokenizer"))
    write_config(output_dir, hidden_size, val_loss)


def save_training_state(path, model, projector, optimizer, scheduler, state):
    """Write the resumable checkpoint to a temp dir first, so a crash never leaves half a checkpoint."""
    tmp = path + ".tmp"
    if os.path.isdir(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)
    model.save_pretrained(os.path.join(tmp, "lora_adapter"))
    torch.save(projector.state_dict(), os.path.join(tmp, "projector.pt"))
    torch.save({
        **state,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }, os.path.join(tmp, "trainer_state.pt"))
    if os.path.isdir(path):
        shutil.rmtree(path)
    os.replace(tmp, path)


def load_training_state(path, model, projector, optimizer, scheduler):
    adapter = load_file(os.path.join(path, "lora_adapter", "adapter_model.safetensors"))
    set_peft_model_state_dict(model, adapter)
    projector.load_state_dict(torch.load(os.path.join(path, "projector.pt"), map_location=DEVICE))
    state = torch.load(os.path.join(path, "trainer_state.pt"), map_location="cpu", weights_only=False)
    optimizer.load_state_dict(state.pop("optimizer"))
    scheduler.load_state_dict(state.pop("scheduler"))
    torch.set_rng_state(state.pop("rng"))
    cuda_rng = state.pop("cuda_rng")
    if cuda_rng is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(cuda_rng)
    return state


def parse_args():
    parser = argparse.ArgumentParser(description="QLoRA fine-tuning of Llama3 on SNN state vectors")
    parser.add_argument("--resume", action="store_true", help="continue from <output-dir>/last")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--grad-accum", type=int, default=GRAD_ACCUM_STEPS)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--max-steps", type=int, default=0, help="stop after N optimizer steps (0 = off)")
    parser.add_argument("--train-samples", type=int, default=None, help="random training subset")
    parser.add_argument("--eval-samples", type=int, default=EVAL_SAMPLES)
    parser.add_argument("--eval-every", type=int, default=EVAL_EVERY)
    parser.add_argument("--save-every", type=int, default=SAVE_EVERY)
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    parser.add_argument("--ned-checkpoint", default=NED_CHECKPOINT)
    return parser.parse_args()


def main():
    args = parse_args()
    if DEVICE != "cuda":
        sys.exit("No CUDA GPU found. Install a CUDA build of PyTorch, QLoRA training on CPU is not supported.")

    output_dir = os.path.abspath(args.output_dir)
    resume_dir = os.path.join(output_dir, "last")
    os.makedirs(output_dir, exist_ok=True)
    random.seed(SEED)
    torch.manual_seed(SEED)

    print("=" * 60)
    print("Llama3 QLoRA Fine-Tuning for SNN State Vector Understanding")
    print("=" * 60)

    print("\n[1/5] Loading NED profile embeddings...")
    if not os.path.isfile(args.ned_checkpoint):
        sys.exit(f"NED checkpoint missing: {args.ned_checkpoint}. Run train_ned_model first.")
    profile_embeddings = load_ned_profile_embeddings(args.ned_checkpoint)

    print(f"\n[2/5] Loading {LLAMA_MODEL_ID} in 4-bit...")
    tokenizer = AutoTokenizer.from_pretrained(LLAMA_MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = load_quantized_llama()

    print("\n[3/5] Applying LoRA configuration...")
    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    hidden_size = model.config.hidden_size  # 4096 for Llama3-8B
    projector = StateVectorProjector(
        hidden_size=hidden_size,
        num_virtual_tokens=NUM_VIRTUAL_TOKENS,
    ).to(DEVICE)
    wrapped_model = StateConditionedLlama(model, projector)

    print("\n[4/5] Loading empathetic_dialogues dataset...")
    train_ds = EmpatheticDialoguesDataset("train", tokenizer, profile_embeddings, limit=args.train_samples)
    val_ds = EmpatheticDialoguesDataset("validation", tokenizer, profile_embeddings, limit=args.eval_samples)
    collate = make_collate(tokenizer.pad_token_id)

    trainable = list(projector.parameters()) + [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)

    batches_per_epoch = math.ceil(len(train_ds) / args.batch_size)
    steps_per_epoch = math.ceil(batches_per_epoch / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(total_steps * WARMUP_RATIO)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    state = {
        "epoch": 0, "batch_in_epoch": 0, "global_step": 0,
        "best_val_loss": float("inf"), "bad_evals": 0,
        "run": {"batch_size": args.batch_size, "grad_accum": args.grad_accum,
                "train_size": len(train_ds), "epochs": args.epochs},
    }
    if args.resume:
        if not os.path.isdir(resume_dir):
            sys.exit(f"Nothing to resume: {resume_dir} does not exist")
        loaded = load_training_state(resume_dir, model, projector, optimizer, scheduler)
        if loaded["run"] != state["run"]:
            sys.exit(f"Run settings differ from the checkpoint ({loaded['run']} vs {state['run']}); "
                     "resume with the same --batch-size/--grad-accum/--train-samples/--epochs.")
        state.update(loaded)
        print(f"\nResumed at epoch {state['epoch'] + 1}, step {state['global_step']}/{total_steps}")

    print(f"\n[5/5] Training for {args.epochs} epoch(s)...")
    print(f"  Samples: {len(train_ds)} train, {len(val_ds)} val (eval subset)")
    print(f"  Batch: {args.batch_size} x {args.grad_accum} accum = {args.batch_size * args.grad_accum}")
    print(f"  Total steps: {total_steps}, warmup: {warmup_steps}")
    print(f"  Checkpoint every {args.save_every} steps -> {resume_dir}\n")

    wrapped_model.train()
    optimizer.zero_grad()
    log_loss, log_batches, log_steps, log_tokens, log_start = 0.0, 0, 0, 0, time.time()
    stop_reason = None

    try:
        while state["epoch"] < args.epochs and stop_reason is None:
            batches = length_grouped_batches(train_ds.lengths, args.batch_size, SEED + state["epoch"])
            loader = DataLoader(train_ds, batch_sampler=batches[state["batch_in_epoch"]:],
                                collate_fn=collate, pin_memory=True)
            for batch in loader:
                outputs = wrapped_model(**to_device(batch))
                (outputs.loss / args.grad_accum).backward()
                state["batch_in_epoch"] += 1
                log_loss += outputs.loss.item()
                log_batches += 1
                log_tokens += int(batch["attention_mask"].sum()) + NUM_VIRTUAL_TOKENS * len(batch["input_ids"])

                last_batch = state["batch_in_epoch"] == len(batches)
                if state["batch_in_epoch"] % args.grad_accum and not last_batch:
                    continue

                torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                state["global_step"] += 1
                step = state["global_step"]
                log_steps += 1

                if step % LOG_EVERY == 0:
                    elapsed = time.time() - log_start
                    sec_per_step = elapsed / log_steps
                    eta_h = sec_per_step * (total_steps - step) / 3600
                    print(f"  Epoch {state['epoch'] + 1}/{args.epochs} | Step {step}/{total_steps} | "
                          f"Loss: {log_loss / log_batches:.4f} | "
                          f"LR: {scheduler.get_last_lr()[0]:.2e} | {log_tokens / elapsed:.0f} tok/s | "
                          f"{sec_per_step:.2f} s/step | VRAM peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB | "
                          f"ETA {eta_h:.1f} h")
                    log_loss, log_batches, log_steps, log_tokens, log_start = 0.0, 0, 0, 0, time.time()

                pause_start = time.time()  # eval/checkpoint time is excluded from the speed log
                if step % args.eval_every == 0:
                    val_loss = evaluate(wrapped_model, val_ds, args.batch_size * 2, collate)
                    print(f"\n  Step {step}: Val Loss = {val_loss:.4f}")
                    if val_loss < state["best_val_loss"]:
                        state["best_val_loss"], state["bad_evals"] = val_loss, 0
                        print("  New best! Saving adapter...")
                        save_best(output_dir, model, projector, tokenizer, hidden_size, val_loss)
                    else:
                        state["bad_evals"] += 1
                        if state["bad_evals"] >= EARLY_STOP_PATIENCE:
                            stop_reason = f"no improvement in {EARLY_STOP_PATIENCE} evaluations"
                    print()

                if step % args.save_every == 0:
                    save_training_state(resume_dir, model, projector, optimizer, scheduler, state)
                log_start += time.time() - pause_start

                if args.max_steps and step >= args.max_steps:
                    stop_reason = f"--max-steps {args.max_steps} reached"
                if stop_reason:
                    break
            else:
                state["epoch"] += 1
                state["batch_in_epoch"] = 0
    except KeyboardInterrupt:
        # Drop a partially accumulated step; it is replayed on resume.
        state["batch_in_epoch"] -= state["batch_in_epoch"] % args.grad_accum
        print("\nInterrupted. Saving resumable checkpoint...")
        save_training_state(resume_dir, model, projector, optimizer, scheduler, state)
        print("Continue with: python -m models.train.train_llama_lora --resume")
        return

    save_training_state(resume_dir, model, projector, optimizer, scheduler, state)
    print(f"\nStopped: {stop_reason or 'all epochs done'}.")
    if state["global_step"] % args.eval_every != 0:  # otherwise the last step was just evaluated
        val_loss = evaluate(wrapped_model, val_ds, args.batch_size * 2, collate)
        print(f"  Final Val Loss = {val_loss:.4f} (best so far {state['best_val_loss']:.4f})")
        if val_loss < state["best_val_loss"]:
            state["best_val_loss"] = val_loss
            save_best(output_dir, model, projector, tokenizer, hidden_size, val_loss)

    print(f"\nTraining complete. Best val loss: {state['best_val_loss']:.4f}")
    print(f"Saved to: {output_dir}")


if __name__ == "__main__":
    main()
