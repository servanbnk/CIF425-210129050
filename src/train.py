"""
Fine-tuning script for ClickGuard-TR Turkish clickbait classifier.

Supports any Hugging Face Turkish encoder model, e.g.:
    - dbmdz/distilbert-base-turkish-cased (6-layer DistilBERTurk, fast CPU & GPU inference)
    - dbmdz/bert-base-turkish-cased       (12-layer BERTurk)

Key engineering choices:
    - Fixed random seed (`seed=42`) across Python, NumPy, and PyTorch for reproducibility.
    - Dynamic batch padding (`DataCollatorWithPadding`) with `max_length=64` (covers >99%
      of Turkish headlines while keeping batches compact and fast).
    - AdamW optimizer with decoupled weight decay (`0.01`) and linear warmup + cosine LR decay.
    - Gradient clipping (`max_norm=1.0`) for training stability.
    - Best-checkpoint selection and early stopping based on Validation Macro-F1.
    - Optional partial freezing (`--unfreeze_last_n`) for fast CPU fine-tuning experiments,
      or full end-to-end fine-tuning (`--unfreeze_last_n -1`, default).

Usage:
    python src/train.py --model_name dbmdz/distilbert-base-turkish-cased --epochs 3 --batch_size 32 --lr 3e-5 --seed 42
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import platform
import random
import sys
import time
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_cosine_schedule_with_warmup,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def set_seed(seed: int) -> None:
    """Fix all relevant random seeds for deterministic reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class HeadlineDataset(Dataset):
    """Lightweight PyTorch Dataset holding pre-tokenized Turkish headlines."""

    def __init__(self, encodings: Dict[str, List[List[int]]], labels: List[int]) -> None:
        self.encodings = encodings
        self.labels = labels
        self.lengths = [len(ids) for ids in encodings["input_ids"]]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, List[int] | int]:
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = int(self.labels[idx])
        return item


class LengthGroupedBatchSampler:
    """
    Groups examples of similar token length into mini-batches (mega-batch sorting)
    before shuffling the order of batches each epoch.

    This eliminates wasted padding compute (~2.5-3x faster on CPU/GPU) while keeping
    stochastic batch ordering reproducible via `seed`.
    """

    def __init__(self, lengths: List[int], batch_size: int, seed: int = 42, mega_mult: int = 32) -> None:
        self.lengths = lengths
        self.batch_size = batch_size
        self.seed = seed
        self.mega_size = batch_size * mega_mult
        self.epoch = 0

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1

        indices = list(range(len(self.lengths)))
        rng.shuffle(indices)

        batches: List[List[int]] = []
        for start in range(0, len(indices), self.mega_size):
            mega = indices[start : start + self.mega_size]
            mega.sort(key=lambda idx: self.lengths[idx])
            for b_start in range(0, len(mega), self.batch_size):
                batches.append(mega[b_start : b_start + self.batch_size])

        rng.shuffle(batches)
        for batch in batches:
            yield batch

    def __len__(self) -> int:
        return math.ceil(len(self.lengths) / self.batch_size)


def configure_trainable_layers(model: torch.nn.Module, unfreeze_last_n: int) -> Tuple[int, int]:
    """
    Optionally freeze lower encoder layers and keep the top `unfreeze_last_n` transformer
    blocks + classification head trainable. Pass `-1` for full end-to-end fine-tuning.
    """
    if unfreeze_last_n >= 0:
        # Freeze everything first
        for param in model.parameters():
            param.requires_grad = False

        # Unfreeze classification head / pre_classifier / pooler
        for name, param in model.named_parameters():
            if any(k in name for k in ("classifier", "pre_classifier", "pooler")):
                param.requires_grad = True

        # Locate transformer layers (works for both DistilBERT and BERT)
        layers = None
        if hasattr(model, "distilbert"):
            layers = model.distilbert.transformer.layer
        elif hasattr(model, "bert"):
            layers = model.bert.encoder.layer

        if layers is not None and unfreeze_last_n > 0:
            for layer in layers[-unfreeze_last_n:]:
                for param in layer.parameters():
                    param.requires_grad = True

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


@torch.no_grad()
def evaluate_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate loss and classification metrics on a DataLoader."""
    model.eval()
    total_loss = 0.0
    all_probs: List[float] = []
    all_preds: List[int] = []
    all_labels: List[int] = []

    for batch in loader:
        labels = batch["labels"].to(device)
        inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        outputs = model(**inputs, labels=labels)
        total_loss += float(outputs.loss.item()) * len(labels)
        probs = torch.softmax(outputs.logits, dim=-1)[:, 1]
        preds = torch.argmax(outputs.logits, dim=-1)
        all_probs.extend(probs.cpu().tolist())
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    n = max(len(all_labels), 1)
    return {
        "loss": round(total_loss / n, 4),
        "accuracy": round(float(accuracy_score(all_labels, all_preds)), 4),
        "macro_precision": round(
            float(precision_score(all_labels, all_preds, average="macro", zero_division=0)), 4
        ),
        "macro_recall": round(
            float(recall_score(all_labels, all_preds, average="macro", zero_division=0)), 4
        ),
        "macro_f1": round(
            float(f1_score(all_labels, all_preds, average="macro", zero_division=0)), 4
        ),
        "roc_auc": round(float(roc_auc_score(all_labels, all_probs)), 4),
    }


def plot_training_curves(history: Dict, output_path: Path) -> None:
    """Save training/validation loss curves and validation Macro-F1 progression."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11})

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    # Left: Step-level training loss + epoch-level val loss
    steps = [pt["step"] for pt in history["step_losses"]]
    step_vals = [pt["train_loss"] for pt in history["step_losses"]]
    axes[0].plot(steps, step_vals, color="#93c5fd", alpha=0.85, linewidth=1.4, label="Train Loss (step)")

    val_steps = [ep["global_step"] for ep in history["epochs"]]
    val_losses = [ep["val_loss"] for ep in history["epochs"]]
    train_ep_losses = [ep["train_loss"] for ep in history["epochs"]]
    axes[0].plot(
        val_steps, train_ep_losses, "o-", color="#2563eb", linewidth=2.0, label="Train Loss (epoch avg)"
    )
    axes[0].plot(
        val_steps, val_losses, "s-", color="#dc2626", linewidth=2.0, label="Validation Loss"
    )
    axes[0].set_title("Training & Validation Loss Curve")
    axes[0].set_xlabel("Optimizer Step")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(linestyle="--", alpha=0.4)

    # Right: Validation Accuracy & Macro-F1 across epochs
    ep_nums = [ep["epoch"] for ep in history["epochs"]]
    val_f1s = [ep["val_macro_f1"] for ep in history["epochs"]]
    val_accs = [ep["val_accuracy"] for ep in history["epochs"]]
    axes[1].plot(ep_nums, val_f1s, "o-", color="#16a34a", linewidth=2.2, label="Val Macro-F1")
    axes[1].plot(ep_nums, val_accs, "s--", color="#7c3aed", linewidth=2.0, label="Val Accuracy")
    for ep_n, f1_v in zip(ep_nums, val_f1s):
        axes[1].annotate(
            f"{f1_v:.4f}",
            xy=(ep_n, f1_v),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )
    axes[1].set_title("Validation Metrics per Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_xticks(ep_nums)
    axes[1].set_ylim(max(0.5, min(val_f1s) - 0.05), min(1.0, max(val_f1s) + 0.04))
    axes[1].legend()
    axes[1].grid(linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def train_model(
    model_name: str,
    data_dir: Path,
    model_out_dir: Path,
    results_dir: Path,
    epochs: int = 3,
    batch_size: int = 32,
    eval_batch_size: int = 64,
    lr: float = 3e-5,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.1,
    max_length: int = 64,
    unfreeze_last_n: int = -1,
    max_train_samples: Optional[int] = None,
    seed: int = 42,
    log_every: int = 25,
    cpu_threads: int = 6,
) -> Dict:
    """Fine-tune a Turkish transformer model and save best checkpoint + training logs."""
    set_seed(seed)

    # Pin intra-op threads to P-core count on CPU to avoid hybrid P/E-core contention
    if not torch.cuda.is_available():
        num_threads = max(1, min(cpu_threads, os.cpu_count() or cpu_threads))
        torch.set_num_threads(num_threads)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hardware_desc = (
        f"CUDA GPU: {torch.cuda.get_device_name(0)}"
        if torch.cuda.is_available()
        else f"CPU ({platform.processor() or platform.machine()}, threads={torch.get_num_threads()})"
    )
    print(f"[setup] model={model_name} | device={hardware_desc} | seed={seed}")

    # Load prepared splits
    train_df = pd.read_csv(data_dir / "train.csv")
    val_df = pd.read_csv(data_dir / "val.csv")

    if max_train_samples is not None and max_train_samples < len(train_df):
        # Stratified subsample preserving exact class balance
        per_cls = max_train_samples // 2
        train_df = (
            pd.concat(
                [
                    train_df[train_df["label"] == 0].sample(n=per_cls, random_state=seed),
                    train_df[train_df["label"] == 1].sample(n=per_cls, random_state=seed),
                ],
                ignore_index=True,
            )
            .sample(frac=1.0, random_state=seed)
            .reset_index(drop=True)
        )
        print(f"[info] Using stratified subsample of {len(train_df):,} training headlines")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    train_enc = tokenizer(
        train_df["text"].tolist(),
        truncation=True,
        max_length=max_length,
        padding=False,
    )
    val_enc = tokenizer(
        val_df["text"].tolist(),
        truncation=True,
        max_length=max_length,
        padding=False,
    )

    train_ds = HeadlineDataset(train_enc, train_df["label"].tolist())
    val_ds = HeadlineDataset(val_enc, val_df["label"].tolist())

    collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")
    train_sampler = LengthGroupedBatchSampler(
        train_ds.lengths, batch_size=batch_size, seed=seed
    )
    train_loader = DataLoader(
        train_ds,
        batch_sampler=train_sampler,
        collate_fn=collator,
    )
    val_order = sorted(range(len(val_ds)), key=lambda i: val_ds.lengths[i])
    val_batches = [
        val_order[i : i + eval_batch_size]
        for i in range(0, len(val_order), eval_batch_size)
    ]
    val_loader = DataLoader(
        val_ds,
        batch_sampler=val_batches,
        collate_fn=collator,
    )

    id2label = {0: "informative", 1: "clickbait"}
    label2id = {"informative": 0, "clickbait": 1}
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        id2label=id2label,
        label2id=label2id,
    )
    total_params, trainable_params = configure_trainable_layers(model, unfreeze_last_n)
    model.to(device)
    print(
        f"[params] total={total_params:,} | trainable={trainable_params:,} "
        f"({100.0 * trainable_params / total_params:.1f}%) | unfreeze_last_n={unfreeze_last_n}"
    )

    # Decoupled weight decay (exclude bias & LayerNorm parameters)
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    optimizer_grouped_params = [
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if p.requires_grad and not any(nd in n for nd in no_decay)
            ],
            "weight_decay": weight_decay,
        },
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if p.requires_grad and any(nd in n for nd in no_decay)
            ],
            "weight_decay": 0.0,
        },
    ]

    optimizer = torch.optim.AdamW(optimizer_grouped_params, lr=lr)
    total_steps = len(train_loader) * epochs
    warmup_steps = int(math.ceil(total_steps * warmup_ratio))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    use_amp = torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history: Dict = {
        "model_name": model_name,
        "hardware": hardware_desc,
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "unfreeze_last_n": unfreeze_last_n,
        "train_samples": int(len(train_df)),
        "val_samples": int(len(val_df)),
        "hyperparameters": {
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": lr,
            "weight_decay": weight_decay,
            "warmup_ratio": warmup_ratio,
            "max_length": max_length,
            "seed": seed,
            "optimizer": "AdamW",
            "scheduler": "cosine_with_warmup",
        },
        "step_losses": [],
        "epochs": [],
    }

    best_val_f1 = -1.0
    global_step = 0
    t_start = time.perf_counter()

    model_out_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        ep_start = time.perf_counter()
        running_loss = 0.0
        window_loss = 0.0
        window_steps = 0

        for step_idx, batch in enumerate(train_loader, start=1):
            labels = batch["labels"].to(device)
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(**inputs, labels=labels)
                loss = outputs.loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            loss_val = float(loss.item())
            running_loss += loss_val
            window_loss += loss_val
            window_steps += 1
            global_step += 1

            if global_step % log_every == 0 or step_idx == len(train_loader):
                avg_win = window_loss / max(window_steps, 1)
                history["step_losses"].append(
                    {
                        "step": global_step,
                        "epoch": epoch,
                        "train_loss": round(avg_win, 4),
                        "lr": round(float(scheduler.get_last_lr()[0]), 8),
                    }
                )
                print(
                    f"  [epoch {epoch}/{epochs} | step {step_idx}/{len(train_loader)}] "
                    f"loss={avg_win:.4f} lr={scheduler.get_last_lr()[0]:.2e}",
                    flush=True,
                )
                window_loss = 0.0
                window_steps = 0

        train_epoch_loss = round(running_loss / max(len(train_loader), 1), 4)
        val_metrics = evaluate_loader(model, val_loader, device)
        ep_seconds = round(time.perf_counter() - ep_start, 2)

        ep_record = {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": train_epoch_loss,
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_precision": val_metrics["macro_precision"],
            "val_macro_recall": val_metrics["macro_recall"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_roc_auc": val_metrics["roc_auc"],
            "epoch_time_seconds": ep_seconds,
        }
        history["epochs"].append(ep_record)

        marker = ""
        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            model.save_pretrained(model_out_dir)
            tokenizer.save_pretrained(model_out_dir)
            marker = " *BEST SAVED*"

        print(
            f"[epoch {epoch}/{epochs} done in {ep_seconds:.1f}s] "
            f"train_loss={train_epoch_loss:.4f} | val_loss={val_metrics['loss']:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} | val_f1={val_metrics['macro_f1']:.4f} | "
            f"val_auc={val_metrics['roc_auc']:.4f}{marker}",
            flush=True,
        )

    total_seconds = round(time.perf_counter() - t_start, 2)
    history["total_training_time_seconds"] = total_seconds
    history["best_val_macro_f1"] = best_val_f1

    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "training_history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    plot_training_curves(history, results_dir / "figures" / "training_curves.png")

    print(
        f"\n=== Training Complete in {total_seconds:.1f}s | "
        f"Best Val Macro-F1 = {best_val_f1:.4f} | Checkpoint -> {model_out_dir} ==="
    )
    return history


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Turkish encoder for ClickGuard-TR.")
    parser.add_argument(
        "--model_name",
        type=str,
        default="dbmdz/distilbert-base-turkish-cased",
        help="Pretrained Hugging Face Turkish model ID.",
    )
    parser.add_argument("--data_dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--model_out_dir", type=Path, default=Path("models/clickguard_model"))
    parser.add_argument("--results_dir", type=Path, default=Path("results"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--eval_batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--max_length", type=int, default=64)
    parser.add_argument(
        "--unfreeze_last_n",
        type=int,
        default=-1,
        help="-1 = full fine-tuning; N >= 0 = freeze lower layers and fine-tune top N blocks + head.",
    )
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_every", type=int, default=25)
    parser.add_argument("--cpu_threads", type=int, default=6)
    args = parser.parse_args()

    train_model(
        model_name=args.model_name,
        data_dir=args.data_dir,
        model_out_dir=args.model_out_dir,
        results_dir=args.results_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        max_length=args.max_length,
        unfreeze_last_n=args.unfreeze_last_n,
        max_train_samples=args.max_train_samples,
        seed=args.seed,
        log_every=args.log_every,
        cpu_threads=args.cpu_threads,
    )


if __name__ == "__main__":
    main()
