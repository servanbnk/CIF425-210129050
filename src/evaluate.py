"""
Evaluation, baseline comparison, and error analysis for ClickGuard-TR.

Evaluates the fine-tuned Turkish transformer checkpoint on:
    1. In-domain test split (`data/processed/test.csv`)
    2. Optional external out-of-distribution test file (`--external_file`)

Outputs saved under `results/`:
    - `test_metrics.json`: Full metrics, per-class scores, confusion matrix, per-source breakdown
    - `error_analysis.csv` & `error_analysis.md`: Highest-confidence False Positives and False Negatives
    - `figures/confusion_matrix_comparison.png`: Baseline vs. Fine-tuned Transformer confusion matrices
    - `figures/model_comparison_metrics.png`: Side-by-side metric comparison chart

Usage:
    python src/evaluate.py --model_path models/clickguard_model --test_file data/processed/test.csv
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@torch.no_grad()
def predict_texts(
    model: torch.nn.Module,
    tokenizer,
    texts: List[str],
    device: torch.device,
    batch_size: int = 64,
    max_length: int = 64,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run batched inference and return `(predicted_labels, clickbait_probabilities)`."""
    model.eval()
    probs_all: List[float] = []
    preds_all: List[int] = []

    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        enc = tokenizer(
            chunk,
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        logits = model(**enc).logits
        probs = torch.softmax(logits, dim=-1)[:, 1]
        preds = torch.argmax(logits, dim=-1)
        probs_all.extend(probs.cpu().tolist())
        preds_all.extend(preds.cpu().tolist())

    return np.array(preds_all, dtype=int), np.array(probs_all, dtype=float)


def compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray
) -> Dict:
    """Compute comprehensive binary classification metrics."""
    cm = confusion_matrix(y_true, y_pred).tolist()
    report = classification_report(
        y_true,
        y_pred,
        target_names=["informative", "clickbait"],
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(
            float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "macro_recall": round(
            float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "macro_f1": round(
            float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "confusion_matrix": cm,
        "per_class": {
            cls: {
                "precision": round(float(report[cls]["precision"]), 4),
                "recall": round(float(report[cls]["recall"]), 4),
                "f1": round(float(report[cls]["f1-score"]), 4),
                "support": int(report[cls]["support"]),
            }
            for cls in ("informative", "clickbait")
        },
    }


def plot_confusion_matrices(
    transformer_cm: List[List[int]],
    baseline_cm: Optional[List[List[int]]],
    output_path: Path,
) -> None:
    """Plot confusion matrix for fine-tuned transformer (and baseline side-by-side if present)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11})

    panels = [("Fine-Tuned Transformer", np.array(transformer_cm))]
    if baseline_cm is not None:
        panels.insert(0, ("TF-IDF + Logistic Regression (Baseline)", np.array(baseline_cm)))

    fig, axes = plt.subplots(1, len(panels), figsize=(5.6 * len(panels), 4.8))
    if len(panels) == 1:
        axes = [axes]

    labels = ["Informative (0)", "Clickbait (1)"]
    for ax, (title, cm) in zip(axes, panels):
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.set_title(title)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(labels)
        ax.set_yticklabels(labels)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")

        thresh = cm.max() / 2.0
        total = cm.sum()
        for i in range(2):
            for j in range(2):
                pct = 100.0 * cm[i, j] / max(total, 1)
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]:,}\n({pct:.1f}%)",
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontweight="bold",
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_metric_comparison(
    transformer_metrics: Dict,
    baseline_metrics: Dict,
    output_path: Path,
) -> None:
    """Bar chart comparing Baseline vs. Fine-tuned Transformer on test metrics."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11})

    metric_keys = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "roc_auc"]
    metric_labels = ["Accuracy", "Macro Prec.", "Macro Recall", "Macro F1", "ROC-AUC"]

    base_vals = [baseline_metrics[k] for k in metric_keys]
    tr_vals = [transformer_metrics[k] for k in metric_keys]

    x = np.arange(len(metric_keys))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    b1 = ax.bar(x - width / 2, base_vals, width, label="TF-IDF + LogReg (Baseline)", color="#64748b")
    b2 = ax.bar(x + width / 2, tr_vals, width, label="Fine-Tuned Transformer", color="#2563eb")

    ax.set_title("In-Domain Test Set Performance: Baseline vs. Fine-Tuned Transformer")
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylabel("Score")
    ax.set_ylim(max(0.5, min(base_vals + tr_vals) - 0.08), 1.02)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.4f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def write_error_analysis(
    df: pd.DataFrame,
    preds: np.ndarray,
    probs: np.ndarray,
    results_dir: Path,
    top_k: int = 12,
) -> Dict:
    """Save CSV and Markdown error analysis highlighting confident mistakes."""
    err_df = df.copy()
    err_df["pred_label"] = preds
    err_df["clickbait_prob"] = np.round(probs, 4)
    err_df["is_error"] = err_df["label"] != err_df["pred_label"]

    fp = (
        err_df[(err_df["label"] == 0) & (err_df["pred_label"] == 1)]
        .sort_values("clickbait_prob", ascending=False)
        .head(top_k)
    )
    fn = (
        err_df[(err_df["label"] == 1) & (err_df["pred_label"] == 0)]
        .sort_values("clickbait_prob", ascending=True)
        .head(top_k)
    )

    mistakes_df = pd.concat([fp, fn], ignore_index=True)
    mistakes_df.to_csv(results_dir / "error_analysis.csv", index=False, encoding="utf-8")

    lines = [
        "# Error Analysis — Fine-Tuned Transformer (Test Split)",
        "",
        f"- Total Test Samples: **{len(err_df):,}**",
        f"- Total Errors: **{int(err_df['is_error'].sum()):,}** ({100.0 * err_df['is_error'].mean():.2f}%)",
        f"- False Positives (Informative predicted as Clickbait): **{int(((err_df['label'] == 0) & (err_df['pred_label'] == 1)).sum()):,}**",
        f"- False Negatives (Clickbait predicted as Informative): **{int(((err_df['label'] == 1) & (err_df['pred_label'] == 0)).sum()):,}**",
        "",
        "## Top Confident False Positives (True = Informative `0`, Predicted = Clickbait `1`)",
        "",
        "| P(Clickbait) | Source | Headline |",
        "| ---: | :--- | :--- |",
    ]
    for _, row in fp.head(8).iterrows():
        src = row["source"] if "source" in row else "-"
        txt = str(row["text"]).replace("|", "\\|")
        lines.append(f"| {row['clickbait_prob']:.4f} | `{src}` | {txt} |")

    lines += [
        "",
        "## Top Confident False Negatives (True = Clickbait `1`, Predicted = Informative `0`)",
        "",
        "| P(Clickbait) | Source | Headline |",
        "| ---: | :--- | :--- |",
    ]
    for _, row in fn.head(8).iterrows():
        src = row["source"] if "source" in row else "-"
        txt = str(row["text"]).replace("|", "\\|")
        lines.append(f"| {row['clickbait_prob']:.4f} | `{src}` | {txt} |")

    (results_dir / "error_analysis.md").write_text("\n".join(lines), encoding="utf-8")

    return {
        "total_errors": int(err_df["is_error"].sum()),
        "error_rate": round(float(err_df["is_error"].mean()), 4),
        "false_positives": int(((err_df["label"] == 0) & (err_df["pred_label"] == 1)).sum()),
        "false_negatives": int(((err_df["label"] == 1) & (err_df["pred_label"] == 0)).sum()),
    }


def evaluate_model(
    model_path: str,
    test_file: Path,
    results_dir: Path,
    external_file: Optional[Path] = None,
    batch_size: int = 64,
    max_length: int = 64,
) -> Dict:
    """Evaluate trained transformer on test split (and optional external dataset)."""
    if not torch.cuda.is_available():
        torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path).to(device)

    test_df = pd.read_csv(test_file)
    t0 = time.perf_counter()
    preds, probs = predict_texts(
        model, tokenizer, test_df["text"].tolist(), device, batch_size=batch_size, max_length=max_length
    )
    infer_seconds = round(time.perf_counter() - t0, 2)

    test_metrics = compute_metrics(test_df["label"].to_numpy(), preds, probs)
    per_source: Dict[str, Dict] = {}
    if "source" in test_df.columns:
        for src, grp in test_df.groupby("source", sort=True):
            idx = grp.index.to_numpy()
            per_source[src] = {
                "count": int(len(grp)),
                "true_label": int(grp["label"].iloc[0]),
                "accuracy": round(float(accuracy_score(grp["label"], preds[idx])), 4),
            }

    results_dir.mkdir(parents=True, exist_ok=True)
    err_summary = write_error_analysis(test_df, preds, probs, results_dir)

    # Save raw test predictions
    pred_out = test_df.copy()
    pred_out["pred_label"] = preds
    pred_out["clickbait_prob"] = np.round(probs, 4)
    pred_out.to_csv(results_dir / "transformer_test_predictions.csv", index=False, encoding="utf-8")

    # Compare with baseline if available
    baseline_path = results_dir / "baseline_metrics.json"
    baseline_cm = None
    baseline_test_metrics = None
    if baseline_path.exists():
        bdata = json.loads(baseline_path.read_text(encoding="utf-8"))
        baseline_test_metrics = bdata["test_metrics"]
        baseline_cm = baseline_test_metrics["confusion_matrix"]
        plot_metric_comparison(
            test_metrics,
            baseline_test_metrics,
            results_dir / "figures" / "model_comparison_metrics.png",
        )

    plot_confusion_matrices(
        test_metrics["confusion_matrix"],
        baseline_cm,
        results_dir / "figures" / "confusion_matrix_comparison.png",
    )

    output: Dict = {
        "model_path": str(model_path),
        "test_file": str(test_file.as_posix()),
        "inference_time_seconds": infer_seconds,
        "ms_per_headline": round(1000.0 * infer_seconds / max(len(test_df), 1), 2),
        "test_metrics": test_metrics,
        "test_per_source": per_source,
        "error_summary": err_summary,
    }

    if external_file is not None and external_file.exists():
        ext_df = pd.read_csv(external_file)
        ext_preds, ext_probs = predict_texts(
            model,
            tokenizer,
            ext_df["text"].tolist(),
            device,
            batch_size=batch_size,
            max_length=max_length,
        )
        output["external_test_file"] = str(external_file.as_posix())
        output["external_metrics"] = compute_metrics(
            ext_df["label"].to_numpy(), ext_preds, ext_probs
        )

    (results_dir / "test_metrics.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n=== Fine-Tuned Transformer Test Evaluation ===")
    print(
        f"  Test Split ({len(test_df):,} rows, {output['ms_per_headline']} ms/headline): "
        f"Acc={test_metrics['accuracy']:.4f} | Prec={test_metrics['macro_precision']:.4f} | "
        f"Rec={test_metrics['macro_recall']:.4f} | Macro-F1={test_metrics['macro_f1']:.4f} | "
        f"ROC-AUC={test_metrics['roc_auc']:.4f}"
    )
    if baseline_test_metrics is not None:
        delta_f1 = test_metrics["macro_f1"] - baseline_test_metrics["macro_f1"]
        print(f"  Gain over TF-IDF Baseline Macro-F1: {delta_f1:+.4f}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ClickGuard-TR transformer model.")
    parser.add_argument("--model_path", type=str, default="models/clickguard_model")
    parser.add_argument("--test_file", type=Path, default=Path("data/processed/test.csv"))
    parser.add_argument("--external_file", type=Path, default=None)
    parser.add_argument("--results_dir", type=Path, default=Path("results"))
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--max_length", type=int, default=64)
    args = parser.parse_args()

    evaluate_model(
        model_path=args.model_path,
        test_file=args.test_file,
        results_dir=args.results_dir,
        external_file=args.external_file,
        batch_size=args.batch_size,
        max_length=args.max_length,
    )


if __name__ == "__main__":
    main()
