"""
Baseline classifier for ClickGuard-TR: TF-IDF (word 1-2 grams) + Logistic Regression.

Purpose:
    Establish a strong, fast, interpretable statistical benchmark against which
    our fine-tuned Turkish transformer model (DistilBERTurk / BERTurk) is compared.

Usage:
    python src/baseline.py --data_dir data/processed --results_dir results --seed 42
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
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
from sklearn.pipeline import Pipeline

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.text_cleaning import turkish_lower


def compute_binary_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray
) -> Dict:
    """Compute standard binary classification metrics for clickbait detection."""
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


def extract_top_features(pipeline: Pipeline, top_k: int = 15) -> Dict[str, List[Dict]]:
    """Extract highest-weighted clickbait and informative n-grams for interpretability."""
    vec: TfidfVectorizer = pipeline.named_steps["tfidf"]
    clf: LogisticRegression = pipeline.named_steps["clf"]
    feature_names = np.array(vec.get_feature_names_out())
    coefs = clf.coef_[0]

    top_click_idx = np.argsort(coefs)[-top_k:][::-1]
    top_info_idx = np.argsort(coefs)[:top_k]

    return {
        "top_clickbait_ngrams": [
            {"feature": str(feature_names[i]), "weight": round(float(coefs[i]), 4)}
            for i in top_click_idx
        ],
        "top_informative_ngrams": [
            {"feature": str(feature_names[i]), "weight": round(float(coefs[i]), 4)}
            for i in top_info_idx
        ],
    }


def run_baseline(
    data_dir: Path,
    results_dir: Path,
    model_dir: Path,
    seed: int = 42,
    max_features: int = 25000,
    c_reg: float = 2.0,
) -> Dict:
    """Train and evaluate the TF-IDF + Logistic Regression baseline."""
    train_df = pd.read_csv(data_dir / "train.csv")
    val_df = pd.read_csv(data_dir / "val.csv")
    test_df = pd.read_csv(data_dir / "test.csv")

    t0 = time.perf_counter()
    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    preprocessor=turkish_lower,
                    ngram_range=(1, 2),
                    max_features=max_features,
                    min_df=3,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=c_reg,
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
        ]
    )

    pipeline.fit(train_df["text"], train_df["label"])
    train_seconds = round(time.perf_counter() - t0, 2)

    val_prob = pipeline.predict_proba(val_df["text"])[:, 1]
    val_pred = (val_prob >= 0.5).astype(int)
    val_metrics = compute_binary_metrics(val_df["label"].to_numpy(), val_pred, val_prob)

    test_prob = pipeline.predict_proba(test_df["text"])[:, 1]
    test_pred = (test_prob >= 0.5).astype(int)
    test_metrics = compute_binary_metrics(test_df["label"].to_numpy(), test_pred, test_prob)

    # Per-source accuracy breakdown on test set
    per_source: Dict[str, Dict] = {}
    for src, grp in test_df.groupby("source", sort=True):
        idx = grp.index.to_numpy()
        per_source[src] = {
            "count": int(len(grp)),
            "true_label": int(grp["label"].iloc[0]),
            "accuracy": round(float(accuracy_score(grp["label"], test_pred[idx])), 4),
        }

    output = {
        "model": "TF-IDF (1-2 grams) + Logistic Regression",
        "config": {
            "max_features": max_features,
            "ngram_range": [1, 2],
            "min_df": 3,
            "sublinear_tf": True,
            "C": c_reg,
            "class_weight": "balanced",
            "seed": seed,
        },
        "train_time_seconds": train_seconds,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "test_per_source": per_source,
        "interpretability": extract_top_features(pipeline, top_k=15),
    }

    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "baseline_metrics.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_dir / "baseline_tfidf_logreg.joblib")

    # Save test predictions for side-by-side error comparison with transformer
    pred_df = test_df.copy()
    pred_df["pred_label"] = test_pred
    pred_df["clickbait_prob"] = np.round(test_prob, 4)
    pred_df.to_csv(results_dir / "baseline_test_predictions.csv", index=False, encoding="utf-8")

    print("\n=== Baseline (TF-IDF + Logistic Regression) Results ===")
    print(f"  Train time : {train_seconds:.2f}s")
    print(
        f"  Val  Split : Acc={val_metrics['accuracy']:.4f} | "
        f"Macro-F1={val_metrics['macro_f1']:.4f} | ROC-AUC={val_metrics['roc_auc']:.4f}"
    )
    print(
        f"  Test Split : Acc={test_metrics['accuracy']:.4f} | "
        f"Macro-F1={test_metrics['macro_f1']:.4f} | ROC-AUC={test_metrics['roc_auc']:.4f}"
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate TF-IDF baseline.")
    parser.add_argument("--data_dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--results_dir", type=Path, default=Path("results"))
    parser.add_argument("--model_dir", type=Path, default=Path("models"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_features", type=int, default=25000)
    parser.add_argument("--c_reg", type=float, default=2.0)
    args = parser.parse_args()

    run_baseline(
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        model_dir=args.model_dir,
        seed=args.seed,
        max_features=args.max_features,
        c_reg=args.c_reg,
    )


if __name__ == "__main__":
    main()
