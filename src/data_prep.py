"""
End-to-end data preparation pipeline for ClickGuard-TR (Checkpoint 2).

Pipeline stages:
    1. Download raw ClickbaitTR CSV files (if not already present in `data/raw/`).
    2. Load and unify schemas (`text`, `label`, `source`, `created_at`).
    3. Drop rows with missing/null text.
    4. Clean, normalize typography/Turkish Unicode, strip URLs/RTs, and anonymize PII (KVKK).
    5. Filter degenerate/noisy headlines (< 15 characters or < 3 words).
    6. Resolve cross-class label conflicts and remove exact canonical duplicates.
    7. Remove near-duplicates (word Jaccard similarity >= 0.85) via inverted token indexing
       to prevent paraphrased/re-shared headline leakage across splits.
    8. Create deterministic stratified 80 / 10 / 10 train / val / test splits (seed=42)
       stratified jointly on `(label, source)`.
    9. Run automated cross-split leakage assertions.
   10. Save processed splits (`data/processed/`), committed sample (`data/sample_headlines.csv`),
       summary statistics (`results/data_stats.json`, `results/data_summary.md`), and
       exploratory distribution charts (`results/figures/`).

Usage:
    python src/data_prep.py --raw_dir data/raw --output_dir data/processed --seed 42
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Allow running either as `python src/data_prep.py` or `python -m src.data_prep`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.download_data import download_clickbaittr
from src.text_cleaning import (
    clean_headline,
    compute_cleaning_diagnostics,
    make_canonical_key,
    tokenize_for_similarity,
    trace_cleaning_steps,
)

SOURCE_SPECS: List[Tuple[str, int, str]] = [
    ("diken", 0, "diken_non-clickbait.csv"),
    ("evrensel", 0, "evrensel_non-clickbait.csv"),
    ("limon", 1, "limon_clickbait.csv"),
    ("spoiler", 1, "spoiler_clickbait.csv"),
]

LABEL_NAMES = {0: "informative", 1: "clickbait"}


def load_raw_datasets(raw_dir: Path) -> Tuple[pd.DataFrame, Dict[str, Dict]]:
    """Load the four ClickbaitTR CSVs and record per-source raw diagnostics."""
    frames: List[pd.DataFrame] = []
    source_raw_info: Dict[str, Dict] = {}

    for source_name, label, filename in SOURCE_SPECS:
        csv_path = raw_dir / filename
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Missing raw file {csv_path}. Run data/download_data.py first."
            )
        df = pd.read_csv(csv_path)
        null_text_count = int(df["full_text"].isna().sum())
        source_raw_info[source_name] = {
            "filename": filename,
            "label": label,
            "label_name": LABEL_NAMES[label],
            "raw_rows": int(len(df)),
            "null_text_rows": null_text_count,
            "valid_text_rows": int(len(df) - null_text_count),
            "raw_artifacts": compute_cleaning_diagnostics(df["full_text"]),
        }

        sub = pd.DataFrame(
            {
                "raw_text": df["full_text"],
                "label": label,
                "label_name": LABEL_NAMES[label],
                "source": source_name,
                "created_at": df["created_at"] if "created_at" in df.columns else None,
            }
        )
        frames.append(sub)

    combined = pd.concat(frames, ignore_index=True)
    return combined, source_raw_info


def remove_near_duplicates(
    df: pd.DataFrame, threshold: float = 0.85
) -> Tuple[pd.DataFrame, int]:
    """
    Remove near-duplicate headlines using token Jaccard similarity >= `threshold`.

    Efficiency optimization:
    For two sets A and B to have Jaccard(A, B) >= t, their sizes must satisfy
    `min(|A|, |B|) / max(|A|, |B|) >= t`, and they must share at least one of the
    first `|A| - ceil(t * |A|) + 1` rarest/sorted tokens (prefix filtering).
    This makes exact Jaccard near-duplicate detection over ~45k headlines finish in
    just a few seconds while remaining 100% deterministic.
    """
    token_sets: List[frozenset[str]] = [
        frozenset(tokenize_for_similarity(k)) for k in df["canonical_key"]
    ]

    # Compute document frequency so we index on the rarest tokens (prefix filtering)
    doc_freq: Dict[str, int] = defaultdict(int)
    for tset in token_sets:
        for tok in tset:
            doc_freq[tok] += 1

    inverted_index: Dict[str, List[int]] = defaultdict(list)
    keep_mask = np.ones(len(df), dtype=bool)
    removed_count = 0

    for idx, tset in enumerate(token_sets):
        size_a = len(tset)
        if size_a < 3:
            continue

        # Sort tokens by rarity for prefix filtering
        ordered_tokens = sorted(tset, key=lambda t: (doc_freq[t], t))
        min_overlap = int(np.ceil(threshold * size_a))
        prefix_len = max(1, size_a - min_overlap + 1)
        prefix_tokens = ordered_tokens[:prefix_len]

        # Collect candidate previously-kept indices sharing at least one prefix token
        candidates = set()
        for tok in prefix_tokens:
            for cand_idx in inverted_index.get(tok, ()):
                candidates.add(cand_idx)

        is_near_dup = False
        for cand_idx in candidates:
            other = token_sets[cand_idx]
            size_b = len(other)
            # Fast size-ratio bound before computing set intersection
            if min(size_a, size_b) / max(size_a, size_b) < threshold:
                continue
            inter = len(tset.intersection(other))
            union = size_a + size_b - inter
            if union > 0 and (inter / union) >= threshold:
                is_near_dup = True
                break

        if is_near_dup:
            keep_mask[idx] = False
            removed_count += 1
        else:
            for tok in prefix_tokens:
                inverted_index[tok].append(idx)

    return df.loc[keep_mask].reset_index(drop=True), removed_count


def stratified_split(
    df: pd.DataFrame,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Deterministic stratified 3-way split on `(label, source)` using NumPy RNG.
    Guarantees consistent class and source proportions across train/val/test.
    """
    rng = np.random.default_rng(seed)
    train_indices: List[int] = []
    val_indices: List[int] = []
    test_indices: List[int] = []

    strata = df["label"].astype(str) + "__" + df["source"].astype(str)
    for _, group_idx in df.groupby(strata, sort=True).groups.items():
        idx_arr = np.array(list(group_idx))
        rng.shuffle(idx_arr)
        n = len(idx_arr)
        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))
        train_indices.extend(idx_arr[:n_train].tolist())
        val_indices.extend(idx_arr[n_train : n_train + n_val].tolist())
        test_indices.extend(idx_arr[n_train + n_val :].tolist())

    # Final shuffle within each split so rows are not grouped by source
    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    rng.shuffle(test_indices)

    cols = ["text", "label", "label_name", "source", "canonical_key"]
    train_df = df.loc[train_indices, cols].reset_index(drop=True)
    val_df = df.loc[val_indices, cols].reset_index(drop=True)
    test_df = df.loc[test_indices, cols].reset_index(drop=True)
    return train_df, val_df, test_df


def verify_no_leakage(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame
) -> Dict[str, int]:
    """Assert zero canonical text overlap between train, validation, and test splits."""
    train_keys = set(train_df["canonical_key"])
    val_keys = set(val_df["canonical_key"])
    test_keys = set(test_df["canonical_key"])

    overlap_tv = len(train_keys & val_keys)
    overlap_tt = len(train_keys & test_keys)
    overlap_vt = len(val_keys & test_keys)

    if overlap_tv or overlap_tt or overlap_vt:
        raise AssertionError(
            f"Data leakage detected! Overlaps: train-val={overlap_tv}, "
            f"train-test={overlap_tt}, val-test={overlap_vt}"
        )

    return {
        "train_val_overlap": overlap_tv,
        "train_test_overlap": overlap_tt,
        "val_test_overlap": overlap_vt,
    }


def compute_length_stats(texts: pd.Series) -> Dict[str, float]:
    """Compute character and word length summary statistics."""
    char_lens = texts.str.len()
    word_lens = texts.str.split().str.len()
    return {
        "char_min": int(char_lens.min()),
        "char_mean": round(float(char_lens.mean()), 2),
        "char_median": float(char_lens.median()),
        "char_p95": float(np.percentile(char_lens, 95)),
        "char_max": int(char_lens.max()),
        "word_min": int(word_lens.min()),
        "word_mean": round(float(word_lens.mean()), 2),
        "word_median": float(word_lens.median()),
        "word_p95": float(np.percentile(word_lens, 95)),
        "word_max": int(word_lens.max()),
    }


def select_before_after_examples(raw_df: pd.DataFrame) -> List[Dict]:
    """Pick representative real examples illustrating every preprocessing rule."""
    valid = raw_df.dropna(subset=["raw_text"]).copy()
    valid["raw_text"] = valid["raw_text"].astype(str)

    patterns = [
        (
            "Curly quotes + Diken URL truncation ellipsis",
            (valid["source"] == "diken")
            & valid["raw_text"].str.contains("’")
            & valid["raw_text"].str.contains(r"https?://.*…", regex=True),
        ),
        (
            "Retweet prefix + @mention (KVKK) + truncated https…",
            (valid["source"] == "evrensel")
            & valid["raw_text"].str.contains(r"^RT\s+@", regex=True),
        ),
        (
            "Hashtags + multiple Twitter short URLs",
            (valid["source"] == "limon")
            & valid["raw_text"].str.contains(r"#\w+", regex=True)
            & valid["raw_text"].str.contains(r"https?://", regex=True),
        ),
        (
            "Wrapping quotes + trailing dash + short URL",
            (valid["source"] == "spoiler")
            & valid["raw_text"].str.contains(r" - https?://|^'.*'", regex=True),
        ),
    ]

    examples: List[Dict] = []
    for title, mask in patterns:
        subset = valid.loc[mask]
        if subset.empty:
            continue
        row = subset.iloc[0]
        trace = trace_cleaning_steps(row["raw_text"])
        examples.append(
            {
                "case": title,
                "source": row["source"],
                "label": int(row["label"]),
                "label_name": row["label_name"],
                "raw": row["raw_text"],
                "cleaned": clean_headline(row["raw_text"]),
                "steps": [{"step": k, "text": v} for k, v in trace],
            }
        )
    return examples


def save_eda_plots(
    clean_df: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    figures_dir: Path,
) -> None:
    """Generate clean, publication-ready EDA figures for Checkpoint 2 and the report."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11})

    # Figure 1: Class balance by split and by news source
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    splits = ["Train (80%)", "Validation (10%)", "Test (10%)"]
    info_counts = [
        int((train_df["label"] == 0).sum()),
        int((val_df["label"] == 0).sum()),
        int((test_df["label"] == 0).sum()),
    ]
    click_counts = [
        int((train_df["label"] == 1).sum()),
        int((val_df["label"] == 1).sum()),
        int((test_df["label"] == 1).sum()),
    ]
    x = np.arange(len(splits))
    width = 0.36
    b1 = axes[0].bar(x - width / 2, info_counts, width, label="Informative (0)", color="#2563eb")
    b2 = axes[0].bar(x + width / 2, click_counts, width, label="Clickbait (1)", color="#dc2626")
    axes[0].set_title("Class Distribution Across Stratified Splits")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(splits)
    axes[0].set_ylabel("Number of Headlines")
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].annotate(
                f"{h:,}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    source_order = ["diken", "evrensel", "limon", "spoiler"]
    source_counts = [int((clean_df["source"] == s).sum()) for s in source_order]
    source_colors = ["#2563eb", "#60a5fa", "#dc2626", "#f87171"]
    bars_src = axes[1].bar(source_order, source_counts, color=source_colors)
    axes[1].set_title("Cleaned Dataset Composition by Source")
    axes[1].set_xlabel("Source Outlet (Blue = Informative, Red = Clickbait)")
    axes[1].set_ylabel("Number of Headlines")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    for bar in bars_src:
        h = bar.get_height()
        axes[1].annotate(
            f"{h:,}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()
    fig.savefig(figures_dir / "class_and_source_distribution.png", dpi=160)
    plt.close(fig)

    # Figure 2: Headline character and word length distributions by class
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    info_texts = clean_df.loc[clean_df["label"] == 0, "text"]
    click_texts = clean_df.loc[clean_df["label"] == 1, "text"]

    axes[0].hist(
        info_texts.str.len(),
        bins=35,
        range=(0, 200),
        alpha=0.55,
        label=f"Informative (mean={info_texts.str.len().mean():.1f})",
        color="#2563eb",
        density=True,
    )
    axes[0].hist(
        click_texts.str.len(),
        bins=35,
        range=(0, 200),
        alpha=0.55,
        label=f"Clickbait (mean={click_texts.str.len().mean():.1f})",
        color="#dc2626",
        density=True,
    )
    axes[0].set_title("Headline Character Length Distribution")
    axes[0].set_xlabel("Characters")
    axes[0].set_ylabel("Density")
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    axes[1].hist(
        info_texts.str.split().str.len(),
        bins=28,
        range=(0, 30),
        alpha=0.55,
        label=f"Informative (mean={info_texts.str.split().str.len().mean():.1f})",
        color="#2563eb",
        density=True,
    )
    axes[1].hist(
        click_texts.str.split().str.len(),
        bins=28,
        range=(0, 30),
        alpha=0.55,
        label=f"Clickbait (mean={click_texts.str.split().str.len().mean():.1f})",
        color="#dc2626",
        density=True,
    )
    axes[1].set_title("Headline Word Count Distribution")
    axes[1].set_xlabel("Words")
    axes[1].set_ylabel("Density")
    axes[1].legend()
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(figures_dir / "headline_length_distribution.png", dpi=160)
    plt.close(fig)


def write_markdown_summary(stats: Dict, output_path: Path) -> None:
    """Write a readable Markdown summary of Checkpoint 2 data statistics."""
    lines = [
        "# Checkpoint 2 — Data Preparation Statistics Summary",
        "",
        "## 1. Pipeline Filtering & Deduplication Log",
        "",
        "| Stage | Rows Remaining | Rows Removed | Notes |",
        "| :--- | ---: | ---: | :--- |",
    ]
    for stage in stats["pipeline_stages"]:
        lines.append(
            f"| {stage['stage']} | {stage['remaining']:,} | {stage['removed']:,} | {stage['notes']} |"
        )

    lines += [
        "",
        "## 2. Final Split Sizes & Class Balance",
        "",
        "| Split | Total | Informative (0) | Clickbait (1) | Clickbait Ratio |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for split_name, info in stats["splits"].items():
        lines.append(
            f"| {split_name.capitalize()} | {info['total']:,} | "
            f"{info['informative']:,} | {info['clickbait']:,} | "
            f"{info['clickbait_ratio'] * 100:.2f}% |"
        )

    lines += [
        "",
        "## 3. Headline Length Statistics (Cleaned Dataset)",
        "",
        "| Subset | Char Mean | Char Median | Char P95 | Char Max | Word Mean | Word Median | Word P95 | Word Max |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for subset_name, ls in stats["length_stats"].items():
        lines.append(
            f"| {subset_name} | {ls['char_mean']} | {ls['char_median']:.0f} | "
            f"{ls['char_p95']:.0f} | {ls['char_max']} | {ls['word_mean']} | "
            f"{ls['word_median']:.0f} | {ls['word_p95']:.0f} | {ls['word_max']} |"
        )

    lines += [
        "",
        "## 4. Cross-Split Leakage Verification",
        "",
        f"- Train ∩ Validation canonical overlap: **{stats['leakage_check']['train_val_overlap']}**",
        f"- Train ∩ Test canonical overlap: **{stats['leakage_check']['train_test_overlap']}**",
        f"- Validation ∩ Test canonical overlap: **{stats['leakage_check']['val_test_overlap']}**",
        "",
        "## 5. Before / After Cleaning Examples",
        "",
    ]
    for ex in stats["before_after_examples"]:
        lines.append(f"### {ex['case']} (`{ex['source']}`, label=`{ex['label_name']}`)")
        lines.append(f"- **Before:** `{ex['raw']}`")
        lines.append(f"- **After:** `{ex['cleaned']}`")
        lines.append("")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")


def run_pipeline(
    raw_dir: Path,
    output_dir: Path,
    sample_path: Path,
    stats_dir: Path,
    seed: int = 42,
    near_dup_threshold: float = 0.85,
    sample_size: int = 200,
) -> Dict:
    """Execute the full Checkpoint 2 data collection and preparation pipeline."""
    # Step 1: Ensure raw data is downloaded
    download_clickbaittr(raw_dir, force=False)

    # Step 2: Load all raw CSV files
    raw_df, source_raw_info = load_raw_datasets(raw_dir)
    n_raw = len(raw_df)
    pipeline_stages = [
        {
            "stage": "0. Raw combined CSVs",
            "remaining": n_raw,
            "removed": 0,
            "notes": "4 ClickbaitTR files (diken, evrensel, limon, spoiler)",
        }
    ]

    # Collect step-by-step before/after examples before dropping columns
    before_after_examples = select_before_after_examples(raw_df)

    # Step 3: Drop missing/null text rows
    df = raw_df.dropna(subset=["raw_text"]).copy()
    df["raw_text"] = df["raw_text"].astype(str)
    n_after_null = len(df)
    pipeline_stages.append(
        {
            "stage": "1. Drop missing/null text",
            "remaining": n_after_null,
            "removed": n_raw - n_after_null,
            "notes": "All 6,768 missing rows came from blank trailing lines in evrensel_non-clickbait.csv",
        }
    )

    # Step 3b: Drop conversational Twitter replies starting with `@user` (not news headlines)
    is_reply_mask = df["raw_text"].str.lstrip().str.startswith("@")
    df = df.loc[~is_reply_mask].reset_index(drop=True)
    n_after_replies = len(df)
    pipeline_stages.append(
        {
            "stage": "2. Drop conversational Twitter @replies",
            "remaining": n_after_replies,
            "removed": n_after_null - n_after_replies,
            "notes": "Removed direct follower replies (421 in limon, 13 in evrensel) that are not news headlines",
        }
    )

    # Step 4: Clean, normalize, and KVKK-anonymize
    df["text"] = df["raw_text"].map(clean_headline)
    df["canonical_key"] = df["text"].map(make_canonical_key)

    # Step 5: Filter empty / too-short headlines (< 15 chars or < 3 words)
    valid_len_mask = (df["text"].str.len() >= 15) & (df["text"].str.split().str.len() >= 3)
    df = df.loc[valid_len_mask].reset_index(drop=True)
    n_after_len = len(df)
    pipeline_stages.append(
        {
            "stage": "3. Clean & filter short/noisy (<15 chars or <3 words)",
            "remaining": n_after_len,
            "removed": n_after_replies - n_after_len,
            "notes": "Removed URL-only tweets, fragments, and non-headline stubs",
        }
    )

    # Step 6a: Detect and drop cross-class label conflicts (same canonical text with both 0 & 1)
    label_nunique = df.groupby("canonical_key")["label"].transform("nunique")
    conflict_mask = label_nunique > 1
    n_conflict_rows = int(conflict_mask.sum())
    df = df.loc[~conflict_mask].reset_index(drop=True)
    n_after_conflict = len(df)
    pipeline_stages.append(
        {
            "stage": "4. Remove cross-class label conflicts",
            "remaining": n_after_conflict,
            "removed": n_conflict_rows,
            "notes": "Dropped ambiguous headlines appearing in both clickbait and non-clickbait sources",
        }
    )

    # Step 6b: Drop exact duplicates on Turkish-aware canonical key
    df = df.drop_duplicates(subset=["canonical_key"], keep="first").reset_index(drop=True)
    n_after_exact = len(df)
    pipeline_stages.append(
        {
            "stage": "5. Exact deduplication (Turkish-aware canonical key)",
            "remaining": n_after_exact,
            "removed": n_after_conflict - n_after_exact,
            "notes": "Case/punctuation-insensitive Turkish matching (İ->i, I->ı)",
        }
    )

    # Step 7: Near-duplicate removal (word Jaccard >= near_dup_threshold)
    df, n_near_dups = remove_near_duplicates(df, threshold=near_dup_threshold)
    n_final = len(df)
    pipeline_stages.append(
        {
            "stage": f"6. Near-duplicate removal (Jaccard >= {near_dup_threshold})",
            "remaining": n_final,
            "removed": n_near_dups,
            "notes": "Prevents re-shared / slightly edited variants from leaking across splits",
        }
    )

    # Step 8: Stratified 80/10/10 split
    train_df, val_df, test_df = stratified_split(df, train_ratio=0.80, val_ratio=0.10, seed=seed)

    # Step 9: Leakage verification
    leakage_check = verify_no_leakage(train_df, val_df, test_df)

    # Step 10: Save full processed splits (excluded via .gitignore)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_cols = ["text", "label", "label_name", "source"]
    train_df[save_cols].to_csv(output_dir / "train.csv", index=False, encoding="utf-8")
    val_df[save_cols].to_csv(output_dir / "val.csv", index=False, encoding="utf-8")
    test_df[save_cols].to_csv(output_dir / "test.csv", index=False, encoding="utf-8")

    # Save small balanced sample (committed to Git for Checkpoint 2 inspection)
    per_class = sample_size // 2
    sample_info = train_df[train_df["label"] == 0].sample(n=per_class, random_state=seed)
    sample_click = train_df[train_df["label"] == 1].sample(n=per_class, random_state=seed)
    sample_df = (
        pd.concat([sample_info, sample_click], ignore_index=True)
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)[save_cols]
    )
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    sample_df.to_csv(sample_path, index=False, encoding="utf-8")

    # Compile statistics
    def split_summary(sdf: pd.DataFrame) -> Dict:
        n_total = int(len(sdf))
        n_info = int((sdf["label"] == 0).sum())
        n_click = int((sdf["label"] == 1).sum())
        return {
            "total": n_total,
            "informative": n_info,
            "clickbait": n_click,
            "clickbait_ratio": round(n_click / max(n_total, 1), 4),
            "by_source": {k: int(v) for k, v in sdf["source"].value_counts().sort_index().items()},
        }

    stats = {
        "dataset_name": "ClickbaitTR (Turkish News Headlines)",
        "dataset_url": "https://github.com/clickbaittr/turkish-clickbait-dataset",
        "license": "CC-BY-SA-4.0",
        "random_seed": seed,
        "near_duplicate_jaccard_threshold": near_dup_threshold,
        "source_raw_info": source_raw_info,
        "pipeline_stages": pipeline_stages,
        "post_cleaning_artifacts": compute_cleaning_diagnostics(df["text"]),
        "overall_cleaned": split_summary(df),
        "splits": {
            "train": split_summary(train_df),
            "val": split_summary(val_df),
            "test": split_summary(test_df),
        },
        "length_stats": {
            "All Cleaned": compute_length_stats(df["text"]),
            "Informative (0)": compute_length_stats(df.loc[df["label"] == 0, "text"]),
            "Clickbait (1)": compute_length_stats(df.loc[df["label"] == 1, "text"]),
        },
        "leakage_check": leakage_check,
        "sample_file": {
            "path": str(sample_path.as_posix()),
            "rows": int(len(sample_df)),
            "informative": int((sample_df["label"] == 0).sum()),
            "clickbait": int((sample_df["label"] == 1).sum()),
        },
        "before_after_examples": before_after_examples,
    }

    stats_dir.mkdir(parents=True, exist_ok=True)
    (stats_dir / "data_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_markdown_summary(stats, stats_dir / "data_summary.md")
    save_eda_plots(df, train_df, val_df, test_df, stats_dir / "figures")

    print("\n=== ClickGuard-TR Data Preparation Complete ===")
    for st in pipeline_stages:
        print(f"  {st['stage']:<56s} -> remaining={st['remaining']:>6,} (removed={st['removed']:>5,})")
    print(
        f"\nSplits -> train={len(train_df):,}, val={len(val_df):,}, test={len(test_df):,} "
        f"| leakage={leakage_check}"
    )
    print(f"Saved sample ({len(sample_df)} rows) -> {sample_path}")
    print(f"Saved stats & plots -> {stats_dir}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare ClickGuard-TR dataset splits, sample, and EDA statistics."
    )
    parser.add_argument("--raw_dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output_dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--sample_path", type=Path, default=Path("data/sample_headlines.csv"))
    parser.add_argument("--stats_dir", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--near_dup_threshold", type=float, default=0.85)
    parser.add_argument("--sample_size", type=int, default=200)
    args = parser.parse_args()

    run_pipeline(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        sample_path=args.sample_path,
        stats_dir=args.stats_dir,
        seed=args.seed,
        near_dup_threshold=args.near_dup_threshold,
        sample_size=args.sample_size,
    )


if __name__ == "__main__":
    main()
