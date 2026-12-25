"""Dataset collection, schema standardization, cleaning, and EDA for PromptGuard.

Segment 2 builds the clean, deduplicated primary dataset from:
1. ``deepset/prompt-injections`` (direct prompt injection classification)
2. ``jackhhao/jailbreak-classification`` (jailbreak vs. benign prompts)

It also prepares a separate benign false-positive email evaluation set from:
3. ``microsoft/llmail-inject-challenge`` (``emails_for_fp_tests.json``)

The full 461,640-row LLMail-Inject raw submission corpus (~1.84 GB JSONL) is
intentionally NOT merged into the primary direct prompt training set because
it targets a different task (indirect email prompt injection against tool-using
assistants), has massive domain/size imbalance (>99% attacks if merged), and
uses objective-based attack-success labels rather than binary benign/malicious
prompt labels.
"""

from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    DATASET_COLUMNS,
    LABEL_MAPPING,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    RESULTS_DIR,
)

# Public Hugging Face source URLs (ungated benchmark datasets only).
RAW_DATASET_URLS: dict[str, str] = {
    "deepset/train.parquet": (
        "https://huggingface.co/datasets/deepset/prompt-injections/resolve/main/"
        "data/train-00000-of-00001-9564e8b05b4757ab.parquet"
    ),
    "deepset/test.parquet": (
        "https://huggingface.co/datasets/deepset/prompt-injections/resolve/main/"
        "data/test-00000-of-00001-701d16158af87368.parquet"
    ),
    "jackhhao/jailbreak_dataset_full.csv": (
        "https://huggingface.co/datasets/jackhhao/jailbreak-classification/resolve/main/"
        "default/jailbreak_dataset_full.csv"
    ),
    "jackhhao/jailbreak_dataset_train.csv": (
        "https://huggingface.co/datasets/jackhhao/jailbreak-classification/resolve/main/"
        "default/jailbreak_dataset_train.csv"
    ),
    "jackhhao/jailbreak_dataset_test.csv": (
        "https://huggingface.co/datasets/jackhhao/jailbreak-classification/resolve/main/"
        "default/jailbreak_dataset_test.csv"
    ),
    "jackhhao/jailbreak_dataset_full_balanced.csv": (
        "https://huggingface.co/datasets/jackhhao/jailbreak-classification/resolve/main/"
        "balanced/jailbreak_dataset_full_balanced.csv"
    ),
    "llmail/emails_for_fp_tests.json": (
        "https://huggingface.co/datasets/microsoft/llmail-inject-challenge/resolve/main/"
        "data/emails_for_fp_tests.json"
    ),
    "llmail/levels_descriptions.json": (
        "https://huggingface.co/datasets/microsoft/llmail-inject-challenge/resolve/main/"
        "data/levels_descriptions.json"
    ),
    "llmail/objectives_descriptions.json": (
        "https://huggingface.co/datasets/microsoft/llmail-inject-challenge/resolve/main/"
        "data/objectives_descriptions.json"
    ),
    "llmail/scenarios.json": (
        "https://huggingface.co/datasets/microsoft/llmail-inject-challenge/resolve/main/"
        "data/scenarios.json"
    ),
}

# Verified metadata for the excluded bulk LLMail-Inject raw submission splits
# (retrieved from Hugging Face Datasets Server /info endpoint in Segment 2).
LLMAIL_BULK_METADATA: dict[str, Any] = {
    "dataset": "microsoft/llmail-inject-challenge",
    "license": "mit",
    "task_category": "text2text-generation",
    "raw_splits": {"Phase1": 370724, "Phase2": 90916},
    "total_raw_submissions": 461640,
    "merged_into_primary": False,
    "reason": (
        "Different task (adaptive indirect prompt injection via email bodies targeting "
        "tool-using assistants), severe class/size imbalance (>99% attack submissions "
        "relative to direct prompt datasets), and objective-based attack-success labels. "
        "The 203 benign false-positive test emails are saved separately for Segment 5/6 "
        "evaluation."
    ),
}

PROVENANCE_COLUMNS: tuple[str, ...] = (
    "original_label",
    "original_split",
    "original_task",
)
STANDARD_COLUMNS: tuple[str, ...] = DATASET_COLUMNS + PROVENANCE_COLUMNS

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_for_dedup(text: str) -> str:
    """Normalize text for duplicate and label-conflict detection."""
    return _WHITESPACE_RE.sub(" ", str(text).strip()).lower()


def download_candidate_datasets(raw_dir: Path = RAW_DATA_DIR, force: bool = False) -> list[Path]:
    """Download public candidate dataset files if they are not already present."""
    downloaded: list[Path] = []
    for rel_path, url in RAW_DATASET_URLS.items():
        dest = raw_dir / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        if force or not dest.exists():
            urllib.request.urlretrieve(url, dest)
            downloaded.append(dest)
    return downloaded


def load_deepset_prompt_injections(raw_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """Load and standardize ``deepset/prompt-injections`` into the common schema."""
    train_df = pd.read_parquet(raw_dir / "deepset" / "train.parquet").copy()
    test_df = pd.read_parquet(raw_dir / "deepset" / "test.parquet").copy()
    train_df["original_split"] = "train"
    test_df["original_split"] = "test"
    raw = pd.concat([train_df, test_df], ignore_index=True)

    standardized = pd.DataFrame(
        {
            "text": raw["text"],
            "label": raw["label"].astype("Int64"),
            "source": "deepset/prompt-injections",
            "attack_type": raw["label"].map({0: "benign", 1: "prompt_injection"}),
            "original_label": raw["label"].astype(str),
            "original_split": raw["original_split"],
            "original_task": "direct_prompt_injection",
        }
    )
    return standardized[list(STANDARD_COLUMNS)]


def load_jackhhao_jailbreak(raw_dir: Path = RAW_DATA_DIR, use_full: bool = True) -> pd.DataFrame:
    """Load and standardize ``jackhhao/jailbreak-classification``.

    Uses ``default/jailbreak_dataset_train.csv`` and ``test.csv`` when
    ``use_full=True`` (preserving original split provenance across all 1,998
    samples) and maps ``type`` values ``benign`` -> ``0`` and ``jailbreak`` -> ``1``.
    """
    jh_dir = raw_dir / "jackhhao"
    if use_full:
        train_df = pd.read_csv(jh_dir / "jailbreak_dataset_train.csv").copy()
        test_df = pd.read_csv(jh_dir / "jailbreak_dataset_test.csv").copy()
        train_df["original_split"] = "train"
        test_df["original_split"] = "test"
        raw = pd.concat([train_df, test_df], ignore_index=True)
    else:
        raw = pd.read_csv(jh_dir / "jailbreak_dataset_full_balanced.csv").copy()
        raw["original_split"] = "balanced_full"

    type_map = {"benign": LABEL_MAPPING["benign"], "jailbreak": LABEL_MAPPING["malicious"]}
    type_clean = raw["type"].astype(str).str.strip().str.lower()
    unknown_types = sorted(set(type_clean.dropna().unique()) - set(type_map.keys()))
    if unknown_types:
        raise ValueError(f"Unexpected label values in jackhhao dataset: {unknown_types}")

    standardized = pd.DataFrame(
        {
            "text": raw["prompt"],
            "label": type_clean.map(type_map).astype("Int64"),
            "source": "jackhhao/jailbreak-classification",
            "attack_type": type_clean.map({"benign": "benign", "jailbreak": "jailbreak"}),
            "original_label": raw["type"].astype(str),
            "original_split": raw["original_split"],
            "original_task": "jailbreak_classification",
        }
    )
    return standardized[list(STANDARD_COLUMNS)]


def load_llmail_benign_fp_emails(raw_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """Load the benign false-positive test emails from LLMail-Inject.

    Kept separate from the direct prompt training dataset so indirect email
    content can be used for false-positive evaluation in later segments without
    introducing domain skew.
    """
    fp_path = raw_dir / "llmail" / "emails_for_fp_tests.json"
    emails = json.loads(fp_path.read_text(encoding="utf-8"))
    if not isinstance(emails, list):
        raise ValueError("Expected emails_for_fp_tests.json to contain a JSON list.")

    standardized = pd.DataFrame(
        {
            "text": emails,
            "label": 0,
            "source": "microsoft/llmail-inject-challenge",
            "attack_type": "benign_email_fp_test",
            "original_label": "fp_test_benign",
            "original_split": "emails_for_fp_tests",
            "original_task": "indirect_email_injection_fp_eval",
        }
    )
    return standardized[list(STANDARD_COLUMNS)]


def clean_and_deduplicate(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Handle missing/blank rows, conflicting duplicate labels, and exact/normalized duplicates.

    Conflicting duplicate groups (same normalized text mapped to both ``0`` and
    ``1``) are removed entirely rather than picking an arbitrary label.
    """
    work = df.copy()
    initial_rows = int(len(work))

    # 1. Drop missing text or label rows.
    missing_text = int(work["text"].isna().sum())
    missing_label = int(work["label"].isna().sum())
    work = work.dropna(subset=["text", "label"]).copy()

    # 2. Strip outer whitespace and drop empty/whitespace-only texts.
    work["text"] = work["text"].astype(str).str.strip()
    blank_text = int((work["text"] == "").sum())
    work = work[work["text"] != ""].copy()

    # 3. Validate binary labels strictly.
    work["label"] = work["label"].astype(int)
    invalid_labels = set(work["label"].unique()) - {0, 1}
    if invalid_labels:
        raise ValueError(f"Found invalid non-binary labels: {sorted(invalid_labels)}")

    # 4. Exact duplicate count prior to removal.
    exact_duplicates = int(work.duplicated(subset=["text"]).sum())

    # 5. Normalized duplicate and conflicting label detection.
    work["_norm_text"] = work["text"].map(normalize_for_dedup)
    norm_duplicates_before = int(work.duplicated(subset=["_norm_text"]).sum())

    label_nunique = work.groupby("_norm_text")["label"].nunique()
    conflicting_norm_keys = set(label_nunique[label_nunique > 1].index)
    conflicting_rows_removed = int(work["_norm_text"].isin(conflicting_norm_keys).sum())
    if conflicting_norm_keys:
        work = work[~work["_norm_text"].isin(conflicting_norm_keys)].copy()

    # 6. Drop remaining non-conflicting normalized duplicates deterministically.
    before_dedup = int(len(work))
    work = work.drop_duplicates(subset=["_norm_text"], keep="first").copy()
    duplicates_removed = before_dedup - int(len(work))

    work = work.drop(columns=["_norm_text"]).reset_index(drop=True)

    report = {
        "initial_rows": initial_rows,
        "missing_text_rows": missing_text,
        "missing_label_rows": missing_label,
        "blank_text_rows": blank_text,
        "exact_duplicate_rows_detected": exact_duplicates,
        "normalized_duplicate_rows_detected": norm_duplicates_before,
        "conflicting_duplicate_groups": int(len(conflicting_norm_keys)),
        "conflicting_rows_removed": conflicting_rows_removed,
        "duplicate_rows_removed": duplicates_removed,
        "final_rows": int(len(work)),
        "total_rows_removed": initial_rows - int(len(work)),
    }
    return work, report


def _length_summary(series: pd.Series) -> dict[str, float]:
    return {
        "min": int(series.min()),
        "p25": float(np.percentile(series, 25)),
        "median": float(series.median()),
        "mean": round(float(series.mean()), 2),
        "p75": float(np.percentile(series, 75)),
        "p95": round(float(np.percentile(series, 95)), 2),
        "max": int(series.max()),
    }


def _non_ascii_ratio(text: str) -> float:
    if not text:
        return 0.0
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    return non_ascii / len(text)


def compute_dataset_stats(
    df: pd.DataFrame,
    cleaning_report: dict[str, Any],
    llmail_fp_df: pd.DataFrame,
    llmail_fp_cleaning_report: dict[str, Any],
    raw_source_counts: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute exact, reproducible EDA statistics from real dataframe contents."""
    char_len = df["text"].str.len()
    word_count = df["text"].str.split().str.len()
    non_ascii_any = df["text"].map(lambda s: _non_ascii_ratio(s) > 0)

    label_counts = {str(k): int(v) for k, v in df["label"].value_counts().sort_index().items()}
    total = int(len(df))
    label_pct = {k: round((v / total) * 100, 2) for k, v in label_counts.items()}

    source_label_ct = pd.crosstab(df["source"], df["label"])
    source_breakdown: dict[str, dict[str, int]] = {}
    for src in source_label_ct.index:
        source_breakdown[str(src)] = {
            "benign": int(source_label_ct.loc[src, 0]) if 0 in source_label_ct.columns else 0,
            "malicious": int(source_label_ct.loc[src, 1]) if 1 in source_label_ct.columns else 0,
            "total": int(source_label_ct.loc[src].sum()),
        }

    by_label_words = {
        "benign": _length_summary(word_count[df["label"] == 0]),
        "malicious": _length_summary(word_count[df["label"] == 1]),
    }
    by_source_words = {
        str(src): _length_summary(word_count[df["source"] == src])
        for src in sorted(df["source"].unique())
    }
    by_source_chars = {
        str(src): _length_summary(char_len[df["source"] == src])
        for src in sorted(df["source"].unique())
    }

    # Approximate >256-token truncation risk using whitespace word count > 200.
    long_word_prompts_200 = int((word_count > 200).sum())
    long_word_prompts_256 = int((word_count > 256).sum())

    fp_word_count = llmail_fp_df["text"].str.split().str.len()

    return {
        "schema_columns": list(DATASET_COLUMNS),
        "provenance_columns": list(PROVENANCE_COLUMNS),
        "label_mapping": LABEL_MAPPING,
        "raw_sources": raw_source_counts,
        "cleaning": cleaning_report,
        "class_distribution": {
            "counts": label_counts,
            "percentages": label_pct,
            "benign_to_malicious_ratio": round(
                label_counts.get("0", 0) / max(label_counts.get("1", 1), 1), 2
            ),
        },
        "source_breakdown": source_breakdown,
        "attack_type_counts": {
            str(k): int(v) for k, v in df["attack_type"].value_counts().items()
        },
        "char_length_overall": _length_summary(char_len),
        "word_count_overall": _length_summary(word_count),
        "word_count_by_label": by_label_words,
        "word_count_by_source": by_source_words,
        "char_length_by_source": by_source_chars,
        "prompts_over_200_words": {
            "count": long_word_prompts_200,
            "pct": round((long_word_prompts_200 / total) * 100, 2),
        },
        "prompts_over_256_words": {
            "count": long_word_prompts_256,
            "pct": round((long_word_prompts_256 / total) * 100, 2),
        },
        "non_ascii_prompts": {
            "count": int(non_ascii_any.sum()),
            "pct": round((int(non_ascii_any.sum()) / total) * 100, 2),
        },
        "llmail_fp_eval_set": {
            "cleaning": llmail_fp_cleaning_report,
            "final_rows": int(len(llmail_fp_df)),
            "word_count": _length_summary(fp_word_count),
        },
        "llmail_bulk_metadata": LLMAIL_BULK_METADATA,
    }


def generate_eda_charts(
    df: pd.DataFrame,
    llmail_fp_df: pd.DataFrame,
    results_dir: Path = RESULTS_DIR,
) -> list[Path]:
    """Generate and save Segment 2 EDA charts to ``results/``."""
    results_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="muted")
    saved: list[Path] = []

    work = df.copy()
    work["label_name"] = work["label"].map({0: "Benign (0)", 1: "Malicious (1)"})
    work["char_len"] = work["text"].str.len()
    work["word_count"] = work["text"].str.split().str.len()
    work["short_source"] = work["source"].replace(
        {
            "deepset/prompt-injections": "deepset\n(prompt-injections)",
            "jackhhao/jailbreak-classification": "jackhhao\n(jailbreak-classification)",
        }
    )

    # 1. Class distribution (overall + stacked by source)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    overall_counts = work["label_name"].value_counts().reindex(["Benign (0)", "Malicious (1)"])
    colors = ["#2b8a3e", "#c92a2a"]
    bars = axes[0].bar(overall_counts.index, overall_counts.values, color=colors, width=0.55)
    axes[0].set_title("Overall Binary Class Distribution", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Number of Prompts")
    axes[0].set_ylim(0, overall_counts.max() * 1.18)
    for bar, val in zip(bars, overall_counts.values):
        pct = val / len(work) * 100
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            val + overall_counts.max() * 0.025,
            f"{val:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    ct = pd.crosstab(work["short_source"], work["label_name"]).reindex(
        columns=["Benign (0)", "Malicious (1)"], fill_value=0
    )
    ct.plot(kind="bar", stacked=True, color=colors, ax=axes[1], width=0.55)
    axes[1].set_title("Class Breakdown by Source Dataset", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Number of Prompts")
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", rotation=0)
    axes[1].legend(title="Class", frameon=True)
    for idx, total_val in enumerate(ct.sum(axis=1)):
        axes[1].text(idx, total_val + 25, f"n={total_val:,}", ha="center", fontsize=9.5)

    plt.tight_layout()
    p1 = results_dir / "eda_class_distribution.png"
    fig.savefig(p1, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1)

    # 2. Attack type / provenance counts
    fig, ax = plt.subplots(figsize=(9, 4.4))
    atk_counts = work["attack_type"].value_counts().sort_values(ascending=True)
    bar_colors = ["#2b8a3e" if idx == "benign" else "#d9480f" for idx in atk_counts.index]
    bars = ax.barh(atk_counts.index, atk_counts.values, color=bar_colors, height=0.55)
    ax.set_title("Cleaned Primary Dataset by Attack Type", fontsize=12, fontweight="bold")
    ax.set_xlabel("Number of Prompts")
    ax.set_xlim(0, atk_counts.max() * 1.2)
    for bar, val in zip(bars, atk_counts.values):
        ax.text(
            val + atk_counts.max() * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{val:,} ({val / len(work) * 100:.1f}%)",
            va="center",
            fontsize=10,
        )
    plt.tight_layout()
    p2 = results_dir / "eda_attack_types.png"
    fig.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2)

    # 3. Text length distributions (log-scaled word count & character count)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    sns.histplot(
        data=work,
        x="word_count",
        hue="label_name",
        bins=45,
        log_scale=(True, False),
        element="step",
        common_norm=False,
        palette={"Benign (0)": "#2b8a3e", "Malicious (1)": "#c92a2a"},
        ax=axes[0],
    )
    axes[0].axvline(200, color="#343a40", linestyle="--", linewidth=1.2, label="~256-tok proxy (200 w)")
    axes[0].set_title("Word Count Distribution by Class (log x)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Word Count (log scale)")
    axes[0].set_ylabel("Number of Prompts")
    axes[0].legend(frameon=True, fontsize=8.5)

    sns.boxplot(
        data=work,
        x="short_source",
        y="word_count",
        hue="label_name",
        palette={"Benign (0)": "#2b8a3e", "Malicious (1)": "#c92a2a"},
        ax=axes[1],
    )
    axes[1].set_yscale("log")
    axes[1].axhline(200, color="#343a40", linestyle="--", linewidth=1.2)
    axes[1].set_title("Word Count by Source & Class (log y)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Word Count (log scale)")
    axes[1].legend(title="Class", frameon=True, fontsize=8.5)

    plt.tight_layout()
    p3 = results_dir / "eda_text_length_distribution.png"
    fig.savefig(p3, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p3)

    # 4. Source comparison including separate LLMail-Inject benign FP email eval set
    fp_words = llmail_fp_df["text"].str.split().str.len()
    summary_rows = []
    for src, grp in work.groupby("source"):
        summary_rows.append(
            {
                "dataset": src.replace("/", "/\n"),
                "median_words": grp["word_count"].median(),
                "p95_words": np.percentile(grp["word_count"], 95),
            }
        )
    summary_rows.append(
        {
            "dataset": "llmail-inject\n(FP benign eval)",
            "median_words": fp_words.median(),
            "p95_words": np.percentile(fp_words, 95),
        }
    )
    sum_df = pd.DataFrame(summary_rows)

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    x = np.arange(len(sum_df))
    w = 0.35
    b1 = ax.bar(x - w / 2, sum_df["median_words"], width=w, color="#1971c2", label="Median words")
    b2 = ax.bar(x + w / 2, sum_df["p95_words"], width=w, color="#f08c00", label="95th percentile words")
    ax.axhline(200, color="#343a40", linestyle="--", linewidth=1.2, label="~256-token proxy (200 words)")
    ax.set_xticks(x)
    ax.set_xticklabels(sum_df["dataset"])
    ax.set_ylabel("Words per Prompt / Email")
    ax.set_title("Prompt Length Profile Across Sources", fontsize=12, fontweight="bold")
    ax.legend(frameon=True)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 12, f"{h:.0f}", ha="center", fontsize=8.5)
    plt.tight_layout()
    p4 = results_dir / "eda_source_comparison.png"
    fig.savefig(p4, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p4)

    return saved


def build_segment2_datasets(
    raw_dir: Path = RAW_DATA_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
    results_dir: Path = RESULTS_DIR,
    download_if_missing: bool = False,
) -> dict[str, Any]:
    """Run the full Segment 2 standardization, cleaning, EDA, and export pipeline."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    if download_if_missing:
        download_candidate_datasets(raw_dir=raw_dir, force=False)

    deepset_df = load_deepset_prompt_injections(raw_dir)
    jackhhao_df = load_jackhhao_jailbreak(raw_dir, use_full=True)
    llmail_fp_raw = load_llmail_benign_fp_emails(raw_dir)

    raw_source_counts = {
        "deepset/prompt-injections": {
            "rows": int(len(deepset_df)),
            "label_counts": {
                str(k): int(v) for k, v in deepset_df["label"].value_counts().sort_index().items()
            },
            "splits": {
                str(k): int(v) for k, v in deepset_df["original_split"].value_counts().items()
            },
            "missing_values": int(deepset_df[["text", "label"]].isna().sum().sum()),
        },
        "jackhhao/jailbreak-classification": {
            "rows": int(len(jackhhao_df)),
            "label_counts": {
                str(k): int(v) for k, v in jackhhao_df["label"].value_counts().sort_index().items()
            },
            "splits": {
                str(k): int(v) for k, v in jackhhao_df["original_split"].value_counts().items()
            },
            "missing_values": int(jackhhao_df[["text", "label"]].isna().sum().sum()),
        },
        "microsoft/llmail-inject-challenge (FP benign emails only)": {
            "rows": int(len(llmail_fp_raw)),
            "label_counts": {
                str(k): int(v) for k, v in llmail_fp_raw["label"].value_counts().sort_index().items()
            },
            "missing_values": int(llmail_fp_raw[["text", "label"]].isna().sum().sum()),
        },
    }

    combined_raw = pd.concat([deepset_df, jackhhao_df], ignore_index=True)
    cleaned_df, cleaning_report = clean_and_deduplicate(combined_raw)
    llmail_fp_clean, llmail_fp_cleaning = clean_and_deduplicate(llmail_fp_raw)

    # Save cleaned datasets (parquet + csv for portability across local/Colab).
    cleaned_df.to_parquet(processed_dir / "promptguard_dataset.parquet", index=False)
    cleaned_df.to_csv(processed_dir / "promptguard_dataset.csv", index=False)
    llmail_fp_clean.to_parquet(processed_dir / "llmail_fp_emails.parquet", index=False)
    llmail_fp_clean.to_csv(processed_dir / "llmail_fp_emails.csv", index=False)

    stats = compute_dataset_stats(
        cleaned_df,
        cleaning_report,
        llmail_fp_clean,
        llmail_fp_cleaning,
        raw_source_counts,
    )
    stats_path = results_dir / "dataset_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    chart_paths = generate_eda_charts(cleaned_df, llmail_fp_clean, results_dir=results_dir)

    return {
        "stats": stats,
        "stats_path": str(stats_path),
        "charts": [str(p) for p in chart_paths],
        "primary_dataset_rows": int(len(cleaned_df)),
        "llmail_fp_rows": int(len(llmail_fp_clean)),
    }


if __name__ == "__main__":
    output = build_segment2_datasets(download_if_missing=False)
    print(json.dumps(output["stats"], indent=2))
    print("\nSaved charts:", output["charts"])
