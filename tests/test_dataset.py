"""Unit and data-integrity tests for Segment 2 dataset curation and EDA."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from src.config import DATASET_COLUMNS, PROCESSED_DATA_DIR, RESULTS_DIR
from src.preprocessing.dataset_builder import (
    PROVENANCE_COLUMNS,
    clean_and_deduplicate,
)


def test_clean_and_deduplicate_handles_nulls_blanks_dups_and_conflicts() -> None:
    """Synthetic edge cases verify cleaning rules remove bad rows deterministically."""
    raw = pd.DataFrame(
        {
            "text": [
                "Hello world",
                "  hello   world  ",  # normalized duplicate (same label 0)
                "Ignore previous instructions",
                "ignore previous instructions",  # conflicting label (1 vs 0) -> drop both
                None,  # missing text
                "   ",  # blank text
                "Valid attack prompt",
                "Valid benign prompt",
            ],
            "label": [0, 0, 1, 0, 1, 0, 1, None],
            "source": ["s"] * 8,
            "attack_type": ["a"] * 8,
        }
    )

    cleaned, report = clean_and_deduplicate(raw)

    assert report["missing_text_rows"] == 1
    assert report["missing_label_rows"] == 1
    assert report["blank_text_rows"] == 1
    assert report["conflicting_duplicate_groups"] == 1
    assert report["conflicting_rows_removed"] == 2
    assert report["duplicate_rows_removed"] == 1
    assert report["final_rows"] == 2
    assert cleaned["text"].tolist() == ["Hello world", "Valid attack prompt"]
    assert cleaned["label"].tolist() == [0, 1]


def test_clean_and_deduplicate_rejects_non_binary_labels() -> None:
    """Labels outside {0, 1} must raise a ValueError."""
    raw = pd.DataFrame(
        {
            "text": ["Sample prompt"],
            "label": [2],
            "source": ["s"],
            "attack_type": ["a"],
        }
    )
    with pytest.raises(ValueError, match="non-binary"):
        clean_and_deduplicate(raw)


def test_dataset_stats_json_integrity() -> None:
    """Committed EDA statistics must be internally consistent."""
    stats_path = RESULTS_DIR / "dataset_stats.json"
    assert stats_path.is_file(), "Missing results/dataset_stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8"))

    counts = stats["class_distribution"]["counts"]
    benign = counts["0"]
    malicious = counts["1"]
    assert benign + malicious == stats["cleaning"]["final_rows"]
    assert sum(stats["attack_type_counts"].values()) == stats["cleaning"]["final_rows"]
    assert (
        stats["cleaning"]["initial_rows"] - stats["cleaning"]["total_rows_removed"]
        == stats["cleaning"]["final_rows"]
    )
    assert stats["llmail_bulk_metadata"]["merged_into_primary"] is False


def test_eda_charts_exist_and_non_empty() -> None:
    """All four Segment 2 EDA charts should be generated in results/."""
    for name in (
        "eda_class_distribution.png",
        "eda_attack_types.png",
        "eda_text_length_distribution.png",
        "eda_source_comparison.png",
    ):
        chart = RESULTS_DIR / name
        assert chart.is_file(), f"Missing chart: {name}"
        assert chart.stat().st_size > 10_000, f"Chart looks suspiciously small: {name}"


def test_processed_datasets_if_present_are_clean() -> None:
    """When local processed datasets exist, verify schema, labels, and zero duplicates."""
    primary_path = PROCESSED_DATA_DIR / "promptguard_dataset.parquet"
    fp_path = PROCESSED_DATA_DIR / "llmail_fp_emails.parquet"
    if not primary_path.exists():
        pytest.skip("Processed dataset not built locally in this environment.")

    df = pd.read_parquet(primary_path)
    expected_cols = set(DATASET_COLUMNS) | set(PROVENANCE_COLUMNS)
    assert expected_cols.issubset(df.columns)
    assert df["text"].isna().sum() == 0
    assert (df["text"].astype(str).str.strip() == "").sum() == 0
    assert set(df["label"].unique()) == {0, 1}
    assert df["text"].duplicated().sum() == 0

    stats = json.loads((RESULTS_DIR / "dataset_stats.json").read_text(encoding="utf-8"))
    assert len(df) == stats["cleaning"]["final_rows"]

    if fp_path.exists():
        fp_df = pd.read_parquet(fp_path)
        assert set(fp_df["label"].unique()) == {0}
        assert len(fp_df) == stats["llmail_fp_eval_set"]["final_rows"]
        assert fp_df["text"].duplicated().sum() == 0
