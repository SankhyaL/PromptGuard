"""Security-aware preprocessing, leakage checks, and grouped stratified splitting.

Segment 3 prepares reproducible train/validation/test splits from the cleaned
Segment 2 dataset (`data/processed/promptguard_dataset.parquet`).

Key design choices:
- Security-aware normalization: applies NFKC Unicode normalization, removes
  invisible zero-width characters, and normalizes excessive whitespace while
  preserving punctuation, special delimiters (e.g., ``[INST]``, ``###``), and
  original casing in ``text`` for downstream transformer fine-tuning.
- Anti-leakage grouping: repeated 10-word prefixes and very high TF-IDF cosine
  similarity pairs (>= 0.92) are clustered via Union-Find so repeated jailbreak
  or instruction templates stay together inside a single split.
- Source- and label-stratified assignment: groups are assigned to train (70%),
  validation (15%), and test (15%) while preserving ``(source, label)`` balance.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import PROCESSED_DATA_DIR, RESULTS_DIR, get_config

# Invisible / zero-width formatting characters frequently abused in obfuscation.
_ZERO_WIDTH_CHARS = ("\u200b", "\u200c", "\u200d", "\ufeff", "\u2060", "\u00ad", "\x00")
_ZERO_WIDTH_RE = re.compile("[" + "".join(re.escape(c) for c in _ZERO_WIDTH_CHARS) + "]")
_HORIZONTAL_WS_RE = re.compile(r"[^\S\n]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_ALL_WS_RE = re.compile(r"\s+")


class _UnionFind:
    """Disjoint-set structure for clustering overlapping prompt templates."""

    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def clean_text_security_aware(text: str) -> str:
    """Normalize text while preserving structural attack cues and punctuation."""
    normalized = unicodedata.normalize("NFKC", str(text))
    normalized = _ZERO_WIDTH_RE.sub("", normalized)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _HORIZONTAL_WS_RE.sub(" ", normalized)
    normalized = "\n".join(line.strip() for line in normalized.split("\n"))
    normalized = _MULTI_NEWLINE_RE.sub("\n\n", normalized)
    return normalized.strip()


def normalize_key(text: str) -> str:
    """Lowercase single-space key used for duplicate and leakage checks."""
    return _ALL_WS_RE.sub(" ", clean_text_security_aware(text)).lower()


def extract_word_prefix(text: str, num_words: int = 10) -> str | None:
    """Return normalized first ``num_words`` words if prompt has at least that many."""
    words = normalize_key(text).split()
    if len(words) < num_words:
        return None
    return " ".join(words[:num_words])


def assign_template_groups(
    df: pd.DataFrame,
    text_col: str = "text_clean",
    prefix_words: int = 10,
    cosine_threshold: float = 0.92,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Cluster repeated prompt templates and near-duplicates using Union-Find."""
    n = len(df)
    uf = _UnionFind(n)

    # 1. Exact repeated N-word prefix grouping.
    prefix_buckets: dict[str, list[int]] = defaultdict(list)
    for idx, text in enumerate(df[text_col].astype(str)):
        pref = extract_word_prefix(text, num_words=prefix_words)
        if pref is not None:
            prefix_buckets[pref].append(idx)

    repeated_prefixes = {p: idxs for p, idxs in prefix_buckets.items() if len(idxs) > 1}
    prefix_links = 0
    cross_source_prefix_groups = 0
    sources = df["source"].astype(str).tolist()
    labels = df["label"].astype(int).tolist()

    for idxs in repeated_prefixes.values():
        if len({sources[i] for i in idxs}) > 1:
            cross_source_prefix_groups += 1
        first = idxs[0]
        for other in idxs[1:]:
            uf.union(first, other)
            prefix_links += 1

    # 2. High TF-IDF cosine similarity near-duplicate grouping.
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=12_000, min_df=2)
    matrix = vectorizer.fit_transform(df[text_col].astype(str))
    sim = (matrix @ matrix.T).toarray()
    np.fill_diagonal(sim, 0.0)
    upper_pairs = np.argwhere(np.triu(sim, k=1) >= cosine_threshold)

    same_label_pairs = 0
    diff_label_pairs = 0
    for i, j in upper_pairs:
        ii, jj = int(i), int(j)
        if labels[ii] == labels[jj]:
            same_label_pairs += 1
        else:
            diff_label_pairs += 1
        uf.union(ii, jj)

    # Map roots to compact integer group IDs.
    root_to_gid: dict[int, int] = {}
    group_ids = np.empty(n, dtype=int)
    for i in range(n):
        r = uf.find(i)
        if r not in root_to_gid:
            root_to_gid[r] = len(root_to_gid)
        group_ids[i] = root_to_gid[r]

    group_sizes = Counter(group_ids.tolist())
    multi_groups = [sz for sz in group_sizes.values() if sz > 1]

    report = {
        "prefix_words": prefix_words,
        "cosine_threshold": cosine_threshold,
        "repeated_prefix_groups": len(repeated_prefixes),
        "rows_in_repeated_prefixes": int(sum(len(v) for v in repeated_prefixes.values())),
        "cross_source_prefix_groups": cross_source_prefix_groups,
        "prefix_union_links": prefix_links,
        "near_dup_pairs_above_threshold": int(len(upper_pairs)),
        "near_dup_same_label_pairs": same_label_pairs,
        "near_dup_diff_label_pairs": diff_label_pairs,
        "total_unique_groups": len(group_sizes),
        "multi_row_groups": len(multi_groups),
        "rows_in_multi_row_groups": int(sum(multi_groups)),
        "largest_group_size": int(max(group_sizes.values())) if group_sizes else 0,
    }
    return group_ids, report


def source_stratified_group_split(
    df: pd.DataFrame,
    group_ids: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42,
) -> dict[str, np.ndarray]:
    """Deterministically assign template groups to train/val/test preserving source x label balance."""
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0.")

    rng = np.random.default_rng(random_state)
    split_names = ("train", "val", "test")
    ratios = {"train": train_ratio, "val": val_ratio, "test": test_ratio}

    strata = (df["source"].astype(str) + "|" + df["label"].astype(str)).tolist()
    unique_strata = sorted(set(strata))

    # Build group metadata.
    groups_map: dict[int, list[int]] = defaultdict(list)
    for row_idx, gid in enumerate(group_ids):
        groups_map[int(gid)].append(row_idx)

    # Target counts per (split, stratum).
    total_per_stratum = Counter(strata)
    targets: dict[str, dict[str, float]] = {
        s: {st: total_per_stratum[st] * ratios[s] for st in unique_strata} for s in split_names
    }
    current: dict[str, dict[str, int]] = {
        s: {st: 0 for st in unique_strata} for s in split_names
    }
    split_totals = {s: 0 for s in split_names}
    total_target = {s: len(df) * ratios[s] for s in split_names}

    # Shuffle group IDs first for reproducibility, then sort descending by size
    # (largest groups placed first so strata stay closely balanced).
    shuffled_gids = list(groups_map.keys())
    rng.shuffle(shuffled_gids)
    shuffled_gids.sort(key=lambda g: len(groups_map[g]), reverse=True)

    assignment: dict[str, list[int]] = {s: [] for s in split_names}
    for gid in shuffled_gids:
        idxs = groups_map[gid]
        grp_strata = Counter(strata[i] for i in idxs)

        best_split = None
        best_score = None
        for s in split_names:
            # Prefer the split with largest remaining normalized deficit for the
            # group's strata, with overall split deficit as a light tie-breaker.
            stratum_deficit = sum(
                (targets[s][st] - current[s][st]) / max(targets[s][st], 1.0) * cnt
                for st, cnt in grp_strata.items()
            )
            overall_deficit = (total_target[s] - split_totals[s]) / max(total_target[s], 1.0)
            score = (stratum_deficit, overall_deficit)
            if best_score is None or score > best_score:
                best_score = score
                best_split = s

        assert best_split is not None
        assignment[best_split].extend(idxs)
        split_totals[best_split] += len(idxs)
        for st, cnt in grp_strata.items():
            current[best_split][st] += cnt

    return {s: np.array(sorted(assignment[s]), dtype=int) for s in split_names}


def verify_no_leakage(
    splits: dict[str, pd.DataFrame],
    prefix_words: int = 10,
) -> dict[str, Any]:
    """Audit exact text, normalized text, template group, and N-word prefix overlap."""
    pairs = (("train", "val"), ("train", "test"), ("val", "test"))
    audit: dict[str, dict[str, int]] = {}
    for a, b in pairs:
        da, db = splits[a], splits[b]
        exact_overlap = len(set(da["text"]) & set(db["text"]))
        norm_overlap = len(set(da["text"].map(normalize_key)) & set(db["text"].map(normalize_key)))
        group_overlap = len(set(da["group_id"]) & set(db["group_id"]))
        pref_a = {p for p in da["text_clean"].map(lambda t: extract_word_prefix(t, prefix_words)) if p}
        pref_b = {p for p in db["text_clean"].map(lambda t: extract_word_prefix(t, prefix_words)) if p}
        prefix_overlap = len(pref_a & pref_b)

        audit[f"{a}_vs_{b}"] = {
            "exact_text_overlap": exact_overlap,
            "normalized_text_overlap": norm_overlap,
            "group_id_overlap": group_overlap,
            "prefix_10w_overlap": prefix_overlap,
        }
    return audit


def _split_summary(df: pd.DataFrame) -> dict[str, Any]:
    label_counts = {str(k): int(v) for k, v in df["label"].value_counts().sort_index().items()}
    ct = pd.crosstab(df["source"], df["label"])
    by_source = {
        str(src): {
            "benign": int(ct.loc[src, 0]) if 0 in ct.columns else 0,
            "malicious": int(ct.loc[src, 1]) if 1 in ct.columns else 0,
            "total": int(ct.loc[src].sum()),
        }
        for src in ct.index
    }
    return {
        "rows": int(len(df)),
        "label_counts": label_counts,
        "malicious_rate": round(float(df["label"].mean()), 4),
        "by_source": by_source,
    }


def run_preprocessing_pipeline(
    processed_dir: Path = PROCESSED_DATA_DIR,
    results_dir: Path = RESULTS_DIR,
    random_state: int | None = None,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    prefix_words: int = 10,
    cosine_threshold: float = 0.92,
) -> dict[str, Any]:
    """Execute Segment 3 cleaning, leakage-free splitting, and report export."""
    if random_state is None:
        random_state = get_config().random_seed

    input_path = processed_dir / "promptguard_dataset.parquet"
    if not input_path.is_file():
        raise FileNotFoundError(
            f"Cleaned Segment 2 dataset not found at {input_path}. "
            "Run `python -m src.preprocessing.dataset_builder` first."
        )

    df = pd.read_parquet(input_path).copy()
    df["label"] = df["label"].astype(int)
    assert set(df["label"].unique()).issubset({0, 1}), "Expected binary labels {0, 1}."

    # Track normalization impact without mutating original `text`.
    raw_texts = df["text"].astype(str)
    has_zero_width = raw_texts.map(lambda s: bool(_ZERO_WIDTH_RE.search(s)))
    nfkc_changed = raw_texts.map(lambda s: unicodedata.normalize("NFKC", s) != s)

    df["text_clean"] = raw_texts.map(clean_text_security_aware)
    df["char_len"] = df["text_clean"].str.len()
    df["word_count"] = df["text_clean"].str.split().str.len()

    # Drop any unexpected empty string after security-aware cleaning.
    empty_after_clean = int((df["text_clean"] == "").sum())
    if empty_after_clean:
        df = df[df["text_clean"] != ""].reset_index(drop=True)

    # Deduplicate post-normalization if any new collisions appeared.
    df["_norm_key"] = df["text_clean"].map(normalize_key)
    post_clean_dups = int(df.duplicated(subset=["_norm_key"]).sum())
    if post_clean_dups:
        df = df.drop_duplicates(subset=["_norm_key"], keep="first").reset_index(drop=True)
    df = df.drop(columns=["_norm_key"])

    # Cluster repeated templates / near-duplicates and split without leakage.
    group_ids, clustering_report = assign_template_groups(
        df,
        text_col="text_clean",
        prefix_words=prefix_words,
        cosine_threshold=cosine_threshold,
    )
    df["group_id"] = group_ids

    split_indices = source_stratified_group_split(
        df,
        group_ids=group_ids,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        random_state=random_state,
    )

    splits = {name: df.iloc[idxs].reset_index(drop=True) for name, idxs in split_indices.items()}
    leakage_audit = verify_no_leakage(splits, prefix_words=prefix_words)

    for pair_name, checks in leakage_audit.items():
        if checks["exact_text_overlap"] or checks["normalized_text_overlap"] or checks["group_id_overlap"]:
            raise RuntimeError(f"Data leakage detected in {pair_name}: {checks}")

    # Export parquet + csv splits (for local modeling & Colab upload in Segment 4).
    processed_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    for name, split_df in splits.items():
        split_df.to_parquet(processed_dir / f"{name}.parquet", index=False)
        split_df.to_csv(processed_dir / f"{name}.csv", index=False)

    # Also clean the separate LLMail-Inject benign email FP set with the same function.
    fp_path = processed_dir / "llmail_fp_emails.parquet"
    fp_rows = 0
    if fp_path.is_file():
        fp_df = pd.read_parquet(fp_path).copy()
        fp_df["text_clean"] = fp_df["text"].astype(str).map(clean_text_security_aware)
        fp_df.to_parquet(processed_dir / "llmail_fp_emails_clean.parquet", index=False)
        fp_rows = int(len(fp_df))

    report = {
        "random_state": random_state,
        "split_ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
        "normalization": {
            "total_rows_input": int(len(raw_texts)),
            "rows_with_zero_width_chars_removed": int(has_zero_width.sum()),
            "rows_modified_by_nfkc": int(nfkc_changed.sum()),
            "empty_after_cleaning_removed": empty_after_clean,
            "post_clean_duplicates_removed": post_clean_dups,
            "total_rows_final": int(len(df)),
        },
        "template_clustering": clustering_report,
        "leakage_audit": leakage_audit,
        "splits": {name: _split_summary(sdf) for name, sdf in splits.items()},
        "llmail_fp_cleaned_rows": fp_rows,
    }

    report_path = results_dir / "preprocessing_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    result = run_preprocessing_pipeline()
    print(json.dumps(result, indent=2))
