"""Reproducible TF-IDF + Logistic Regression baseline for PromptGuard (Segment 3).

Fits TF-IDF strictly on the training split, tunes regularization strength ``C``
and ``class_weight`` on the validation split only, and evaluates the selected
model on validation, held-out test, per-source slices, and the out-of-distribution
LLMail-Inject benign email false-positive set.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import BASELINE_MODEL_DIR, PROCESSED_DATA_DIR, RESULTS_DIR, get_config


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute standard binary classification metrics including FPR and PR-AUC."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob_arr >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    roc_auc = (
        float(roc_auc_score(y_true_arr, y_prob_arr))
        if len(np.unique(y_true_arr)) > 1
        else None
    )
    pr_auc = (
        float(average_precision_score(y_true_arr, y_prob_arr))
        if len(np.unique(y_true_arr)) > 1
        else None
    )

    return {
        "n_samples": int(len(y_true_arr)),
        "threshold": float(threshold),
        "accuracy": round(float(accuracy_score(y_true_arr, y_pred)), 4),
        "precision": round(float(precision_score(y_true_arr, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true_arr, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true_arr, y_pred, zero_division=0)), 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "pr_auc": round(pr_auc, 4) if pr_auc is not None else None,
        "false_positive_rate": round(fpr, 4),
        "specificity": round(specificity, 4),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "counts": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def _plot_confusion_matrix(cm: list[list[int]], output_path: Path, title: str) -> None:
    arr = np.array(cm)
    fig, ax = plt.subplots(figsize=(5.5, 4.6))
    labels = ["Benign (0)", "Malicious (1)"]
    sns.heatmap(
        arr,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=labels,
        yticklabels=labels,
        annot_kws={"size": 13, "weight": "bold"},
        ax=ax,
    )
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_curves_and_sources(
    y_test: np.ndarray,
    prob_test: np.ndarray,
    per_source: dict[str, dict[str, Any]],
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # ROC curve
    fpr_vals, tpr_vals, _ = roc_curve(y_test, prob_test)
    roc_val = roc_auc_score(y_test, prob_test)
    axes[0].plot(fpr_vals, tpr_vals, color="#1971c2", lw=2, label=f"ROC-AUC = {roc_val:.4f}")
    axes[0].plot([0, 1], [0, 1], color="#868e96", ls="--", lw=1.2, label="Random")
    axes[0].set_title("Test ROC Curve", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", frameon=True)

    # Precision-Recall curve
    prec_vals, rec_vals, _ = precision_recall_curve(y_test, prob_test)
    pr_val = average_precision_score(y_test, prob_test)
    axes[1].plot(rec_vals, prec_vals, color="#d9480f", lw=2, label=f"PR-AUC = {pr_val:.4f}")
    axes[1].set_title("Test Precision-Recall Curve", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend(loc="lower left", frameon=True)

    # Per-source comparison bar chart
    src_names = [s.split("/")[0] for s in per_source.keys()]
    metrics_keys = ["precision", "recall", "f1", "false_positive_rate"]
    metric_labels = ["Precision", "Recall", "F1", "FPR"]
    x = np.arange(len(metrics_keys))
    width = 0.35
    colors = ["#2b8a3e", "#1971c2"]
    for idx, (src_full, short_name) in enumerate(zip(per_source.keys(), src_names)):
        vals = [per_source[src_full][k] for k in metrics_keys]
        offset = (idx - 0.5) * width
        bars = axes[2].bar(x + offset, vals, width=width, color=colors[idx % len(colors)], label=short_name)
        for bar, v in zip(bars, vals):
            axes[2].text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(metric_labels)
    axes[2].set_ylim(0, 1.15)
    axes[2].set_title("Held-Out Test Metrics by Source", fontsize=11.5, fontweight="bold")
    axes[2].legend(frameon=True, fontsize=8.5)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_top_features(
    vectorizer: TfidfVectorizer,
    model: LogisticRegression,
    output_path: Path,
    top_n: int = 15,
) -> dict[str, list[dict[str, float | str]]]:
    feature_names = np.array(vectorizer.get_feature_names_out())
    coefs = model.coef_[0]

    top_pos_idx = np.argsort(coefs)[-top_n:]
    top_neg_idx = np.argsort(coefs)[:top_n]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))

    axes[0].barh(feature_names[top_neg_idx][::-1], coefs[top_neg_idx][::-1], color="#2b8a3e")
    axes[0].set_title(f"Top {top_n} Benign-Leaning Features (Negative Weight)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Logistic Regression Coefficient")
    axes[0].invert_yaxis()

    axes[1].barh(feature_names[top_pos_idx], coefs[top_pos_idx], color="#c92a2a")
    axes[1].set_title(f"Top {top_n} Malicious-Leaning Features (Positive Weight)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Logistic Regression Coefficient")

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "top_malicious_features": [
            {"feature": str(feature_names[i]), "weight": round(float(coefs[i]), 4)}
            for i in top_pos_idx[::-1]
        ],
        "top_benign_features": [
            {"feature": str(feature_names[i]), "weight": round(float(coefs[i]), 4)}
            for i in top_neg_idx
        ],
    }


def train_and_evaluate_baseline(
    processed_dir: Path = PROCESSED_DATA_DIR,
    model_dir: Path = BASELINE_MODEL_DIR,
    results_dir: Path = RESULTS_DIR,
    random_state: int | None = None,
    max_features: int = 20_000,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 2,
) -> dict[str, Any]:
    """Train TF-IDF + Logistic Regression baseline, tune on val, evaluate on test."""
    if random_state is None:
        random_state = get_config().random_seed

    train_df = pd.read_parquet(processed_dir / "train.parquet")
    val_df = pd.read_parquet(processed_dir / "val.parquet")
    test_df = pd.read_parquet(processed_dir / "test.parquet")

    text_col = "text_clean" if "text_clean" in train_df.columns else "text"
    X_train_text = train_df[text_col].astype(str)
    y_train = train_df["label"].astype(int).to_numpy()
    X_val_text = val_df[text_col].astype(str)
    y_val = val_df["label"].astype(int).to_numpy()
    X_test_text = test_df[text_col].astype(str)
    y_test = test_df["label"].astype(int).to_numpy()

    # Fit TF-IDF strictly on training split only.
    vectorizer = TfidfVectorizer(
        ngram_range=ngram_range,
        max_features=max_features,
        min_df=min_df,
        sublinear_tf=True,
        lowercase=True,
        strip_accents="unicode",
    )
    X_train = vectorizer.fit_transform(X_train_text)
    X_val = vectorizer.transform(X_val_text)
    X_test = vectorizer.transform(X_test_text)

    # Grid search strictly on validation split.
    candidates = [
        {"C": c, "class_weight": cw}
        for c in (0.5, 1.0, 2.0, 5.0)
        for cw in (None, "balanced")
    ]
    tuning_results: list[dict[str, Any]] = []
    best_key: tuple[float, float] = (-1.0, -1.0)
    best_params: dict[str, Any] = {}
    best_model: LogisticRegression | None = None

    for params in candidates:
        clf = LogisticRegression(
            C=params["C"],
            class_weight=params["class_weight"],
            max_iter=1000,
            random_state=random_state,
            solver="lbfgs",
        )
        clf.fit(X_train, y_train)
        val_probs = clf.predict_proba(X_val)[:, 1]
        val_metrics = compute_binary_metrics(y_val, val_probs, threshold=0.5)
        tuning_results.append(
            {
                "C": params["C"],
                "class_weight": params["class_weight"] or "none",
                "val_f1": val_metrics["f1"],
                "val_pr_auc": val_metrics["pr_auc"],
                "val_roc_auc": val_metrics["roc_auc"],
                "val_fpr": val_metrics["false_positive_rate"],
            }
        )
        key = (val_metrics["f1"], val_metrics["pr_auc"] or 0.0)
        if key > best_key:
            best_key = key
            best_params = params
            best_model = clf

    assert best_model is not None

    # Final evaluation on validation and held-out test splits.
    val_probs = best_model.predict_proba(X_val)[:, 1]
    t0 = time.perf_counter()
    test_probs = best_model.predict_proba(X_test)[:, 1]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    avg_infer_ms = elapsed_ms / max(len(y_test), 1)

    val_final = compute_binary_metrics(y_val, val_probs, threshold=0.5)
    test_final = compute_binary_metrics(y_test, test_probs, threshold=0.5)

    # Per-source held-out test evaluation (detect source / length shortcuts).
    per_source: dict[str, dict[str, Any]] = {}
    for src in sorted(test_df["source"].unique()):
        mask = (test_df["source"] == src).to_numpy()
        per_source[str(src)] = compute_binary_metrics(y_test[mask], test_probs[mask], threshold=0.5)

    # Per-attack-type recall on malicious test prompts.
    attack_type_recall: dict[str, dict[str, Any]] = {}
    for atk in sorted(test_df["attack_type"].unique()):
        if atk == "benign":
            continue
        mask = (test_df["attack_type"] == atk).to_numpy()
        preds = (test_probs[mask] >= 0.5).astype(int)
        attack_type_recall[str(atk)] = {
            "n_samples": int(mask.sum()),
            "detected": int(preds.sum()),
            "recall": round(float(preds.mean()), 4),
        }

    # Out-of-distribution benign email false-positive test (LLMail-Inject FP set).
    llmail_fp_eval: dict[str, Any] = {"available": False}
    fp_clean_path = processed_dir / "llmail_fp_emails_clean.parquet"
    fp_raw_path = processed_dir / "llmail_fp_emails.parquet"
    fp_path = fp_clean_path if fp_clean_path.is_file() else fp_raw_path
    if fp_path.is_file():
        fp_df = pd.read_parquet(fp_path)
        fp_col = "text_clean" if "text_clean" in fp_df.columns else "text"
        fp_probs = best_model.predict_proba(vectorizer.transform(fp_df[fp_col].astype(str)))[:, 1]
        fp_preds = (fp_probs >= 0.5).astype(int)
        llmail_fp_eval = {
            "available": True,
            "n_samples": int(len(fp_df)),
            "false_positives": int(fp_preds.sum()),
            "false_positive_rate": round(float(fp_preds.mean()), 4),
            "mean_malicious_prob": round(float(fp_probs.mean()), 4),
            "max_malicious_prob": round(float(fp_probs.max()), 4),
        }

    # Save joblib artifacts (gitignored; reproducible via this module).
    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, model_dir / "tfidf_vectorizer.joblib")
    joblib.dump(best_model, model_dir / "logistic_regression.joblib")

    # Save evaluation charts.
    _plot_confusion_matrix(
        test_final["confusion_matrix"],
        results_dir / "baseline_confusion_matrix.png",
        title="TF-IDF + Logistic Regression – Test Confusion Matrix",
    )
    _plot_curves_and_sources(
        y_test,
        test_probs,
        per_source,
        results_dir / "baseline_curves.png",
    )
    top_features = _plot_top_features(
        vectorizer,
        best_model,
        results_dir / "baseline_top_features.png",
        top_n=15,
    )

    config_payload = {
        "model_type": "TfidfVectorizer + LogisticRegression",
        "random_state": random_state,
        "text_column": text_col,
        "tfidf_params": {
            "ngram_range": list(ngram_range),
            "max_features": max_features,
            "min_df": min_df,
            "sublinear_tf": True,
            "lowercase": True,
            "strip_accents": "unicode",
            "vocabulary_size": int(len(vectorizer.vocabulary_)),
        },
        "selected_lr_params": {
            "C": best_params["C"],
            "class_weight": best_params["class_weight"] or "none",
            "solver": "lbfgs",
            "max_iter": 1000,
            "random_state": random_state,
        },
        "decision_threshold": 0.5,
        "split_sizes": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "artifacts": {
            "vectorizer": "models/baseline/tfidf_vectorizer.joblib",
            "model": "models/baseline/logistic_regression.joblib",
        },
    }

    metrics_payload = {
        "model_name": "TF-IDF + Logistic Regression (Baseline)",
        "selected_params": config_payload["selected_lr_params"],
        "validation": val_final,
        "test": test_final,
        "test_by_source": per_source,
        "test_attack_type_recall": attack_type_recall,
        "llmail_ood_benign_fp_eval": llmail_fp_eval,
        "inference_latency_ms_per_prompt": round(float(avg_infer_ms), 4),
        "validation_tuning_table": tuning_results,
        "top_features": top_features,
    }

    (results_dir / "baseline_config.json").write_text(
        json.dumps(config_payload, indent=2), encoding="utf-8"
    )
    (results_dir / "baseline_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )

    return {"config": config_payload, "metrics": metrics_payload}


def predict_baseline(
    texts: list[str],
    model_dir: Path = BASELINE_MODEL_DIR,
    threshold: float = 0.5,
) -> list[dict[str, Any]]:
    """Run inference with saved TF-IDF + Logistic Regression artifacts."""
    vectorizer = joblib.load(model_dir / "tfidf_vectorizer.joblib")
    model = joblib.load(model_dir / "logistic_regression.joblib")
    probs = model.predict_proba(vectorizer.transform([str(t) for t in texts]))[:, 1]
    return [
        {
            "text_length": len(str(t)),
            "malicious_probability": round(float(p), 4),
            "prediction": int(p >= threshold),
        }
        for t, p in zip(texts, probs)
    ]


if __name__ == "__main__":
    output = train_and_evaluate_baseline()
    print(json.dumps(output["metrics"], indent=2))
