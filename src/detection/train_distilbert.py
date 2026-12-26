"""Reproducible DistilBERT fine-tuning pipeline for PromptGuard (Segment 4).

Designed to run on Google Colab GPU (T4/L4/A100) as well as CPU/MPS environments.
Uses an explicit PyTorch training loop for compatibility across both
``transformers`` 4.x (Colab) and 5.x (local Python 3.13):

- Model: ``distilbert-base-uncased`` (``DistilBertForSequenceClassification``)
- Max sequence length: ``256`` (logs exact truncation percentage per split)
- Batch size: ``16``
- Learning rate: ``2e-5`` (``torch.optim.AdamW`` + 10% linear warmup)
- Epochs: ``3``
- Loss: weighted ``torch.nn.CrossEntropyLoss`` computed from train split only
- Checkpointing: saves best model + tokenizer based on validation F1
  (tie-broken by lowest validation loss)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoTokenizer,
    DistilBertForSequenceClassification,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    get_linear_schedule_with_warmup,
)

from src.config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DEFAULT_MAX_SEQ_LENGTH,
    DEFAULT_MODEL_NAME,
    DISTILBERT_MODEL_DIR,
    ID_TO_LABEL,
    LABEL_MAPPING,
    PROCESSED_DATA_DIR,
    RESULTS_DIR,
    get_config,
)
from src.detection.baseline_model import compute_binary_metrics


@dataclass
class TrainingConfig:
    """Hyperparameters and paths for DistilBERT fine-tuning."""

    model_name: str = DEFAULT_MODEL_NAME
    max_length: int = DEFAULT_MAX_SEQ_LENGTH
    batch_size: int = DEFAULT_BATCH_SIZE
    learning_rate: float = DEFAULT_LEARNING_RATE
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    epochs: int = DEFAULT_EPOCHS
    max_grad_norm: float = 1.0
    random_state: int = 42
    use_class_weights: bool = True
    use_amp: bool = True
    text_column: str = "text_clean"
    processed_dir: str = str(PROCESSED_DATA_DIR)
    output_dir: str = str(DISTILBERT_MODEL_DIR)
    results_dir: str = str(RESULTS_DIR)


def set_seed(seed: int) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Select CUDA GPU if available, then MPS, otherwise CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def compute_class_weights(labels: np.ndarray, device: torch.device) -> torch.Tensor:
    """Compute inverse-frequency class weights strictly from training labels."""
    y = np.asarray(labels, dtype=int)
    counts = np.bincount(y, minlength=2)
    if np.any(counts == 0):
        raise ValueError(f"Training split must contain both classes (got counts={counts.tolist()}).")
    total = float(len(y))
    weights = total / (2.0 * counts.astype(np.float64))
    return torch.tensor(weights, dtype=torch.float32, device=device)


class PromptDataset(Dataset):
    """Tokenized PyTorch Dataset for binary prompt classification."""

    def __init__(
        self,
        texts: list[str],
        labels: list[int] | np.ndarray,
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = DEFAULT_MAX_SEQ_LENGTH,
    ) -> None:
        self.labels = [int(lbl) for lbl in labels]
        self.encodings = tokenizer(
            [str(t) for t in texts],
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )
        # Measure how many prompts exceed max_length (before truncation).
        raw_lengths = tokenizer(
            [str(t) for t in texts],
            truncation=False,
            padding=False,
            verbose=False,
        )["input_ids"]
        self.truncated_count = int(sum(len(ids) > max_length for ids in raw_lengths))
        self.total_count = len(texts)

    @property
    def truncation_rate(self) -> float:
        return self.truncated_count / max(self.total_count, 1)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {key: tensor[idx] for key, tensor in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


@torch.no_grad()
def evaluate_model(
    model: PreTrainedModel,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    threshold: float = 0.5,
) -> tuple[float, np.ndarray, np.ndarray, dict[str, Any]]:
    """Evaluate model loss, probabilities, labels, and full binary metrics."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_probs: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    for batch in dataloader:
        labels = batch["labels"].to(device)
        inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        outputs = model(**inputs)
        logits = outputs.logits
        loss = criterion(logits, labels)

        bs = labels.size(0)
        total_loss += float(loss.item()) * bs
        total_samples += bs

        probs = torch.softmax(logits, dim=-1)[:, 1].detach().cpu().numpy()
        all_probs.append(probs)
        all_labels.append(labels.detach().cpu().numpy())

    avg_loss = total_loss / max(total_samples, 1)
    y_prob = np.concatenate(all_probs) if all_probs else np.array([], dtype=float)
    y_true = np.concatenate(all_labels) if all_labels else np.array([], dtype=int)
    metrics = compute_binary_metrics(y_true, y_prob, threshold=threshold)
    return avg_loss, y_true, y_prob, metrics


def _plot_training_curves(history: list[dict[str, Any]], output_path: Path) -> None:
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, [r["train_loss"] for r in history], marker="o", label="Train Loss", color="#1971c2")
    axes[0].plot(epochs, [r["val_loss"] for r in history], marker="s", label="Val Loss", color="#d9480f")
    axes[0].set_title("Training vs. Validation Loss", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].set_xticks(epochs)
    axes[0].legend(frameon=True)

    axes[1].plot(epochs, [r["val_precision"] for r in history], marker="^", label="Precision", color="#2b8a3e")
    axes[1].plot(epochs, [r["val_recall"] for r in history], marker="v", label="Recall", color="#e67700")
    axes[1].plot(epochs, [r["val_f1"] for r in history], marker="o", lw=2.2, label="F1-score", color="#7048e8")
    axes[1].set_title("Validation Metrics per Epoch", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_xticks(epochs)
    axes[1].legend(frameon=True)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_confusion_matrix(cm: list[list[int]], output_path: Path, title: str) -> None:
    arr = np.array(cm)
    fig, ax = plt.subplots(figsize=(5.5, 4.6))
    labels = ["Benign (0)", "Malicious (1)"]
    sns.heatmap(
        arr,
        annot=True,
        fmt="d",
        cmap="Purples",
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


def _load_split(processed_dir: Path, split_name: str) -> pd.DataFrame:
    parquet_path = processed_dir / f"{split_name}.parquet"
    csv_path = processed_dir / f"{split_name}.csv"
    if parquet_path.is_file():
        return pd.read_parquet(parquet_path)
    if csv_path.is_file():
        return pd.read_csv(csv_path)
    raise FileNotFoundError(
        f"Split '{split_name}' not found in {processed_dir} (expected .parquet or .csv)."
    )


def train_distilbert(
    config: TrainingConfig | None = None,
    tokenizer: PreTrainedTokenizerBase | None = None,
    model: PreTrainedModel | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run reproducible DistilBERT fine-tuning, checkpointing, and held-out evaluation.

    Accepting optional ``tokenizer`` and ``model`` instances enables fast offline
    unit testing without downloading weights from Hugging Face.
    """
    cfg = config or TrainingConfig(random_state=get_config().random_seed)
    set_seed(cfg.random_state)
    run_device = device or get_device()

    processed_dir = Path(cfg.processed_dir)
    output_dir = Path(cfg.output_dir)
    results_dir = Path(cfg.results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    train_df = _load_split(processed_dir, "train")
    val_df = _load_split(processed_dir, "val")
    test_df = _load_split(processed_dir, "test")

    text_col = cfg.text_column if cfg.text_column in train_df.columns else "text"

    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    if model is None:
        model = DistilBertForSequenceClassification.from_pretrained(
            cfg.model_name,
            num_labels=2,
            id2label={int(k): v for k, v in ID_TO_LABEL.items()},
            label2id={k: int(v) for k, v in LABEL_MAPPING.items()},
        )
    model.to(run_device)

    train_ds = PromptDataset(
        train_df[text_col].astype(str).tolist(),
        train_df["label"].astype(int).to_numpy(),
        tokenizer,
        max_length=cfg.max_length,
    )
    val_ds = PromptDataset(
        val_df[text_col].astype(str).tolist(),
        val_df["label"].astype(int).to_numpy(),
        tokenizer,
        max_length=cfg.max_length,
    )
    test_ds = PromptDataset(
        test_df[text_col].astype(str).tolist(),
        test_df["label"].astype(int).to_numpy(),
        tokenizer,
        max_length=cfg.max_length,
    )

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size * 2, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size * 2, shuffle=False)

    # Class imbalance handling strictly from training split.
    if cfg.use_class_weights:
        weights_tensor = compute_class_weights(train_df["label"].astype(int).to_numpy(), run_device)
        class_weights_list = [round(float(w), 4) for w in weights_tensor.detach().cpu().tolist()]
        criterion = nn.CrossEntropyLoss(weight=weights_tensor)
    else:
        class_weights_list = [1.0, 1.0]
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )
    total_steps = len(train_loader) * cfg.epochs
    warmup_steps = int(total_steps * cfg.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    use_cuda_amp = bool(cfg.use_amp and run_device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda") if use_cuda_amp else None

    history: list[dict[str, Any]] = []
    best_key: tuple[float, float] = (-1.0, float("-inf"))
    best_epoch = 0

    train_start = time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0

        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            labels = batch["labels"].to(run_device)
            inputs = {k: v.to(run_device) for k, v in batch.items() if k != "labels"}

            if scaler is not None:
                with torch.amp.autocast("cuda"):
                    logits = model(**inputs).logits
                    loss = criterion(logits, labels)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(**inputs).logits
                loss = criterion(logits, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                optimizer.step()

            scheduler.step()
            bs = labels.size(0)
            running_loss += float(loss.item()) * bs
            seen += bs

        train_loss = running_loss / max(seen, 1)
        val_loss, _, _, val_metrics = evaluate_model(model, val_loader, criterion, run_device)

        epoch_record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_accuracy": val_metrics["accuracy"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_f1": val_metrics["f1"],
            "val_roc_auc": val_metrics["roc_auc"],
            "val_pr_auc": val_metrics["pr_auc"],
            "val_fpr": val_metrics["false_positive_rate"],
        }
        history.append(epoch_record)
        print(
            f"Epoch {epoch}/{cfg.epochs} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_f1={val_metrics['f1']:.4f} | val_prec={val_metrics['precision']:.4f} | "
            f"val_rec={val_metrics['recall']:.4f}"
        )

        # Save best checkpoint by validation F1 (tie-break: lowest val_loss).
        key = (val_metrics["f1"], -val_loss)
        if key > best_key:
            best_key = key
            best_epoch = epoch
            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)

    training_duration_s = round(time.perf_counter() - train_start, 2)

    # Reload best saved checkpoint for unbiased held-out evaluation.
    best_model = DistilBertForSequenceClassification.from_pretrained(output_dir).to(run_device)
    val_loss_best, _, _, val_best_metrics = evaluate_model(best_model, val_loader, criterion, run_device)

    t0 = time.perf_counter()
    test_loss, y_test, test_probs, test_metrics = evaluate_model(
        best_model, test_loader, criterion, run_device
    )
    infer_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(y_test), 1)

    # Per-source held-out test metrics.
    per_source: dict[str, dict[str, Any]] = {}
    if "source" in test_df.columns:
        for src in sorted(test_df["source"].unique()):
            mask = (test_df["source"] == src).to_numpy()
            per_source[str(src)] = compute_binary_metrics(y_test[mask], test_probs[mask], threshold=0.5)

    # Per-attack-type recall on malicious test prompts.
    attack_type_recall: dict[str, dict[str, Any]] = {}
    if "attack_type" in test_df.columns:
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

    # Optional LLMail-Inject benign email FP evaluation.
    llmail_fp_eval: dict[str, Any] = {"available": False}
    fp_path = processed_dir / "llmail_fp_emails_clean.parquet"
    if not fp_path.is_file():
        fp_path = processed_dir / "llmail_fp_emails.parquet"
    if fp_path.is_file():
        fp_df = pd.read_parquet(fp_path)
        fp_col = text_col if text_col in fp_df.columns else "text"
        fp_ds = PromptDataset(
            fp_df[fp_col].astype(str).tolist(),
            np.zeros(len(fp_df), dtype=int),
            tokenizer,
            max_length=cfg.max_length,
        )
        fp_loader = DataLoader(fp_ds, batch_size=cfg.batch_size * 2, shuffle=False)
        _, _, fp_probs, _ = evaluate_model(best_model, fp_loader, criterion, run_device)
        fp_preds = (fp_probs >= 0.5).astype(int)
        llmail_fp_eval = {
            "available": True,
            "n_samples": int(len(fp_df)),
            "false_positives": int(fp_preds.sum()),
            "false_positive_rate": round(float(fp_preds.mean()), 4),
            "mean_malicious_prob": round(float(fp_probs.mean()), 4),
            "max_malicious_prob": round(float(fp_probs.max()), 4),
        }

    # Save training curves and test confusion matrix.
    _plot_training_curves(history, results_dir / "distilbert_training_curves.png")
    _plot_confusion_matrix(
        test_metrics["confusion_matrix"],
        results_dir / "distilbert_confusion_matrix.png",
        title="DistilBERT – Held-Out Test Confusion Matrix",
    )

    config_payload = {
        **asdict(cfg),
        "device": str(run_device),
        "class_weights": class_weights_list,
        "total_training_steps": total_steps,
        "warmup_steps": warmup_steps,
        "truncation": {
            "train_truncated": train_ds.truncated_count,
            "train_truncation_pct": round(train_ds.truncation_rate * 100, 2),
            "val_truncated": val_ds.truncated_count,
            "val_truncation_pct": round(val_ds.truncation_rate * 100, 2),
            "test_truncated": test_ds.truncated_count,
            "test_truncation_pct": round(test_ds.truncation_rate * 100, 2),
        },
        "split_sizes": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        },
    }

    metrics_payload = {
        "model_name": cfg.model_name,
        "best_epoch": best_epoch,
        "training_duration_seconds": training_duration_s,
        "device": str(run_device),
        "history": history,
        "validation_best": {"loss": round(val_loss_best, 4), **val_best_metrics},
        "test": {"loss": round(test_loss, 4), **test_metrics},
        "test_by_source": per_source,
        "test_attack_type_recall": attack_type_recall,
        "llmail_ood_benign_fp_eval": llmail_fp_eval,
        "inference_latency_ms_per_prompt": round(float(infer_ms), 4),
    }

    (results_dir / "distilbert_config.json").write_text(
        json.dumps(config_payload, indent=2), encoding="utf-8"
    )
    (results_dir / "distilbert_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )

    return {"config": config_payload, "metrics": metrics_payload}


def push_model_to_hub(
    repo_id: str,
    model_dir: Path = DISTILBERT_MODEL_DIR,
    private: bool = False,
) -> None:
    """Upload saved DistilBERT model and tokenizer to Hugging Face Hub.

    Reads authentication token from ``HF_TOKEN`` environment variable.
    Never hardcode tokens in code or notebooks.
    """
    token = os.getenv("HF_TOKEN")
    if not token:
        raise EnvironmentError("HF_TOKEN environment variable is required to push to Hugging Face Hub.")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = DistilBertForSequenceClassification.from_pretrained(model_dir)
    model.push_to_hub(repo_id, token=token, private=private)
    tokenizer.push_to_hub(repo_id, token=token, private=private)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune DistilBERT for PromptGuard.")
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_SEQ_LENGTH)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-class-weights", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--processed-dir", default=str(PROCESSED_DATA_DIR))
    parser.add_argument("--output-dir", default=str(DISTILBERT_MODEL_DIR))
    parser.add_argument("--results-dir", default=str(RESULTS_DIR))
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    cfg = TrainingConfig(
        model_name=args.model_name,
        max_length=args.max_length,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        epochs=args.epochs,
        random_state=args.seed,
        use_class_weights=not args.no_class_weights,
        use_amp=not args.no_amp,
        processed_dir=args.processed_dir,
        output_dir=args.output_dir,
        results_dir=args.results_dir,
    )
    out = train_distilbert(cfg)
    print(json.dumps(out["metrics"], indent=2))
