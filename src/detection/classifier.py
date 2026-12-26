"""Reusable ML classifier wrapper for PromptGuard (Segment 5).

Loads the fine-tuned DistilBERT checkpoint from ``models/distilbert/`` once
(with optional fallback to the TF-IDF + Logistic Regression baseline if
DistilBERT weights are absent). Supports:
- Sliding-window scoring for long prompts (> 256 tokens) using max aggregation
  so injections appended at the end of long documents are still inspected.
- Temperature scaling calibration loaded from ``results/hybrid_calibration.json``.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
from transformers import AutoTokenizer, DistilBertForSequenceClassification

from src.config import (
    BASELINE_MODEL_DIR,
    DEFAULT_MAX_SEQ_LENGTH,
    DISTILBERT_MODEL_DIR,
    RESULTS_DIR,
)


@dataclass(frozen=True)
class ClassifierPrediction:
    """Output from the ML classifier component."""

    backend: str
    raw_probability: float
    calibrated_probability: float
    temperature: float
    num_windows: int
    was_long_prompt: bool
    is_empty: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _load_default_temperature(calibration_path: Path | None = None) -> float:
    path = calibration_path or (RESULTS_DIR / "hybrid_calibration.json")
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            temp = float(data.get("temperature", 1.0))
            if temp > 0:
                return temp
        except Exception:
            pass
    return 1.0


class PromptClassifier:
    """Loaded DistilBERT (or optional TF-IDF fallback) prompt classifier."""

    def __init__(
        self,
        distilbert_dir: Path = DISTILBERT_MODEL_DIR,
        baseline_dir: Path = BASELINE_MODEL_DIR,
        max_length: int = DEFAULT_MAX_SEQ_LENGTH,
        stride: int = 192,
        max_windows: int = 6,
        temperature: float | None = None,
        allow_baseline_fallback: bool = True,
        device: str | None = None,
    ) -> None:
        self.max_length = max_length
        self.stride = stride
        self.max_windows = max(1, int(max_windows))
        self.distilbert_dir = Path(distilbert_dir)
        self.baseline_dir = Path(baseline_dir)
        self.temperature = (
            float(temperature) if temperature is not None else _load_default_temperature()
        )
        if self.temperature <= 0:
            raise ValueError("Calibration temperature must be > 0.")

        if device is not None:
            self.device = torch.device(device)
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")

        self.backend: str = ""
        self.tokenizer: Any = None
        self.model: Any = None
        self.vectorizer: Any = None

        self._load(allow_baseline_fallback=allow_baseline_fallback)

    def _load(self, allow_baseline_fallback: bool) -> None:
        has_distilbert = (self.distilbert_dir / "config.json").is_file() and (
            (self.distilbert_dir / "model.safetensors").is_file()
            or (self.distilbert_dir / "pytorch_model.bin").is_file()
        )
        if has_distilbert:
            self.tokenizer = AutoTokenizer.from_pretrained(self.distilbert_dir)
            self.model = DistilBertForSequenceClassification.from_pretrained(
                self.distilbert_dir
            ).to(self.device)
            self.model.eval()
            self.backend = "distilbert"
            return

        has_baseline = (self.baseline_dir / "tfidf_vectorizer.joblib").is_file() and (
            self.baseline_dir / "logistic_regression.joblib"
        ).is_file()
        if allow_baseline_fallback and has_baseline:
            self.vectorizer = joblib.load(self.baseline_dir / "tfidf_vectorizer.joblib")
            self.model = joblib.load(self.baseline_dir / "logistic_regression.joblib")
            self.backend = "tfidf_logistic_regression_fallback"
            return

        raise FileNotFoundError(
            f"No trained model found in {self.distilbert_dir} (or fallback {self.baseline_dir})."
        )

    def _tokenize_windows(self, text: str) -> tuple[list[list[int]], bool]:
        """Split long texts into overlapping token windows of length <= max_length."""
        encoded = self.tokenizer(
            text,
            add_special_tokens=False,
            truncation=False,
            verbose=False,
        )["input_ids"]
        content_limit = self.max_length - 2  # reserve [CLS] and [SEP]
        cls_id = self.tokenizer.cls_token_id
        sep_id = self.tokenizer.sep_token_id

        if len(encoded) <= content_limit:
            return [[cls_id] + encoded + [sep_id]], False

        windows: list[list[int]] = []
        step = max(1, min(self.stride, content_limit))
        start = 0
        while start < len(encoded):
            chunk = encoded[start : start + content_limit]
            windows.append([cls_id] + chunk + [sep_id])
            if start + content_limit >= len(encoded):
                break
            start += step

        # Cap window count for ultra-long inputs (prevents latency DoS) while
        # always retaining both the opening and trailing windows.
        if len(windows) > self.max_windows:
            head_count = self.max_windows // 2
            tail_count = self.max_windows - head_count
            windows = windows[:head_count] + windows[-tail_count:]
        return windows, True

    @torch.no_grad()
    def predict_logit_diff(self, text: str) -> tuple[float, int, bool]:
        """Return max malicious-vs-benign logit margin across sliding windows."""
        if self.backend != "distilbert":
            raise RuntimeError("predict_logit_diff is only supported for the DistilBERT backend.")

        windows, is_long = self._tokenize_windows(text)
        max_len = max(len(w) for w in windows)
        pad_id = self.tokenizer.pad_token_id or 0

        input_ids = [w + [pad_id] * (max_len - len(w)) for w in windows]
        attention_mask = [[1] * len(w) + [0] * (max_len - len(w)) for w in windows]

        ids_t = torch.tensor(input_ids, dtype=torch.long, device=self.device)
        mask_t = torch.tensor(attention_mask, dtype=torch.long, device=self.device)

        logits = self.model(input_ids=ids_t, attention_mask=mask_t).logits
        # Softmax probability of class 1 equals sigmoid(logit_1 - logit_0).
        diffs = (logits[:, 1] - logits[:, 0]).detach().cpu().numpy()
        return float(np.max(diffs)), len(windows), is_long

    def predict(self, text: str) -> ClassifierPrediction:
        """Predict raw and calibrated malicious probability for a single prompt."""
        if not text or not str(text).strip():
            return ClassifierPrediction(
                backend=self.backend,
                raw_probability=0.0,
                calibrated_probability=0.0,
                temperature=self.temperature,
                num_windows=0,
                was_long_prompt=False,
                is_empty=True,
            )

        clean_str = str(text).strip()
        if self.backend == "distilbert":
            logit_diff, n_win, is_long = self.predict_logit_diff(clean_str)
            raw_p = _sigmoid(logit_diff)
            cal_p = _sigmoid(logit_diff / self.temperature)
            return ClassifierPrediction(
                backend=self.backend,
                raw_probability=round(raw_p, 6),
                calibrated_probability=round(cal_p, 6),
                temperature=round(self.temperature, 4),
                num_windows=n_win,
                was_long_prompt=is_long,
            )

        # Baseline fallback path.
        raw_p = float(self.model.predict_proba(self.vectorizer.transform([clean_str]))[0, 1])
        clipped = min(max(raw_p, 1e-6), 1.0 - 1e-6)
        logit = math.log(clipped / (1.0 - clipped))
        cal_p = _sigmoid(logit / self.temperature)
        return ClassifierPrediction(
            backend=self.backend,
            raw_probability=round(raw_p, 6),
            calibrated_probability=round(cal_p, 6),
            temperature=round(self.temperature, 4),
            num_windows=1,
            was_long_prompt=False,
        )

    def predict_batch(self, texts: list[str]) -> list[ClassifierPrediction]:
        """Predict raw and calibrated probabilities for a batch of prompts."""
        return [self.predict(t) for t in texts]
