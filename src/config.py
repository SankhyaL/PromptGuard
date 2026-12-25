"""Centralized configuration and relative path definitions for PromptGuard.

All filesystem paths are derived relative to the repository root so the project
remains portable across local machines, CI runners, and Google Colab.
Environment variables can override runtime parameters without modifying code.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    # python-dotenv is optional during minimal foundation checks.
    pass


# Repository root resolved dynamically from src/config.py location.
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Core project directories.
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"
MODELS_DIR: Path = PROJECT_ROOT / "models"
BASELINE_MODEL_DIR: Path = MODELS_DIR / "baseline"
DISTILBERT_MODEL_DIR: Path = MODELS_DIR / "distilbert"
RESULTS_DIR: Path = PROJECT_ROOT / "results"
BACKEND_DIR: Path = PROJECT_ROOT / "backend"
FRONTEND_DIR: Path = PROJECT_ROOT / "frontend"
TESTS_DIR: Path = PROJECT_ROOT / "tests"

# Unified dataset schema and binary label mapping (established in Segment 2).
DATASET_COLUMNS: tuple[str, ...] = ("text", "label", "source", "attack_type")
LABEL_MAPPING: dict[str, int] = {"benign": 0, "malicious": 1}
ID_TO_LABEL: dict[int, str] = {0: "benign", 1: "malicious"}

# Default DistilBERT training hyperparameters (used starting Segment 4).
DEFAULT_MODEL_NAME: str = "distilbert-base-uncased"
DEFAULT_MAX_SEQ_LENGTH: int = 256
DEFAULT_BATCH_SIZE: int = 16
DEFAULT_LEARNING_RATE: float = 2e-5
DEFAULT_EPOCHS: int = 3


def _resolve_relative_path(env_var: str, default_relative: str) -> Path:
    """Resolve a path from an environment variable relative to PROJECT_ROOT."""
    raw = os.getenv(env_var, default_relative)
    candidate = Path(raw)
    if candidate.is_absolute():
        return candidate
    return PROJECT_ROOT / candidate


def _get_float_env(env_var: str, default: float) -> float:
    value = os.getenv(env_var)
    return float(value) if value is not None else default


def _get_int_env(env_var: str, default: int) -> int:
    value = os.getenv(env_var)
    return int(value) if value is not None else default


@dataclass(frozen=True)
class RiskScoringConfig:
    """Configurable weights and thresholds for the hybrid detection engine."""

    ml_weight: float = field(default_factory=lambda: _get_float_env("PROMPTGUARD_ML_WEIGHT", 0.75))
    rule_weight: float = field(
        default_factory=lambda: _get_float_env("PROMPTGUARD_RULE_WEIGHT", 0.25)
    )
    suspicious_threshold: float = field(
        default_factory=lambda: _get_float_env("PROMPTGUARD_SUSPICIOUS_THRESHOLD", 40.0)
    )
    malicious_threshold: float = field(
        default_factory=lambda: _get_float_env("PROMPTGUARD_MALICIOUS_THRESHOLD", 70.0)
    )

    def __post_init__(self) -> None:
        if self.ml_weight < 0 or self.rule_weight < 0:
            raise ValueError("Risk scoring weights must be non-negative.")
        if abs((self.ml_weight + self.rule_weight) - 1.0) > 1e-6:
            raise ValueError(
                f"Risk scoring weights must sum to 1.0 (got {self.ml_weight + self.rule_weight})."
            )
        if not (0.0 <= self.suspicious_threshold < self.malicious_threshold <= 100.0):
            raise ValueError(
                "Thresholds must satisfy 0 <= suspicious_threshold < malicious_threshold <= 100."
            )


@dataclass(frozen=True)
class AppConfig:
    """Top-level configuration container for PromptGuard."""

    random_seed: int = field(default_factory=lambda: _get_int_env("PROMPTGUARD_RANDOM_SEED", 42))
    baseline_model_dir: Path = field(
        default_factory=lambda: _resolve_relative_path(
            "PROMPTGUARD_BASELINE_MODEL_DIR", "models/baseline"
        )
    )
    distilbert_model_dir: Path = field(
        default_factory=lambda: _resolve_relative_path(
            "PROMPTGUARD_DISTILBERT_MODEL_DIR", "models/distilbert"
        )
    )
    api_host: str = field(default_factory=lambda: os.getenv("PROMPTGUARD_API_HOST", "127.0.0.1"))
    api_port: int = field(default_factory=lambda: _get_int_env("PROMPTGUARD_API_PORT", 8000))
    max_prompt_length: int = field(
        default_factory=lambda: _get_int_env("PROMPTGUARD_MAX_PROMPT_LENGTH", 10_000)
    )
    max_batch_size: int = field(
        default_factory=lambda: _get_int_env("PROMPTGUARD_MAX_BATCH_SIZE", 32)
    )
    api_base_url: str = field(
        default_factory=lambda: os.getenv("PROMPTGUARD_API_BASE_URL", "http://127.0.0.1:8000")
    )
    risk_scoring: RiskScoringConfig = field(default_factory=RiskScoringConfig)


def ensure_directories() -> None:
    """Ensure all standard project directories exist."""
    for directory in (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        NOTEBOOKS_DIR,
        BASELINE_MODEL_DIR,
        DISTILBERT_MODEL_DIR,
        RESULTS_DIR,
        BACKEND_DIR,
        FRONTEND_DIR,
        TESTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def get_config() -> AppConfig:
    """Build and return an AppConfig using the current environment."""
    return AppConfig()
