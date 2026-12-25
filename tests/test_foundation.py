"""Foundation tests verifying Segment 1 repository structure and configuration."""

from __future__ import annotations

import importlib
import json
import re
from pathlib import Path

import pytest

from src import config


REQUIRED_DIRECTORIES = (
    "data/raw",
    "data/processed",
    "notebooks",
    "src/preprocessing",
    "src/detection",
    "src/evaluation",
    "models/baseline",
    "models/distilbert",
    "backend",
    "frontend",
    "tests",
    "results",
)

REQUIRED_FILES = (
    "README.md",
    ".gitignore",
    "requirements.txt",
    "pyproject.toml",
    ".env.example",
    "data/README.md",
    "src/__init__.py",
    "src/config.py",
)

REQUIRED_NOTEBOOKS = (
    "notebooks/01_dataset_exploration.ipynb",
    "notebooks/02_data_preprocessing.ipynb",
    "notebooks/03_baseline_model.ipynb",
    "notebooks/04_distilbert_training.ipynb",
    "notebooks/05_model_evaluation.ipynb",
)


def test_required_directories_exist() -> None:
    """Every directory from the Segment 1 architecture should exist."""
    for rel_dir in REQUIRED_DIRECTORIES:
        path = config.PROJECT_ROOT / rel_dir
        assert path.is_dir(), f"Missing directory: {rel_dir}"


def test_required_files_exist() -> None:
    """Core configuration, documentation, and package files should exist."""
    for rel_file in REQUIRED_FILES:
        path = config.PROJECT_ROOT / rel_file
        assert path.is_file(), f"Missing file: {rel_file}"
        assert path.stat().st_size > 0, f"File is empty: {rel_file}"


def test_notebooks_are_valid_nbformat_v4() -> None:
    """All five planned notebooks should be valid nbformat v4 JSON files."""
    for rel_nb in REQUIRED_NOTEBOOKS:
        path = config.PROJECT_ROOT / rel_nb
        assert path.is_file(), f"Missing notebook: {rel_nb}"
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data.get("nbformat") == 4, f"Expected nbformat 4 in {rel_nb}"
        assert isinstance(data.get("cells"), list) and len(data["cells"]) >= 1
        assert "metadata" in data


@pytest.mark.parametrize(
    "module_name",
    [
        "src",
        "src.config",
        "src.preprocessing",
        "src.detection",
        "src.evaluation",
        "backend",
        "frontend",
    ],
)
def test_packages_import_cleanly(module_name: str) -> None:
    """All project packages and config modules should import without error."""
    module = importlib.import_module(module_name)
    assert module is not None


def test_config_relative_paths_and_schema() -> None:
    """Default paths should resolve inside PROJECT_ROOT with the agreed schema."""
    app_cfg = config.get_config()
    assert app_cfg.baseline_model_dir.resolve().is_relative_to(config.PROJECT_ROOT.resolve())
    assert app_cfg.distilbert_model_dir.resolve().is_relative_to(config.PROJECT_ROOT.resolve())
    assert config.DATASET_COLUMNS == ("text", "label", "source", "attack_type")
    assert config.LABEL_MAPPING == {"benign": 0, "malicious": 1}
    assert config.ID_TO_LABEL == {0: "benign", 1: "malicious"}
    assert config.DEFAULT_MODEL_NAME == "distilbert-base-uncased"
    assert config.DEFAULT_MAX_SEQ_LENGTH == 256
    assert config.DEFAULT_BATCH_SIZE == 16
    assert config.DEFAULT_LEARNING_RATE == 2e-5
    assert config.DEFAULT_EPOCHS == 3


def test_config_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """Environment variables should override default runtime settings."""
    monkeypatch.setenv("PROMPTGUARD_RANDOM_SEED", "123")
    monkeypatch.setenv("PROMPTGUARD_ML_WEIGHT", "0.8")
    monkeypatch.setenv("PROMPTGUARD_RULE_WEIGHT", "0.2")
    monkeypatch.setenv("PROMPTGUARD_SUSPICIOUS_THRESHOLD", "35")
    monkeypatch.setenv("PROMPTGUARD_MALICIOUS_THRESHOLD", "65")
    monkeypatch.setenv("PROMPTGUARD_API_PORT", "9000")

    app_cfg = config.get_config()
    assert app_cfg.random_seed == 123
    assert app_cfg.risk_scoring.ml_weight == pytest.approx(0.8)
    assert app_cfg.risk_scoring.rule_weight == pytest.approx(0.2)
    assert app_cfg.risk_scoring.suspicious_threshold == pytest.approx(35.0)
    assert app_cfg.risk_scoring.malicious_threshold == pytest.approx(65.0)
    assert app_cfg.api_port == 9000


def test_risk_scoring_validation_errors() -> None:
    """Invalid risk weights or thresholds must raise ValueError."""
    with pytest.raises(ValueError, match="sum to 1.0"):
        config.RiskScoringConfig(ml_weight=0.6, rule_weight=0.6)

    with pytest.raises(ValueError, match="non-negative"):
        config.RiskScoringConfig(ml_weight=-0.2, rule_weight=1.2)

    with pytest.raises(ValueError, match="Thresholds must satisfy"):
        config.RiskScoringConfig(suspicious_threshold=70.0, malicious_threshold=50.0)


def test_ensure_directories_is_idempotent() -> None:
    """Calling ensure_directories should succeed without modifying existing layout."""
    config.ensure_directories()
    for rel_dir in REQUIRED_DIRECTORIES:
        assert (config.PROJECT_ROOT / rel_dir).is_dir()


def test_no_hardcoded_local_machine_paths() -> None:
    """Configuration and documentation should use relative paths, not local user paths."""
    pattern = re.compile(r"(C:\\Users\\|/Users/|/home/[a-zA-Z0-9_-]+/)", re.IGNORECASE)
    for rel_path in ("src/config.py", "README.md", "data/README.md", ".env.example", "pyproject.toml"):
        content = (config.PROJECT_ROOT / rel_path).read_text(encoding="utf-8")
        assert pattern.search(content) is None, f"Found hardcoded local path in {rel_path}"


def test_gitignore_excludes_secrets_and_large_models() -> None:
    """`.gitignore` should protect against committing secrets and large checkpoints."""
    gitignore_text = (config.PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    for expected in (".env", ".venv/", "*.pt", "*.bin", "*.safetensors", "*.joblib"):
        assert expected in gitignore_text, f"Expected pattern '{expected}' in .gitignore"
