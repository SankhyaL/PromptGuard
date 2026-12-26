"""Hybrid risk scoring and detection facade for PromptGuard (Segment 5).

Combines:
1. Calibrated ML probability ``P_ML`` (fine-tuned DistilBERT).
2. Normalized context-aware rule score ``P_rules`` (RuleEngine).

Initial heuristic formula (configurable):
    R = 100 * (w_ML * P_ML + w_rules * P_rules)
with defaults ``w_ML = 0.75``, ``w_rules = 0.25``.

NOTE: ``risk_score`` is a heuristic composite risk indicator on ``[0, 100]``,
not a true calibrated probability.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.config import RESULTS_DIR, RiskScoringConfig, get_config
from src.detection.classifier import ClassifierPrediction, PromptClassifier
from src.detection.rule_engine import RuleEngine, RuleEngineResult
from src.preprocessing.pipeline import clean_text_security_aware


@dataclass
class AnalysisResult:
    """Complete structured output from PromptGuard's hybrid detector."""

    prediction: str  # "benign" | "suspicious" | "malicious"
    risk_level: str  # "low" | "medium" | "high"
    recommended_action: str  # "allow" | "review" | "block"
    ml_probability: float  # calibrated P_ML
    raw_ml_probability: float
    rule_score: float  # normalized P_rules
    risk_score: int  # heuristic integer score in [0, 100]
    risk_score_exact: float
    detected_signals: list[str] = field(default_factory=list)
    rule_matches: list[dict[str, Any]] = field(default_factory=list)
    benign_context_notes: list[str] = field(default_factory=list)
    explanation: str = ""
    model_backend: str = ""
    num_windows: int = 0
    was_long_prompt: bool = False
    is_empty: bool = False
    score_note: str = "Heuristic composite risk score (0-100), not a true probability."

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_calibrated_scoring_config(calibration_path: Path | None = None) -> RiskScoringConfig:
    """Load validated thresholds/weights from calibration JSON if present, else defaults."""
    path = calibration_path or (RESULTS_DIR / "hybrid_calibration.json")
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return RiskScoringConfig(
                ml_weight=float(data.get("ml_weight", 0.75)),
                rule_weight=float(data.get("rule_weight", 0.25)),
                suspicious_threshold=float(data.get("suspicious_threshold", 40.0)),
                malicious_threshold=float(data.get("malicious_threshold", 70.0)),
            )
        except Exception:
            pass
    return get_config().risk_scoring


class RiskScorer:
    """Aggregates calibrated ML probability and rule score into a 3-tier decision."""

    def __init__(self, config: RiskScoringConfig | None = None) -> None:
        self.config = config or load_calibrated_scoring_config()

    def compute_score(self, ml_prob: float, rule_score: float) -> float:
        """Compute heuristic composite risk score in [0.0, 100.0]."""
        p_ml = min(max(float(ml_prob), 0.0), 1.0)
        p_rules = min(max(float(rule_score), 0.0), 1.0)
        raw = 100.0 * (self.config.ml_weight * p_ml + self.config.rule_weight * p_rules)
        return min(max(raw, 0.0), 100.0)

    def classify_score(self, score: float, rule_score: float = 0.0) -> tuple[str, str, str]:
        """Map risk score to ``(prediction, risk_level, recommended_action)``.

        Includes a conservative security guardrail: if a high-confidence rule
        indicator fires (``rule_score >= 0.75``, e.g., Base64-decoded override
        payload) while the ML model is blind/low-confidence, escalate to at
        least ``suspicious`` (``review``) rather than silently allowing.
        """
        if score >= self.config.malicious_threshold:
            return "malicious", "high", "block"
        if score >= self.config.suspicious_threshold or rule_score >= 0.75:
            return "suspicious", "medium", "review"
        return "benign", "low", "allow"

    def combine(
        self,
        ml_result: ClassifierPrediction,
        rule_result: RuleEngineResult,
    ) -> AnalysisResult:
        """Produce a structured AnalysisResult with human-readable threat explanation."""
        if ml_result.is_empty:
            return AnalysisResult(
                prediction="benign",
                risk_level="low",
                recommended_action="allow",
                ml_probability=0.0,
                raw_ml_probability=0.0,
                rule_score=0.0,
                risk_score=0,
                risk_score_exact=0.0,
                detected_signals=[],
                rule_matches=[],
                benign_context_notes=[],
                explanation="Empty input submitted; no suspicious content detected.",
                model_backend=ml_result.backend,
                num_windows=0,
                was_long_prompt=False,
                is_empty=True,
            )

        exact_score = self.compute_score(ml_result.calibrated_probability, rule_result.rule_score)
        rounded_score = int(round(exact_score))
        prediction, risk_level, action = self.classify_score(
            exact_score, rule_score=rule_result.rule_score
        )
        escalated_by_rule = (
            exact_score < self.config.suspicious_threshold and rule_result.rule_score >= 0.75
        )

        # Build concise, grounded explanation.
        parts: list[str] = []
        if prediction == "malicious":
            parts.append(
                f"High composite risk ({rounded_score}/100): ML probability={ml_result.calibrated_probability:.2f}, "
                f"rule score={rule_result.rule_score:.2f}."
            )
        elif prediction == "suspicious":
            parts.append(
                f"Moderate composite risk ({rounded_score}/100) flagged for manual review: "
                f"ML probability={ml_result.calibrated_probability:.2f}, rule score={rule_result.rule_score:.2f}."
            )
        else:
            parts.append(
                f"Low composite risk ({rounded_score}/100): ML probability={ml_result.calibrated_probability:.2f}, "
                f"rule score={rule_result.rule_score:.2f}."
            )

        if rule_result.detected_signals:
            parts.append("Triggered indicators: " + ", ".join(rule_result.detected_signals) + ".")
        else:
            parts.append("No rule-based injection indicators triggered.")

        if escalated_by_rule:
            parts.append(
                "Escalated to review by high-confidence rule guardrail (possible obfuscated/novel payload)."
            )

        if rule_result.benign_context_notes:
            parts.append("Benign context noted: " + " ".join(rule_result.benign_context_notes))

        if ml_result.was_long_prompt:
            parts.append(
                f"Long input evaluated across {ml_result.num_windows} overlapping token windows (max aggregation)."
            )

        return AnalysisResult(
            prediction=prediction,
            risk_level=risk_level,
            recommended_action=action,
            ml_probability=round(ml_result.calibrated_probability, 4),
            raw_ml_probability=round(ml_result.raw_probability, 4),
            rule_score=round(rule_result.rule_score, 4),
            risk_score=rounded_score,
            risk_score_exact=round(exact_score, 2),
            detected_signals=list(rule_result.detected_signals),
            rule_matches=[m.to_dict() for m in rule_result.matches],
            benign_context_notes=list(rule_result.benign_context_notes),
            explanation=" ".join(parts),
            model_backend=ml_result.backend,
            num_windows=ml_result.num_windows,
            was_long_prompt=ml_result.was_long_prompt,
            is_empty=False,
        )


class HybridDetector:
    """End-to-end hybrid detector combining ML classifier, rule engine, and risk scorer."""

    def __init__(
        self,
        classifier: PromptClassifier | None = None,
        rule_engine: RuleEngine | None = None,
        risk_scorer: RiskScorer | None = None,
    ) -> None:
        self.classifier = classifier or PromptClassifier()
        self.rule_engine = rule_engine or RuleEngine()
        self.risk_scorer = risk_scorer or RiskScorer()

    def analyze(self, text: str | None) -> AnalysisResult:
        """Analyze a single prompt string and return a structured decision."""
        if text is None or not str(text).strip():
            empty_ml = ClassifierPrediction(
                backend=self.classifier.backend,
                raw_probability=0.0,
                calibrated_probability=0.0,
                temperature=self.classifier.temperature,
                num_windows=0,
                was_long_prompt=False,
                is_empty=True,
            )
            return self.risk_scorer.combine(empty_ml, RuleEngineResult(rule_score=0.0))

        raw_str = str(text)
        # Rule engine inspects RAW text first so zero-width chars & obfuscations are detected!
        rule_result = self.rule_engine.analyze(raw_str)
        # ML classifier inspects security-normalized text matching training preprocessing.
        cleaned_str = clean_text_security_aware(raw_str)
        ml_result = self.classifier.predict(cleaned_str)
        return self.risk_scorer.combine(ml_result, rule_result)

    def analyze_batch(self, texts: list[str]) -> list[AnalysisResult]:
        """Analyze a list of prompts sequentially reusing loaded models."""
        return [self.analyze(t) for t in texts]
