"""FastAPI backend for PromptGuard (Segment 7).

Loads the hybrid detection engine once at startup via FastAPI ``lifespan`` and
reuses the loaded model across all requests. Analytics in ``/metrics`` are
strictly aggregate — submitted prompt contents are never stored or logged.

Run locally:
    uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
Swagger UI:
    http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import logging
import threading
import time
from collections import Counter
from contextlib import asynccontextmanager
from typing import Any, Callable

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    BatchAnalyzeRequest,
    BatchAnalyzeResponse,
    HealthResponse,
    MetricsResponse,
)
from src.config import get_config
from src.detection.risk_scoring import AnalysisResult, HybridDetector

logger = logging.getLogger("promptguard.api")


class AggregateMetricsTracker:
    """Thread-safe, privacy-preserving in-memory analytics tracker."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.started_at = time.monotonic()
        self.total_analyzed = 0
        self.risk_score_sum = 0.0
        self.latency_ms_sum = 0.0
        self.prediction_counts: Counter[str] = Counter()
        self.action_counts: Counter[str] = Counter()
        self.signal_counts: Counter[str] = Counter()
        self.risk_buckets: dict[str, int] = {
            "0-19": 0,
            "20-39": 0,
            "40-59": 0,
            "60-79": 0,
            "80-100": 0,
        }

    def record(self, result: AnalysisResult, latency_ms: float) -> None:
        """Record aggregate metrics only (never stores prompt text)."""
        score = result.risk_score
        if score < 20:
            bucket = "0-19"
        elif score < 40:
            bucket = "20-39"
        elif score < 60:
            bucket = "40-59"
        elif score < 80:
            bucket = "60-79"
        else:
            bucket = "80-100"

        with self._lock:
            self.total_analyzed += 1
            self.risk_score_sum += float(score)
            self.latency_ms_sum += float(latency_ms)
            self.prediction_counts[result.prediction] += 1
            self.action_counts[result.recommended_action] += 1
            self.risk_buckets[bucket] += 1
            for sig in result.detected_signals:
                self.signal_counts[sig] += 1

    def snapshot(self, model_backend: str) -> MetricsResponse:
        with self._lock:
            total = self.total_analyzed
            avg_risk = (self.risk_score_sum / total) if total else 0.0
            avg_lat = (self.latency_ms_sum / total) if total else 0.0
            return MetricsResponse(
                total_analyzed=total,
                prediction_counts={
                    "benign": self.prediction_counts.get("benign", 0),
                    "suspicious": self.prediction_counts.get("suspicious", 0),
                    "malicious": self.prediction_counts.get("malicious", 0),
                },
                action_counts={
                    "allow": self.action_counts.get("allow", 0),
                    "review": self.action_counts.get("review", 0),
                    "block": self.action_counts.get("block", 0),
                },
                signal_counts=dict(sorted(self.signal_counts.items())),
                risk_score_buckets=dict(self.risk_buckets),
                avg_risk_score=round(avg_risk, 2),
                avg_latency_ms=round(avg_lat, 2),
                model_backend=model_backend,
                uptime_seconds=round(time.monotonic() - self.started_at, 2),
            )


def _to_response(result: AnalysisResult, latency_ms: float) -> AnalyzeResponse:
    payload = result.to_dict()
    payload["latency_ms"] = round(latency_ms, 2)
    return AnalyzeResponse(**payload)


def create_app(detector_factory: Callable[[], HybridDetector] | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    factory = detector_factory or HybridDetector

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.metrics = AggregateMetricsTracker()
        app.state.detector = None
        app.state.load_error = None
        try:
            logger.info("Loading PromptGuard HybridDetector on application startup...")
            app.state.detector = factory()
            logger.info("Loaded backend: %s", app.state.detector.classifier.backend)
        except Exception as exc:
            logger.exception("Failed to load PromptGuard detector during startup.")
            app.state.load_error = str(exc)
        yield
        app.state.detector = None

    app = FastAPI(
        title="PromptGuard API",
        version="0.1.0",
        description=(
            "Hybrid transformer-based prompt injection and jailbreak detection API. "
            "Combines fine-tuned DistilBERT, context-aware heuristic rules, calibrated "
            "thresholds, and heuristic composite risk scoring (0–100). "
            "Prompt contents are never stored or logged in analytics."
        ),
        lifespan=lifespan,
    )

    cfg = get_config()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:8501",
            "http://127.0.0.1:8501",
            f"http://{cfg.api_host}:{cfg.api_port}",
        ],
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        errors = [
            {
                "loc": list(err.get("loc", ())),
                "msg": str(err.get("msg", "Invalid input")),
                "type": str(err.get("type", "validation_error")),
            }
            for err in exc.errors()
        ]
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={"error": "validation_error", "details": errors},
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled exception on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error": "internal_server_error",
                "message": "An unexpected error occurred while processing the request.",
            },
        )

    def _require_detector(request: Request) -> HybridDetector:
        detector = request.app.state.detector
        if detector is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Detection model is not loaded. Check /health for details.",
            )
        return detector

    @app.get("/", include_in_schema=False)
    def root() -> dict[str, Any]:
        return {
            "service": "PromptGuard API",
            "version": app.version,
            "docs_url": "/docs",
            "health_url": "/health",
        }

    @app.get("/health", response_model=HealthResponse, tags=["System"])
    def health(request: Request) -> HealthResponse:
        detector = request.app.state.detector
        metrics: AggregateMetricsTracker = request.app.state.metrics
        uptime = round(time.monotonic() - metrics.started_at, 2)
        if detector is None:
            return HealthResponse(
                status="degraded",
                model_loaded=False,
                model_backend="unavailable",
                uptime_seconds=uptime,
                error=request.app.state.load_error,
            )

        rcfg = detector.risk_scorer.config
        return HealthResponse(
            status="healthy",
            model_loaded=True,
            model_backend=detector.classifier.backend,
            uptime_seconds=uptime,
            temperature=round(float(detector.classifier.temperature), 4),
            weights={"ml_weight": rcfg.ml_weight, "rule_weight": rcfg.rule_weight},
            thresholds={
                "suspicious_threshold": rcfg.suspicious_threshold,
                "malicious_threshold": rcfg.malicious_threshold,
            },
        )

    @app.post("/analyze", response_model=AnalyzeResponse, tags=["Detection"])
    def analyze_prompt(payload: AnalyzeRequest, request: Request) -> AnalyzeResponse:
        detector = _require_detector(request)
        metrics: AggregateMetricsTracker = request.app.state.metrics

        t0 = time.perf_counter()
        result = detector.analyze(payload.text)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        metrics.record(result, latency_ms)
        return _to_response(result, latency_ms)

    @app.post("/analyze/batch", response_model=BatchAnalyzeResponse, tags=["Detection"])
    def analyze_batch(payload: BatchAnalyzeRequest, request: Request) -> BatchAnalyzeResponse:
        detector = _require_detector(request)
        metrics: AggregateMetricsTracker = request.app.state.metrics

        batch_start = time.perf_counter()
        responses: list[AnalyzeResponse] = []
        for text in payload.prompts:
            t0 = time.perf_counter()
            result = detector.analyze(text)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            metrics.record(result, latency_ms)
            responses.append(_to_response(result, latency_ms))
        total_ms = (time.perf_counter() - batch_start) * 1000.0

        return BatchAnalyzeResponse(
            total=len(responses),
            results=responses,
            total_latency_ms=round(total_ms, 2),
        )

    @app.get("/metrics", response_model=MetricsResponse, tags=["Analytics"])
    def get_metrics(request: Request) -> MetricsResponse:
        detector = request.app.state.detector
        metrics: AggregateMetricsTracker = request.app.state.metrics
        backend = detector.classifier.backend if detector is not None else "unavailable"
        return metrics.snapshot(model_backend=backend)

    return app


app = create_app()
