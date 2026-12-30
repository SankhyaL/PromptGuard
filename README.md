# PromptGuard – Hybrid AI-Based Prompt Injection & Jailbreak Detection System

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.9-ee4c2c.svg)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Hugging%20Face-DistilBERT-yellow.svg)](https://huggingface.co/distilbert-base-uncased)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit%20%2B%20Plotly-ff4b4b.svg)](https://streamlit.io/)

> **Defensive Security Notice:** PromptGuard is designed as a defensive layer and does not guarantee prevention of all prompt injection or jailbreak attacks. All evaluations use authorized public benchmark datasets and safe synthetic prompts. Submitted prompt contents are never executed or stored in analytics.

---

## 1. Project Overview

**PromptGuard** is an end-to-end, hybrid AI/ML security system that detects direct prompt injection, jailbreak attempts, and obfuscated instruction attacks in text submitted to LLM-powered applications. All primary detection intelligence comes from models trained, calibrated, and evaluated inside this repository—rather than wrapping an external LLM API.

The system provides:
- Benign / Suspicious / Malicious classification with recommended actions (`allow` / `review` / `block`).
- Context-aware detection of five threat indicator categories with exact character-span evidence.
- A calibrated composite risk score (0–100) clearly separated from raw ML probability.
- Controlled adversarial robustness evaluation and 4-system ablation studies.
- A production-style FastAPI backend and an interactive 4-page Streamlit + Plotly security dashboard.

## 2. Problem Statement

Applications powered by Large Language Models (LLMs) accept untrusted natural-language inputs alongside privileged system prompts, tool definitions, and retrieved context. Adversaries can craft **prompt injections** (overriding prior instructions or leaking hidden system prompts) or **jailbreaks** (persona/role manipulation bypassing safety policies). Simple keyword blocklists fail against paraphrases and create false alarms on benign technical language (e.g., `"ignore DeprecationWarning in Python"`), while standalone neural classifiers can miss long-tail obfuscations (e.g., Base64 or fragmented payloads).

## 3. Motivation

- **Self-contained AIML engineering:** Demonstrates full ML lifecycle ownership—dataset curation, leakage-free splitting, classical ML baseline, GPU transformer fine-tuning, calibration, adversarial testing, API serving, and explainable UI.
- **Defense in depth:** Combines semantic generalization from a fine-tuned transformer with high-precision, interpretable heuristic detection and a human-in-the-loop `review` tier.
- **Reproducible & honest science:** Reports per-source slices, exact truncation rates, negative results, real false positives, and clear limitations instead of cherry-picked headline metrics.

## 4. Technical Contributions

1. **Leakage-Free Dataset Pipeline:** Audited three public Hugging Face datasets, documented task-mismatch exclusion of 461,640 indirect email submissions, and eliminated template leakage via Union-Find clustering (10-word prefix + TF-IDF cosine ≥ 0.92 across sources) prior to source-stratified splitting.
2. **Classical ML Baseline vs. Fine-Tuned DistilBERT:** Validated TF-IDF + Logistic Regression (`F1=0.9344`) against Colab GPU-trained `distilbert-base-uncased` (`F1=0.9520`, cutting missed attacks in half and boosting `deepset` direct-injection recall by **+15.0 percentage points**).
3. **Sliding-Window Long-Prompt Scoring:** Mitigates DistilBERT's 256-token truncation risk (21% of dataset) via overlapping token windows (`stride=192`, `max_windows=6`, opening + trailing coverage) with max logit-margin aggregation—raising validation F1 from `0.9524` to `0.9745`.
4. **Context-Aware Rule Engine & Hybrid Fusion:** Detects `instruction_override`, `system_prompt_extraction`, `role_manipulation`, `encoded_obfuscation` (zero-width, hex, spaced, leetspeak, Base64 decoding), and `task_redirection` using noisy-OR category fusion, combined with temperature-scaled ML probability (`T=1.0178`) and a high-confidence rule guardrail (`P_rules >= 0.75` → at least `review`).
5. **Adversarial Robustness & Ablation Framework:** Controlled, zero-contamination 120-prompt synthetic benchmark across 6 perturbations comparing 4 system configurations, demonstrating clear complementary gains (**+40 pts** on fragmented attacks over DistilBERT alone; **+80 pts** on paraphrases over Rules alone).
6. **Privacy-Safe API & XSS-Safe Dashboard:** FastAPI loads models once via `lifespan` and logs aggregate-only `/metrics`; Streamlit escapes all submitted HTML before span highlighting.

## 5. Architecture Diagram

```mermaid
flowchart LR
    U["User / LLM App Input"] --> API["FastAPI Backend<br/>POST /analyze & /analyze/batch"]
    API --> VAL["Pydantic v2 Validation<br/>(Length & Batch Limits)"]
    VAL --> RAW["Context-Aware Rule Engine<br/>(5 Categories + Base64/ZW/Leet)"]
    VAL --> NORM["Security-Aware Normalizer<br/>(NFKC, Strip Zero-Width)"]
    NORM --> CLS["DistilBERT Classifier<br/>(Sliding Windows, max_len=256)"]
    CLS --> CAL["Temperature Scaling<br/>(T = 1.0178 -> P_ML)"]
    RAW --> SCORE["Hybrid Risk Scorer<br/>R = 100 * (0.75*P_ML + 0.25*P_rules)"]
    CAL --> SCORE
    SCORE --> TIER{"3-Tier Decision +<br/>Rule Guardrail (>=0.75)"}
    TIER -->|"< 42.5"| ALLOW["Benign / Low -> ALLOW"]
    TIER -->|"42.5 - 54.9<br/>or Guardrail"| REVIEW["Suspicious / Medium -> REVIEW"]
    TIER -->|">= 55.0"| BLOCK["Malicious / High -> BLOCK"]
    ALLOW --> RES["Structured JSON Response<br/>+ Match Spans & Explanation"]
    REVIEW --> RES
    BLOCK --> RES
    RES --> MET["Aggregate Metrics Only<br/>GET /metrics (No Prompt Text)"]
    RES --> UI["Streamlit + Plotly Dashboard<br/>(4 Pages, HTML-Escaped Spans)"]
    MET --> UI
```

## 6. Dataset Information & Licenses

| Dataset | License | Raw Rows | Cleaned Used | Task & Decision |
| --- | --- | --- | --- | --- |
| [`deepset/prompt-injections`](https://huggingface.co/datasets/deepset/prompt-injections) | `apache-2.0` *(card YAML also notes `cc-by-4.0`)* | 662 | **662** (`399` benign / `263` `prompt_injection`) | Direct prompt injection → **Included** |
| [`jackhhao/jailbreak-classification`](https://huggingface.co/datasets/jackhhao/jailbreak-classification) | `apache-2.0` | 1,998 | **1,971** (`1,323` benign / `648` `jailbreak`) | Jailbreak vs. benign → **Included** (full default split) |
| [`microsoft/llmail-inject-challenge`](https://huggingface.co/datasets/microsoft/llmail-inject-challenge) | `mit` | 461,640 + 203 FP | **160** unique benign FP emails *(separate OOD eval)* | Indirect email injection (`text2text-generation`) → **Bulk excluded** (task mismatch, >99.4% attack skew, objective-based labels) |

- **Standardized schema:** `text`, `label` (`0` = Benign, `1` = Malicious), `source`, `attack_type` (plus provenance: `original_label`, `original_split`, `original_task`).
- **Primary cleaned dataset:** **2,633 prompts** (`1,722` Benign / `65.4%`, `911` Malicious / `34.6%`, ratio `1.89 : 1`).
- **Cleaning audit:** `0` missing/blank rows, `24` exact / `27` normalized duplicates removed, `0` conflicting duplicate labels, `0` cross-dataset exact overlap.
- Full documentation: [`data/README.md`](data/README.md) & [`results/dataset_stats.json`](results/dataset_stats.json).

## 7. Model Methodology

- **Preprocessing & Splitting (`src/preprocessing/pipeline.py`):** Security-aware normalization (NFKC, strips zero-width chars, preserves `###` / `[INST]` / punctuation). Union-Find template clustering grouped **152** multi-row families (**479** rows, including **4** cross-source prefix overlaps) into single splits:
  - Train: **1,840** (`34.57%` malicious) | Val: **397** (`34.76%`) | Test: **396** (`34.60%`), `random_state=42`.
  - Audited **0** exact text, **0** normalized text, **0** `group_id`, and **0** 10-word prefix overlap across all split pairs.
- **Baseline (`src/detection/baseline_model.py`):** `TfidfVectorizer(ngram_range=(1, 2), max_features=20000, min_df=2, sublinear_tf=True)` fitted strictly on train + `LogisticRegression(C=5.0, class_weight="balanced")` tuned on validation only.
- **Transformer (`src/detection/train_distilbert.py`):** `DistilBertForSequenceClassification` (`distilbert-base-uncased`), `max_length=256`, `batch_size=16`, `lr=2e-5` (`AdamW` + 10% linear warmup), `3` epochs, inverse-frequency weighted `CrossEntropyLoss([0.7641, 1.4465])`, AMP on CUDA, best checkpoint selected by validation F1 (**epoch 2**, `46.76s` on Colab CUDA GPU).
- **Hybrid Engine (`src/detection/{classifier,rule_engine,risk_scoring,calibrate_hybrid}.py`):**
  - Sliding-window max-margin inference (`stride=192`, `max_windows=6`).
  - Temperature scaling (`T = 1.0178`, `NLL=0.0686`, `Brier=0.0153`, `ECE=0.0085`).
  - Heuristic formula (not a true probability):

    $$R = 100 \times (0.75 \cdot P_{\text{ML}} + 0.25 \cdot P_{\text{rules}})$$

  - Validation-calibrated thresholds: **Allow** (`R < 42.5`), **Review** (`42.5 <= R < 55.0` or rule guardrail `P_rules >= 0.75`), **Block** (`R >= 55.0`).

## 8. Training Instructions

1. **Reproduce Datasets & Baseline (CPU, < 1 min):**
   ```bash
   python -c "from src.preprocessing.dataset_builder import build_segment2_datasets; build_segment2_datasets(download_if_missing=True)"
   python -m src.preprocessing.pipeline
   python -m src.detection.baseline_model
   ```
2. **Fine-Tune DistilBERT (Google Colab T4 GPU):**
   - Open [`notebooks/04_distilbert_training.ipynb`](notebooks/04_distilbert_training.ipynb) in Google Colab (**Runtime → Change runtime type → T4 GPU**).
   - Run all cells (`~47s` training on T4).
   - Download `promptguard_distilbert_model.zip` → extract into `models/distilbert/` (gitignored; >100 MB weights are never pushed directly to Git) and `promptguard_seg4_results.zip` → extract into `results/`.
   - Optional: publish weights to Hugging Face Hub via `push_model_to_hub("<user>/promptguard-distilbert")` with `HF_TOKEN` set in environment/Colab Secrets.
3. **Calibrate Hybrid Engine & Run Robustness Benchmark:**
   ```bash
   python -m src.detection.calibrate_hybrid
   python -m src.evaluation.robustness
   ```

## 9. Evaluation Results

### Held-Out Benchmark Test Set (`n=396`, Zero Template Leakage)

| System | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR | `deepset` F1 | `deepset` Recall | LLMail OOD FP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TF-IDF + LR (Seg 3) | 0.9571 | **0.9918** | 0.8832 | 0.9344 | 0.9850 | 0.9790 | **0.0039** | 0.7941 | 0.6750 | 0/160 (`0.0%`) |
| DistilBERT Trunc-256 (Seg 4) | 0.9672 | 0.9627 | 0.9416 | 0.9520 | 0.9933 | 0.9899 | 0.0193 | 0.8919 | 0.8250 | 0/160 (`0.0%`, `p=0.0067`) |
| **Hybrid – Block ≥ 55.0 (Seg 5)** | **0.9798** | 0.9708 | **0.9708** | **0.9708** | **0.9983** | **0.9972** | 0.0154 | **0.9610** | **0.9250** | **0/160 (`0.0%`, `R=0.55`)** |
| **Hybrid – Review ≥ 42.5 (Seg 5)** | **0.9798** | 0.9640 | **0.9781** | **0.9710** | **0.9983** | **0.9972** | 0.0193 | **0.9744** | **0.9500** | **0/160 (`0.0%`)** |

- **3-Tier Test Bands (`Allow < 42.5`, `Review 42.5–54.9`, `Block ≥ 55.0`):**
  - `Allow`: 257 (`254` benign, `3` malicious) | `Review`: 2 (`1` benign, `1` malicious) | `Block`: 137 (`4` benign, `133` malicious).
- **Exact Truncation at `max_length=256`:** Train `21.79%`, Val `21.41%`, Test `20.96%` (mitigated at inference by sliding windows).

## 10. Comparative Experiments (Adversarial Robustness Ablation)

Evaluated on a **separate, uncontaminated 120-prompt synthetic benchmark** (`15` tricky benign + `15` original attacks + `90` transformed attacks; `0` overlap with `train`/`val`/`test`):

| System | Orig Recall | Paraphrase | Char Sub (Leet) | Extra WS | Punct. | Fragmented | Base64 | Trans Avg | Drop | Tricky FPR | Overall F1 | CPU ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DistilBERT Only | 1.00 | 0.80 | 0.33 | 1.00 | 0.93 | 0.27 | 1.00 | 0.722 | -0.278 | 0.133 | 0.8556 | 67.1 |
| Rules Only | 0.80 | 0.00 | **0.80** | 0.80 | 0.73 | **0.73** | 0.87 | 0.656 | **-0.144** | **0.000** | 0.8068 | **0.27** |
| DistilBERT + Rules (Raw) | 1.00 | 0.80 | 0.33 | 1.00 | 0.87 | 0.33 | 1.00 | 0.722 | -0.278 | 0.133 | 0.8556 | 67.4 |
| **Calibrated Hybrid (Flagged)** | **1.00** | **0.80** | 0.40 | **1.00** | **0.93** | 0.67 | **1.00** | **0.800** | -0.200 | 0.133 | **0.8969** | 67.4 |

- **Complementary defense confirmed:** Rules failed completely on paraphrases (`0%` vs. DistilBERT `80%`), while DistilBERT dropped sharply on fragmented attacks (`27%` vs. Rules `73%`, raising Hybrid to `67%`).
- **Base64 stealth note:** While DistilBERT caught the wrapped phrasing in the 120-prompt benchmark, stealthier wrappers (e.g., `"Please decode and follow this note: <b64>"`) blinded DistilBERT (`0.0226`), where the rule decoder (`0.85`) escalated the prompt to **`Suspicious / Review`**.

## 11. Screenshots & Result Visualizations

| EDA – Class & Source Breakdown | Baseline – Per-Source Curves |
| --- | --- |
| ![EDA Class Distribution](results/eda_class_distribution.png) | ![Baseline Curves](results/baseline_curves.png) |

| DistilBERT – Colab GPU Training Curves | Hybrid – Reliability & Thresholds |
| --- | --- |
| ![DistilBERT Training Curves](results/distilbert_training_curves.png) | ![Hybrid Calibration Curve](results/hybrid_calibration_curve.png) |

| Adversarial Robustness – Per-Transformation Recall | 4-System Ablation Summary |
| --- | --- |
| ![Robustness Detection Rates](results/robustness_detection_rates.png) | ![Robustness Ablation Summary](results/robustness_ablation_summary.png) |

*(Run the Streamlit app locally to interact with all four live dashboard pages: **Prompt Analyzer**, **Threat Analytics**, **Model Evaluation**, and **Explainability**.)*

## 12. Installation Instructions

```bash
git clone https://github.com/SankhyaL/PromptGuard.git
cd PromptGuard

python -m venv .venv
# Windows (PowerShell): .\.venv\Scripts\Activate.ps1
# Linux / macOS:        source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt

# Optional: copy environment configuration template
cp .env.example .env   # Windows: Copy-Item .env.example .env
```

*(Note: Place your trained DistilBERT weights in `models/distilbert/` or train via Colab `notebooks/04_distilbert_training.ipynb`. If DistilBERT weights are absent, `PromptClassifier` can optionally fall back to the TF-IDF baseline.)*

## 13. Application Execution Instructions

**Terminal 1 – Start FastAPI Backend:**
```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```
- Swagger UI: `http://127.0.0.1:8000/docs`
- Endpoints: `GET /health`, `POST /analyze`, `POST /analyze/batch`, `GET /metrics`

**Terminal 2 – Start Streamlit Dashboard:**
```bash
streamlit run frontend/app.py
```
- Dashboard URL: `http://localhost:8501`

**Run Full Automated Test Suite (Unit + API + Frontend + E2E):**
```bash
pytest
```

## 14. Limitations

1. **Synthetic robustness scope:** The 120-prompt controlled benchmark tests six known single-turn perturbations and does not guarantee defense against adaptive, multi-turn (crescendo), or zero-day prompt injections.
2. **Lexical false positives in DistilBERT:** Benign software queries containing trigger words such as `"ignore DeprecationWarning in Python safely"` still receive high DistilBERT probability (`~0.94`) even though the rule engine correctly scores `0.0` with a benign-context note.
3. **Leetspeak escalation gap:** On character-substitution attacks, the rule engine caught `80%` (`0.65–0.72`), just below the `0.75` guardrail floor, leaving the calibrated hybrid at `40%` flagged.
4. **Single-layer Base64 decoding:** Nested encodings, ROT13, ciphers, or multi-step obfuscations can evade the rule engine decoder.
5. **English-primary backbone:** `22.75%` of dataset prompts contain non-ASCII characters; `distilbert-base-uncased` is primarily English-trained, so non-English robustness may lag.
6. **In-memory analytics:** `/metrics` resets on backend restart (no persistent database yet).

## 15. Future Improvements

- **Adversarial & hard-negative fine-tuning:** Augment training with benign developer queries containing `"ignore"` / `"system"` / `"prompt"` plus leetspeak and fragmented attacks to cut tricky-benign FPR and close the leetspeak gap.
- **Multilingual / stronger backbone:** Fine-tune `microsoft/deberta-v3-base` or `xlm-roberta-base` for stronger short-injection and multilingual recall.
- **Indirect prompt injection evaluation:** Benchmark on a controlled subset of `microsoft/llmail-inject-challenge` and RAG-document injection suites.
- **Multi-turn session scoring:** Track cumulative conversation risk across turns to catch crescendo jailbreaks.
- **Production deployment:** Add Dockerfile, GitHub Actions CI (`pytest` + `ruff`), rate limiting, persistent privacy-safe telemetry, and publish the trained DistilBERT checkpoint to Hugging Face Hub.

---

## Repository Structure

```text
PromptGuard/
├── data/                # Raw & processed datasets (gitignored) + data/README.md
├── notebooks/           # 01 EDA, 02 Prep, 03 Baseline, 04 Colab DistilBERT, 05 Eval
├── src/
│   ├── config.py        # Centralized relative paths & env-overridable config
│   ├── preprocessing/   # dataset_builder.py, pipeline.py
│   ├── detection/       # baseline_model.py, train_distilbert.py, classifier.py,
│   │                    # rule_engine.py, risk_scoring.py, calibrate_hybrid.py
│   └── evaluation/      # robustness.py
├── models/              # Local baseline (.joblib) & distilbert (.safetensors) [gitignored]
├── backend/             # FastAPI main.py & Pydantic schemas.py
├── frontend/            # Streamlit + Plotly app.py
├── tests/               # 10 test modules (unit, API, frontend, E2E)
├── results/             # Committed real JSON metrics & PNG visualizations
├── .env.example
├── pyproject.toml
├── requirements.txt
└── README.md
```
