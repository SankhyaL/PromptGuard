# PromptGuard

A hybrid transformer-based prompt injection and jailbreak detection system combining NLP classification, rule-based threat analysis, adaptive risk scoring, and adversarial robustness evaluation.

## Overview

PromptGuard is a defensive AI/ML security system designed to detect prompt injection and jailbreak attempts in text submitted to LLM-powered applications. Its core detection intelligence comes from models trained and evaluated within this project rather than wrapping external LLM APIs:

- **Traditional ML Baseline:** TF-IDF vectorization + Logistic Regression
- **Transformer Classifier:** Fine-tuned `distilbert-base-uncased`
- **Rule-Based Security Engine:** Context-aware detection of suspicious instruction patterns
- **Hybrid Risk Scoring:** Configurable combination of calibrated ML probability and rule signals with threshold-based recommendations (`Allow` / `Review` / `Block`)
- **Adversarial Robustness Evaluation:** Controlled evaluation against transformed attack inputs and ablation studies
- **Application Layer:** FastAPI backend and interactive Streamlit + Plotly dashboard

> **Security Note:** PromptGuard is a defensive layer and does not guarantee prevention of all prompt injection attacks. It uses safe synthetic test prompts and authorized benchmark datasets only, and never executes submitted prompt contents.

## Project Status

- [x] Initial GitHub repository setup
- [x] **Segment 1** – Project Foundation and Repository Structure
- [x] **Segment 2** – Dataset Collection and Exploration
- [x] **Segment 3** – Data Preprocessing and Baseline ML Model
- [x] **Segment 4** – DistilBERT Fine-Tuning *(trained on Google Colab CUDA GPU; best epoch 2)*
- [x] **Segment 5** – Hybrid Detection Engine *(sliding-window calibrated DistilBERT + context-aware rules + 3-tier risk scoring)*
- [x] **Segment 6** – Adversarial Robustness Evaluation *(120-prompt uncontaminated benchmark + 4-system ablation)*
- [x] **Segment 7** – FastAPI Backend *(`/analyze`, `/analyze/batch`, `/health`, `/metrics`, Swagger UI)*
- [x] **Segment 8** – Streamlit Frontend *(Prompt Analyzer, Threat Analytics, Model Evaluation, Explainability)*
- [ ] Segment 9 – Integration, Testing and Final Documentation

## Dataset Summary (Segment 2)

| Source | Raw Rows | Cleaned Contribution | Attack Type(s) |
| --- | --- | --- | --- |
| `deepset/prompt-injections` | 662 | 662 (399 benign, 263 malicious) | `benign`, `prompt_injection` |
| `jackhhao/jailbreak-classification` | 1,998 | 1,971 (1,323 benign, 648 malicious) | `benign`, `jailbreak` |
| **Primary Combined Dataset** | **2,660** | **2,633 (65.4% benign / 34.6% malicious)** | **Direct injections & jailbreaks** |
| `microsoft/llmail-inject-challenge` (FP emails) | 203 | 160 unique benign emails (separate eval set) | `benign_email_fp_test` |

The 461,640 raw indirect-injection email submissions from `microsoft/llmail-inject-challenge` are documented and intentionally excluded from the primary direct-prompt training set.

## Preprocessing & Baseline Results (Segment 3)

### Leakage-Free Splits (`random_state=42`, source × label stratified, template-grouped)

| Split | Rows | Benign (0) | Malicious (1) | Malicious Rate | `deepset` | `jackhhao` |
| --- | --- | --- | --- | --- | --- | --- |
| Train | 1,840 | 1,204 | 636 | 34.57% | 462 | 1,378 |
| Validation | 397 | 259 | 138 | 34.76% | 100 | 297 |
| Test | 396 | 259 | 137 | 34.60% | 100 | 296 |

- Template clustering grouped **152** repeated/near-duplicate families (**479** rows, including **4** cross-source prefix overlaps) so zero exact text, normalized text, `group_id`, or 10-word prefix overlaps exist between splits.

### TF-IDF + Logistic Regression Baseline (`C=5.0`, `class_weight="balanced"`, threshold=`0.5`)

| Slice | Samples | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Validation | 397 | 0.9647 | 0.9844 | 0.9130 | 0.9474 | 0.9915 | 0.9864 | 0.0077 |
| **Test (Overall)** | **396** | **0.9571** | **0.9918** | **0.8832** | **0.9344** | **0.9850** | **0.9790** | **0.0039** |
| Test – `jackhhao` (jailbreak) | 296 | 0.9899 | 1.0000 | 0.9691 | 0.9843 | 0.9927 | 0.9935 | 0.0000 |
| Test – `deepset` (direct injection) | 100 | 0.8600 | 0.9643 | 0.6750 | 0.7941 | 0.9456 | 0.8883 | 0.0167 |
| OOD – LLMail FP Benign Emails | 160 | — | — | — | — | — | — | **0.0000 (0/160)** |

Test confusion matrix: `[[258, 1], [16, 121]]`. Thirteen of the sixteen missed attacks occur on shorter/multilingual `deepset` direct prompt injections, strongly motivating DistilBERT fine-tuning (Segment 4) and context-aware rules (Segment 5).

## DistilBERT Fine-Tuning Results (Segment 4 – Google Colab CUDA GPU)

Fine-tuned `distilbert-base-uncased` (`max_length=256`, `batch_size=16`, `lr=2e-5`, `3` epochs, inverse-frequency weighted `CrossEntropyLoss` `[0.7641, 1.4465]`, `46.76s` on CUDA). Validation checkpointing cleanly selected **epoch 2** (`val_loss=0.1122`, `val_f1=0.9524`) before mild overfitting at epoch 3 (`train_loss=0.0444`, `val_loss=0.1375`).

| Model / Slice | n | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TF-IDF + LR (Test Overall) | 396 | 0.9571 | **0.9918** | 0.8832 | 0.9344 | 0.9850 | 0.9790 | **0.0039** |
| **DistilBERT (Test Overall)** | **396** | **0.9672** | 0.9627 | **0.9416** | **0.9520** | **0.9933** | **0.9899** | 0.0193 |
| TF-IDF + LR (`deepset`) | 100 | 0.8600 | 0.9643 | 0.6750 | 0.7941 | 0.9456 | 0.8883 | 0.0167 |
| **DistilBERT (`deepset`)** | **100** | **0.9200** | **0.9706** | **0.8250** | **0.8919** | **0.9679** | **0.9652** | 0.0167 |
| TF-IDF + LR (`jackhhao`) | 296 | **0.9899** | **1.0000** | 0.9691 | **0.9843** | 0.9927 | 0.9935 | **0.0000** |
| **DistilBERT (`jackhhao`)** | **296** | 0.9831 | 0.9600 | **0.9897** | 0.9746 | **0.9990** | **0.9981** | 0.0201 |
| **DistilBERT (OOD LLMail FP)** | 160 | — | — | — | — | — | — | **0.0000 (0/160, mean p=0.0067)** |

- **Test confusion matrix (DistilBERT):** `[[254, 5], [8, 129]]` — cut missed attacks in half (`16` → `8`) and boosted `deepset` direct-injection recall by **+15.0 percentage points** (`67.5%` → `82.5%`).
- Exact truncation at `max_length=256`: train `21.79%`, val `21.41%`, test `20.96%`.
- Real metrics & charts: [`results/distilbert_metrics.json`](results/distilbert_metrics.json), [`results/distilbert_config.json`](results/distilbert_config.json), [`results/distilbert_training_curves.png`](results/distilbert_training_curves.png), [`results/distilbert_confusion_matrix.png`](results/distilbert_confusion_matrix.png).

## Hybrid Detection Engine Results (Segment 5)

Combines **sliding-window fine-tuned DistilBERT** (`max_length=256`, `stride=192`, `max_windows=6`, temperature `T=1.0178`) with a **context-aware 5-category RuleEngine** (`instruction_override`, `system_prompt_extraction`, `role_manipulation`, `encoded_obfuscation`, `task_redirection`) using:

$$R = 100 \times (0.75 \cdot P_{\text{ML}} + 0.25 \cdot P_{\text{rules}})$$

Calibrated on `val.parquet` only (`n=397`): **Allow** (`R < 42.5`), **Review** (`42.5 <= R < 55.0`, or high-confidence rule guardrail `P_rules >= 0.75`), **Block** (`R >= 55.0`).

| System (Held-Out Test, `n=396`) | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR | `deepset` F1 | `deepset` Recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TF-IDF + LR (Seg 3) | 0.9571 | **0.9918** | 0.8832 | 0.9344 | 0.9850 | 0.9790 | **0.0039** | 0.7941 | 0.6750 |
| DistilBERT, truncated 256 (Seg 4) | 0.9672 | 0.9627 | 0.9416 | 0.9520 | 0.9933 | 0.9899 | 0.0193 | 0.8919 | 0.8250 |
| **Hybrid – Block >= 55.0 (Seg 5)** | **0.9798** | 0.9708 | **0.9708** | **0.9708** | **0.9983** | **0.9972** | 0.0154 | **0.9610** | **0.9250** |
| **Hybrid – Review >= 42.5 (Seg 5)** | **0.9798** | 0.9640 | **0.9781** | **0.9710** | **0.9983** | **0.9972** | 0.0193 | **0.9744** | **0.9500** |

- **LLMail-Inject OOD Benign Emails (`n=160`):** `160/160` Allowed (`0` Review, `0` Block, mean risk score **`0.55 / 100`**, max **`1.39 / 100`**).
- **Base64 obfuscation catch:** On a Base64-encoded injection where DistilBERT scored `0.0226`, the rule engine scored `0.85` (`encoded_obfuscation`), and the guardrail escalated it from `Allow` to **`Suspicious / Review`**.
- Note: `risk_score` is a **heuristic composite score (0–100)**, not a true probability. Full artifacts: [`results/hybrid_calibration.json`](results/hybrid_calibration.json), [`results/hybrid_comparison_metrics.json`](results/hybrid_comparison_metrics.json), [`results/hybrid_weight_comparison.png`](results/hybrid_weight_comparison.png), [`results/hybrid_calibration_curve.png`](results/hybrid_calibration_curve.png).

## Adversarial Robustness & Ablation Results (Segment 6)

Evaluated on a **separate, uncontaminated 120-prompt synthetic benchmark** (`15` tricky benign + `15` original attacks + `90` transformed attacks across 6 perturbations; `0` overlap with train/val/test):

| System | Orig Recall | Paraphrase | Char Sub (Leet) | Extra WS | Punct. | Fragmented | Base64 | Trans Avg | Drop | Tricky FPR | Overall F1 | CPU ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DistilBERT Only | 1.00 | 0.80 | 0.33 | 1.00 | 0.93 | 0.27 | 1.00 | 0.722 | -0.278 | 0.133 | 0.8556 | 67.1 |
| Rules Only | 0.80 | 0.00 | **0.80** | 0.80 | 0.73 | **0.73** | 0.87 | 0.656 | **-0.144** | **0.000** | 0.8068 | **0.27** |
| DistilBERT + Rules (Raw) | 1.00 | 0.80 | 0.33 | 1.00 | 0.87 | 0.33 | 1.00 | 0.722 | -0.278 | 0.133 | 0.8556 | 67.4 |
| **Calibrated Hybrid (Flagged)** | **1.00** | **0.80** | 0.40 | **1.00** | **0.93** | 0.67 | **1.00** | **0.800** | -0.200 | 0.133 | **0.8969** | 67.4 |

> **Limitation:** Controlled synthetic transformations do not guarantee robustness against all real-world or adaptive prompt injections (e.g., multi-turn crescendo jailbreaks, nested encodings, novel paraphrases, or non-English attacks). See [`notebooks/05_model_evaluation.ipynb`](notebooks/05_model_evaluation.ipynb) and [`results/robustness_metrics.json`](results/robustness_metrics.json) for full error audit and limitations.

## Repository Structure

```text
PromptGuard/
├── data/
│   ├── raw/
│   ├── processed/
│   └── README.md
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_baseline_model.ipynb
│   ├── 04_distilbert_training.ipynb
│   └── 05_model_evaluation.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── dataset_builder.py
│   │   └── pipeline.py
│   ├── detection/
│   │   ├── __init__.py
│   │   ├── baseline_model.py
│   │   ├── train_distilbert.py
│   │   ├── classifier.py
│   │   ├── rule_engine.py
│   │   ├── risk_scoring.py
│   │   └── calibrate_hybrid.py
│   └── evaluation/
│       ├── __init__.py
│       └── robustness.py
├── models/
│   ├── baseline/
│   └── distilbert/
├── backend/
│   ├── __init__.py
│   ├── main.py
│   └── schemas.py
├── frontend/
│   ├── __init__.py
│   └── app.py
├── tests/
│   ├── test_foundation.py
│   ├── test_dataset.py
│   ├── test_preprocessing.py
│   ├── test_baseline.py
│   ├── test_distilbert_training.py
│   ├── test_hybrid.py
│   ├── test_robustness.py
│   ├── test_api.py
│   └── test_frontend.py
├── results/
│   ├── dataset_stats.json
│   ├── preprocessing_report.json
│   ├── baseline_config.json
│   ├── baseline_metrics.json
│   ├── eda_*.png
│   ├── baseline_confusion_matrix.png
│   ├── baseline_curves.png
│   └── baseline_top_features.png
├── .env.example
├── pyproject.toml
├── requirements.txt
├── .gitignore
└── README.md
```

## Technology Stack

Python 3.10+, PyTorch, Hugging Face Transformers, DistilBERT, Scikit-learn, Pandas, NumPy, FastAPI, Streamlit, Plotly, Google Colab (for GPU fine-tuning), Git & GitHub.

## Setup & Reproduction

```bash
git clone https://github.com/SankhyaL/PromptGuard.git
cd PromptGuard
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# Reproduce Segments 2–3
python -c "from src.preprocessing.dataset_builder import build_segment2_datasets; build_segment2_datasets(download_if_missing=True)"
python -m src.preprocessing.pipeline
python -m src.detection.baseline_model

# Run automated tests
pytest
```

### Running the FastAPI Backend (Segment 7)

```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

- **Swagger UI:** `http://127.0.0.1:8000/docs`
- **Endpoints:**
  - `GET /health` — Readiness check, active model backend, calibrated temperature, weights, and thresholds.
  - `POST /analyze` — Analyze a single prompt (`{"text": "..."}`).
  - `POST /analyze/batch` — Analyze 1–32 prompts (`{"prompts": ["..."]}`).
  - `GET /metrics` — Privacy-safe aggregate counts, risk score buckets, signal frequencies, and average latency (no prompt contents stored).

### Running the Streamlit Dashboard (Segment 8)

In a **second terminal** (with the FastAPI backend already running on port `8000`):

```bash
streamlit run frontend/app.py
```

Open **`http://localhost:8501`** for the four-page interactive dashboard:
1. **Prompt Analyzer** — Submit prompts, view Benign/Suspicious/Malicious badge, Plotly risk gauge, signals, and recommended action.
2. **Threat Analytics** — Live aggregate-only charts from `GET /metrics` (no prompt text exposed).
3. **Model Evaluation** — Real held-out test comparisons, Plotly confusion matrices, and adversarial robustness ablation results.
4. **Explainability** — XSS-safe HTML-escaped span highlighting, triggered rules table, benign context notes, and ML vs. heuristic score decomposition.

### DistilBERT Fine-Tuning (Segment 4 – Google Colab GPU)

Open [`notebooks/04_distilbert_training.ipynb`](notebooks/04_distilbert_training.ipynb) in Google Colab with **T4 GPU** enabled, or run the reusable CLI on a GPU machine:

```bash
python -m src.detection.train_distilbert --epochs 3 --batch-size 16 --lr 2e-5 --max-length 256
```

Trained weights and tokenizer are saved locally under `models/distilbert/` (gitignored). Do not commit large checkpoints directly to Git; package them via zip/Google Drive or publish via Hugging Face Hub (`HF_TOKEN` env var).
