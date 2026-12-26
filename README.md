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
- [x] **Segment 4** – DistilBERT Fine-Tuning *(training module & Colab GPU notebook complete; GPU fine-tuning pending execution on Colab)*
- [ ] Segment 5 – Hybrid Detection Engine
- [ ] Segment 6 – Adversarial Robustness Evaluation
- [ ] Segment 7 – FastAPI Backend
- [ ] Segment 8 – Streamlit Frontend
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
│   │   └── train_distilbert.py
│   └── evaluation/
├── models/
│   ├── baseline/
│   └── distilbert/
├── backend/
├── frontend/
├── tests/
│   ├── test_foundation.py
│   ├── test_dataset.py
│   ├── test_preprocessing.py
│   ├── test_baseline.py
│   └── test_distilbert_training.py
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

### DistilBERT Fine-Tuning (Segment 4 – Google Colab GPU)

Open [`notebooks/04_distilbert_training.ipynb`](notebooks/04_distilbert_training.ipynb) in Google Colab with **T4 GPU** enabled, or run the reusable CLI on a GPU machine:

```bash
python -m src.detection.train_distilbert --epochs 3 --batch-size 16 --lr 2e-5 --max-length 256
```

Trained weights and tokenizer are saved locally under `models/distilbert/` (gitignored). Do not commit large checkpoints directly to Git; package them via zip/Google Drive or publish via Hugging Face Hub (`HF_TOKEN` env var).
