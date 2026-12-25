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
- [ ] Segment 3 – Data Preprocessing and Baseline ML Model
- [ ] Segment 4 – DistilBERT Fine-Tuning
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

The 461,640 raw indirect-injection email submissions from `microsoft/llmail-inject-challenge` are documented and intentionally excluded from the primary direct-prompt training set. Full analysis, statistics, and charts are available in [`data/README.md`](data/README.md), [`results/dataset_stats.json`](results/dataset_stats.json), and [`notebooks/01_dataset_exploration.ipynb`](notebooks/01_dataset_exploration.ipynb).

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
│   │   └── dataset_builder.py
│   ├── detection/
│   └── evaluation/
├── models/
│   ├── baseline/
│   └── distilbert/
├── backend/
├── frontend/
├── tests/
│   ├── test_foundation.py
│   └── test_dataset.py
├── results/
│   ├── dataset_stats.json
│   ├── eda_attack_types.png
│   ├── eda_class_distribution.png
│   ├── eda_source_comparison.png
│   └── eda_text_length_distribution.png
├── .env.example
├── pyproject.toml
├── requirements.txt
├── .gitignore
└── README.md
```

## Technology Stack

Python 3.10+, PyTorch, Hugging Face Transformers, DistilBERT, Scikit-learn, Pandas, NumPy, FastAPI, Streamlit, Plotly, Google Colab (for GPU fine-tuning), Git & GitHub.

## Setup Instructions

1. **Clone the repository**

   ```bash
   git clone https://github.com/SankhyaL/PromptGuard.git
   cd PromptGuard
   ```

2. **Create and activate a virtual environment**

   On Windows (PowerShell):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   On Linux / macOS:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies**

   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Configure environment variables (optional)**

   Copy `.env.example` to `.env` to customize model paths, risk weights, thresholds, or server settings:
   ```bash
   cp .env.example .env
   ```

## Reproducing Segment 2 & Running Tests

Download the public benchmark files and build the cleaned datasets + EDA charts:

```bash
python -c "from src.preprocessing.dataset_builder import build_segment2_datasets; build_segment2_datasets(download_if_missing=True)"
```

If raw files are already downloaded in `data/raw/`:

```bash
python -m src.preprocessing.dataset_builder
```

Run the full automated test suite:

```bash
pytest
```
