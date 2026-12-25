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
- [ ] Segment 2 – Dataset Collection and Exploration
- [ ] Segment 3 – Data Preprocessing and Baseline ML Model
- [ ] Segment 4 – DistilBERT Fine-Tuning
- [ ] Segment 5 – Hybrid Detection Engine
- [ ] Segment 6 – Adversarial Robustness Evaluation
- [ ] Segment 7 – FastAPI Backend
- [ ] Segment 8 – Streamlit Frontend
- [ ] Segment 9 – Integration, Testing and Final Documentation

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
│   ├── detection/
│   └── evaluation/
├── models/
│   ├── baseline/
│   └── distilbert/
├── backend/
├── frontend/
├── tests/
│   └── test_foundation.py
├── results/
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

   On Windows (PowerShell):
   ```powershell
   Copy-Item .env.example .env
   ```

## Verification & Execution

Run the automated foundation test suite:

```bash
pytest
```

Verify configuration loading directly:

```bash
python -c "from src.config import get_config; print(get_config())"
```

### Upcoming Execution Entrypoints

- **Notebooks (`notebooks/`):** Dataset exploration, preprocessing, baseline training, Colab DistilBERT fine-tuning, and robustness evaluation (Segments 2–6).
- **Backend API (`backend/main.py`):** FastAPI service with Swagger UI (Segment 7).
- **Dashboard (`frontend/app.py`):** Interactive Streamlit + Plotly UI (Segment 8).
