# PromptGuard

A hybrid transformer-based prompt injection and jailbreak detection system combining NLP classification, rule-based threat analysis, adaptive risk scoring, and adversarial robustness evaluation.

## Overview

PromptGuard is a defensive AI/ML security system designed to detect prompt injection and jailbreak attempts in text submitted to LLM-powered applications. Its core detection intelligence comes from locally trained and evaluated models rather than wrapping external LLM APIs:

- **Traditional ML Baseline:** TF-IDF vectorization + Logistic Regression
- **Transformer Classifier:** Fine-tuned `distilbert-base-uncased`
- **Rule-Based Security Engine:** Context-aware detection of suspicious instruction patterns
- **Hybrid Risk Scoring:** Configurable combination of calibrated ML probability and rule signals with threshold-based recommendations (`Allow` / `Review` / `Block`)
- **Adversarial Robustness Evaluation:** Controlled evaluation against transformed attack inputs and ablation studies
- **Application Layer:** FastAPI backend and interactive Streamlit + Plotly dashboard

> **Security Note:** PromptGuard is designed as a defensive layer and does not guarantee prevention of all prompt injection attacks. It is intended for safe, authorized benchmark datasets and synthetic test prompts only.

## Project Status

- [x] Initial repository setup
- [ ] Segment 1 – Project Foundation and Repository Structure
- [ ] Segment 2 – Dataset Collection and Exploration
- [ ] Segment 3 – Data Preprocessing and Baseline ML Model
- [ ] Segment 4 – DistilBERT Fine-Tuning
- [ ] Segment 5 – Hybrid Detection Engine
- [ ] Segment 6 – Adversarial Robustness Evaluation
- [ ] Segment 7 – FastAPI Backend
- [ ] Segment 8 – Streamlit Frontend
- [ ] Segment 9 – Integration, Testing and Final Documentation

## Technology Stack

Python, PyTorch, Hugging Face Transformers, DistilBERT, Scikit-learn, Pandas, NumPy, FastAPI, Streamlit, Plotly, Google Colab, Git & GitHub.

## Repository Structure

```text
PromptGuard/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
├── src/
│   ├── preprocessing/
│   ├── detection/
│   └── evaluation/
├── models/
│   ├── baseline/
│   └── distilbert/
├── backend/
├── frontend/
├── tests/
├── results/
├── requirements.txt
├── .gitignore
└── README.md
```
