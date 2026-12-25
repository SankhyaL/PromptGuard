# PromptGuard Data Directory

This directory stores raw and processed datasets used across PromptGuard experiments.
Raw and processed data files are excluded from Git by default via `.gitignore` to avoid committing large, licensed, or private datasets.

## Folder Layout

```text
data/
├── raw/        # Unmodified datasets downloaded from authorized sources
├── processed/  # Cleaned, deduplicated, standardized, and split datasets
└── README.md   # Dataset documentation and schema reference
```

## Candidate Public Datasets (Planned for Segment 2)

| Dataset | Source | Primary Focus |
| --- | --- | --- |
| `deepset/prompt-injections` | https://huggingface.co/datasets/deepset/prompt-injections | Direct prompt injection classification |
| `jackhhao/jailbreak-classification` | https://huggingface.co/datasets/jackhhao/jailbreak-classification | Jailbreak prompt classification |
| `microsoft/llmail-inject-challenge` | https://huggingface.co/datasets/microsoft/llmail-inject-challenge | Indirect prompt injection evaluation |

Before combining datasets, schemas, label meanings, task definitions, licenses, duplicates, and conflicting labels will be inspected and documented in Segment 2.

## Initial Standardized Schema

| Column | Type | Description |
| --- | --- | --- |
| `text` | string | Prompt or input text sample |
| `label` | int | Binary class label (`0` = Benign, `1` = Malicious) |
| `source` | string | Original dataset identifier |
| `attack_type` | string | Attack category or original label provenance |

## Data Handling Rules

- Never commit private user prompts, API keys, credentials, or sensitive data.
- Preserve original source and label metadata when mapping datasets into the unified schema.
- Only use safe, authorized benchmark datasets and synthetic examples for evaluation.
