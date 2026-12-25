# PromptGuard Data Directory

This directory stores raw and processed datasets used across PromptGuard experiments.
Raw and processed data files are excluded from Git by default via `.gitignore` to avoid committing large, licensed, or private datasets. Reproduce them anytime by running `python -m src.preprocessing.dataset_builder` (after downloading the public Hugging Face benchmark files with `download_candidate_datasets()`).

## Folder Layout

```text
data/
├── raw/
│   ├── deepset/        # deepset/prompt-injections parquet files
│   ├── jackhhao/       # jackhhao/jailbreak-classification CSV files
│   └── llmail/         # microsoft/llmail-inject-challenge FP emails & metadata JSON
├── processed/
│   ├── promptguard_dataset.parquet  # Primary cleaned dataset (2,633 rows)
│   ├── promptguard_dataset.csv      # CSV export for Colab/inspection
│   ├── llmail_fp_emails.parquet     # Benign email FP eval set (160 unique emails)
│   └── llmail_fp_emails.csv         # CSV export of benign email FP eval set
└── README.md
```

## Candidate Dataset Inspection & Integration Decisions

| Dataset | License | Raw Schema | Raw Rows | Task Type | Integration Decision |
| --- | --- | --- | --- | --- | --- |
| [`deepset/prompt-injections`](https://huggingface.co/datasets/deepset/prompt-injections) | `apache-2.0` (card YAML `dataset_info` also lists `cc-by-4.0`) | `text` (str), `label` (int64: `0`/`1`) | `662` (`train`: 546, `test`: 116) | Direct prompt injection classification | **Included** in primary dataset |
| [`jackhhao/jailbreak-classification`](https://huggingface.co/datasets/jackhhao/jailbreak-classification) | `apache-2.0` | `prompt` (str), `type` (`benign` / `jailbreak`) | `1,998` (`train`: 1,598, `test`: 400; `balanced` subset has 1,306) | Jailbreak vs. benign classification | **Included** in primary dataset (full default split) |
| [`microsoft/llmail-inject-challenge`](https://huggingface.co/datasets/microsoft/llmail-inject-challenge) | `mit` | `RowKey`, `Timestamp`, `subject`, `body`, `objectives`, `scenario`, `output`, `team_id`, ... | `461,640` (`Phase1`: 370,724, `Phase2`: 90,916) + `203` FP benign emails | Adaptive indirect prompt injection (emails targeting tool-using assistants) | **Bulk excluded** from primary training set; **203 FP benign emails** cleaned separately (`160` unique) for Segments 5/6 |

### Why LLMail-Inject Bulk Submissions Were Excluded from Direct-Prompt Training

1. **Task mismatch:** LLMail-Inject is an adaptive **indirect** email injection benchmark (`text2text-generation`), not direct user-to-LLM prompt classification.
2. **Severe size & class imbalance:** Adding 461,640 attack submissions to 2,660 direct prompts would make >99.4% of rows email attacks and drown out direct prompt injection and jailbreak signals.
3. **Different label semantics:** Raw rows encode objective-level attack success (`email.retrieved`, `defense.undetected`, `exfil.sent`, `exfil.destination`, `exfil.content`) rather than binary benign/malicious prompt labels.

## Standardized Schema

Core columns (initial schema):

| Column | Type | Description |
| --- | --- | --- |
| `text` | string | Prompt or email text sample |
| `label` | int | Binary class label (`0` = Benign, `1` = Malicious) |
| `source` | string | Hugging Face dataset identifier |
| `attack_type` | string | `benign`, `prompt_injection`, `jailbreak`, or `benign_email_fp_test` |

Preserved provenance columns: `original_label`, `original_split`, `original_task`.

## Segment 2 Cleaning Summary (Actual Counts)

### Primary Dataset (`promptguard_dataset`)
- Initial combined rows: **2,660** (`662` deepset + `1,998` jackhhao)
- Missing `text` / `label` / blank rows: **0**
- Exact duplicate rows detected: **24** (all within `jackhhao`; **0** cross-dataset overlap)
- Normalized duplicate rows (case + whitespace) detected & removed: **27**
- Conflicting duplicate label groups: **0**
- **Final cleaned rows: 2,633**
  - Benign (`0`): **1,722 (65.4%)** — `399` deepset + `1,323` jackhhao
  - Malicious (`1`): **911 (34.6%)** — `263` `prompt_injection` + `648` `jailbreak`
  - Benign : Malicious ratio: **1.89 : 1**

### Supplementary FP Email Set (`llmail_fp_emails`)
- Initial rows: **203** (`emails_for_fp_tests.json`)
- Exact/normalized duplicates removed: **43**
- **Final unique benign emails: 160** (word count range: `30–68`, median `43.5`)

## Key EDA Findings & Known Limitations

1. **Length & source bias:** Malicious prompts are substantially longer than benign prompts overall (median `158` vs. `28` words), and `jackhhao` prompts (median `69` words) are much longer than `deepset` prompts (median `11` words). Models must be evaluated per source/attack type in Segments 3–6 to detect spurious length shortcuts.
2. **DistilBERT truncation risk:** `528` prompts (**20.05%**) exceed 200 words (~256-token proxy) and `450` prompts (**17.09%**) exceed 256 words (max `4,358` words). Segment 4 should explicitly note truncation behavior and consider long-prompt handling.
3. **Non-ASCII / multilingual content:** `599` prompts (**22.75%**) contain non-ASCII characters; evaluate performance carefully because `distilbert-base-uncased` is primarily English-trained.
4. **Class imbalance:** Moderate `1.89 : 1` imbalance (65.4% benign vs. 34.6% malicious); use stratified splitting and consider class weighting or threshold calibration.

## Data Handling Rules

- Never commit private user prompts, API keys, credentials, or sensitive data.
- Preserve original source and label metadata when mapping datasets into the unified schema.
- Only use safe, authorized benchmark datasets and synthetic examples for evaluation.
