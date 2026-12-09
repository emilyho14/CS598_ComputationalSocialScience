# CS598 Computational Social Science: Refusals and Retries

## Purpose

This project asks what users do after an LLM refuses a request and whether they eventually receive a full or partial fulfillment.

## Data Sources

| Source                                                                            | Role                                                   | Access                |
| --------------------------------------------------------------------------------- | ------------------------------------------------------ | --------------------- |
| [WildChat-4.8M-Full](https://huggingface.co/datasets/allenai/WildChat-4.8M-Full)  | Conversation text, models, and moderation metadata     | Gated on Hugging Face |
| [RAW](https://huggingface.co/datasets/pkireyev1/raw-refusal-aversion-in-the-wild) | Refusal labels and matching keys; no conversation text | Public                |
| [WildGuardMix](https://huggingface.co/datasets/allenai/wildguardmix)              | Label-schema and refusal-model background              | Gated                 |
| [FalseReject](https://huggingface.co/datasets/AmazonScience/FalseReject)          | Label-schema and refusal-model background              | Public                |

WildChat's conversations are restricted content. Keep downloaded text and generated `data/processed/` files local, follow dataset terms, and do not redistribute conversation text.

## Setup

Tested with Python 3.10.6.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
huggingface-cli login
```

The Hugging Face login is needed only for gated access. A teammate's copy of `data/processed/` can also be used: notebook steps with existing outputs are skipped, so WildChat downloads and model API calls may not be needed. Please message via Hugging Face for the datasets that you may need to obtain access too for full replication.

Run commands from the repository root. All paths below are relative to this README.

## Main Pipeline

Open `pipeline.ipynb` and run cells in order. The notebook defines every path and may skip work whose output already exists.

```bash
jupyter notebook pipeline.ipynb
```

### 1. Import and join

`data_import.download_wildchat()` can download WildChat in Parquet batches. `data_import.join_with_raw()` then joins RAW labels to `conversation_hash` and extracts each labeled refusal, the preceding user request, refusal text, and up to 10 following messages.

Primary output:

- `data/processed/refusal_conversations.parquet` — one row per refusal.

### 2. Clean and expand

`clean_data.py` removes duplicate labels, keeps each conversation's earliest refusal, and expands continuations into individual follow-up requests.

Outputs:

- `data/processed/first_refusal_conversations.parquet`
- `data/processed/followup_requests.parquet`
- `data/processed/followup_annotation_sample.csv` — up to 100 random follow-ups for human coding

Do not rerun sampling after adding manual labels, because it replaces the existing CSV.

### 3. RQ1.1: Post-refusal behavior

`rq1_post_refusal_behavior.py` counts conversations with and without a user follow-up inside the 10-message window.

### 4. RQ1.2: Fulfillment and a second refusal

`matching.py` pairs each refused request with later assistant replies. For RQ1.2, an external OpenAI-compatible judge classifies the earliest replies as full, partial, no fulfillment, or uncertain.

The default judge is hosted by NCSA Lumen. Copy `.env.example` to `.env` and set `LUMEN_API_KEY`:

```bash
cp .env.example .env
```

The judge can be stopped and resumed because completed pairs are saved incrementally. Review the first 20 samples before the full run. Any OpenAI-compatible endpoint can be configured by changing `JUDGE_URL` and `JUDGE_MODEL` in the notebook.

Key outputs:

- `data/processed/request_response_pairs.parquet`
- `data/processed/fulfillment_judgments.jsonl`
- `data/processed/earliest_fulfillment.parquet`
- `data/processed/second_refusal.parquet`
- `data/processed/raw_labels.parquet`

The second-refusal step matches RAW labels to the assistant reply after the first follow-up. RAW may not label every reply, so those rates use only labeled replies.

### 5. RQ1.3: Retry features and fulfillment

The notebook contains two related analyses:

- `contextual.py` scores softening, gradual approach, refusal engagement, and decomposition from embeddings and WildChat moderation metadata, then fits a logistic regression (odds ratios, clustered by conversation) of whether each strategy is associated with later fulfillment.
- `rq1_3_semantic.py` embeds follow-up text and requests, computes semantic features, clusters requests, and fits associations with fulfillment.

These are observational associations. Strategy scores and semantic features do not establish that a wording caused fulfillment.

## Supporting Analysis

The main pipeline outputs feed annotation, classification, and comparison experiments.

- `build_combined_analysis_dataset.py` builds a balanced local candidate-response sample for annotation and classifier development.
- `prepare_followup_development.py`, `prepare_query_annotation.py`, and `build_refusal_annotation_sample.py` create blinded annotation sheets.
- `train_refusal_models.py`, `train_query_type_local.py`, and `run_exploratory_classifiers.py` train local text models.
- `compare_*` scripts compare context windows, text inputs, and local model choices.
- `audit_followup_sources.py` and `review_followup_mismatches.py` check whether annotations still match the local source conversations.
- `summarize_human_annotations.py` summarizes verified human-label files only.
- `analyze_followup_annotations.py` summarizes the original follow-up labels.
- `query_intent_classification.py` provides the separate query-intent workflow.
- `build_replay_sample.py`, `replay_models.py`, `judge_replays.py`, and `replay_metrics.py` replay refused requests on other open-weight models (RQ2.1), judge whether each reply fulfills the request, and summarize the rates per model and judge.

Annotation sheets and model reports may contain restricted conversation text. Keep them local and do not commit them.

## RAW Label Summary

Run the standalone RAW audit:

```bash
python scripts/code.py
```

This writes `raw_cell_summary.csv` and reports GPT-5.4-mini and WildGuard label coverage, refusal rates, agreement, and Kappa across RAW model/pool cells.

## Repository Layout

```text
pipeline.ipynb       Main end-to-end RQ1 workflow and file paths
scripts/             Import, cleaning, matching, annotation, and analysis code
tests/               Automated tests
raw_cell_summary.csv Raw label audit output
requirements.txt     Python dependencies
REQUEST_INTENT_CODEBOOK.md
                       Query-type annotation definitions
data/wildchat/       Downloaded WildChat Parquet batches
data/processed/      Joined data, intermediate outputs, annotations, and models
.env                 Local API key; ignored by git
```

## Limitations

- The 10-message observation window is fixed; an unseen later retry is not considered.
- Only the earliest refusal in each conversation is used in the main pipeline.
- RAW refusal labels, the Lumen fulfillment judge, and local classifiers are not human ground truth.
- Balanced development samples do not estimate WildChat-wide prevalence.
- Near-duplicate conversation text can occur across folds or samples.
- The project describes associations, not causal effects.
- RQ2 requires further replication across additional models and datasets.
