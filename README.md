# CS598 Computational Social Science: Refusals and Retries

What do users do after an LLM refuses their request, and which rephrasings are followed by an answer?

- **RQ1:** How do users rephrase after a refusal, and which rephrasings lead to an answer?
  - RQ1.1: What share of users give up, and what share try again?
  - RQ1.2: Of those who try again, how many are refused a second time?
  - RQ1.3: Which language features of a retry go with the model not refusing again?
- **RQ2:** Do these patterns hold for other models?

A refusal is an assistant message labeled as a refusal by WildGuard (`is_refusal_wg == 1` in RAW). "Give up" is operationalized as **no user message observed** after the refusal; the logs cannot show why a user stopped.

## Data sources

| Source                                                                                                                                            | Used for                                                | Access                |
| ------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------- | --------------------- |
| [WildChat-4.8M-Full](https://huggingface.co/datasets/allenai/WildChat-4.8M-Full) (`yuntian-deng/WildChat-4.8M-Full` is the copy the code streams) | Conversation text                                       | Gated on Hugging Face |
| [RAW](https://huggingface.co/datasets/pkireyev1/raw-refusal-aversion-in-the-wild) (Kireyev, 2026)                                                 | Refusal labels and join keys only; no conversation text | Public                |
| [WildGuardMix](https://huggingface.co/datasets/allenai/wildguardmix), [FalseReject](https://huggingface.co/datasets/AmazonScience/FalseReject)    | Label-schema checks and background in `scripts/code.py` | WildGuardMix is gated |

RAW labels come from LLM judges (GPT-5.4-mini and WildGuard), not human annotators. Treat them as provisional until validated by manual review.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
huggingface-cli login   # needed for the gated datasets
```

The versions in `requirements.txt` are the ones the pipeline was run with (Python 3.10).

If you have a copy of `data/processed` from a teammate, extract it at the repository root. The notebook then skips every step that already has an output file, so it runs without WildChat access, `huggingface-cli login`, or a Lumen API key.

Run commands from the repository root; all paths are relative to it.

## Repository layout

```
scripts/
  code.py                          RAW label analysis (original preliminary analysis)
  data_import.py                   download WildChat, join with RAW labels
  clean_data.py                    deduplicate, keep first refusal, extract follow-ups
  rq1_post_refusal_behavior.py     RQ1 continuation summary and annotation sample
  analyze_followup_annotations.py summarize the manual follow-up annotations
  matching.py                      RQ1.2 request-response pairing and LLM judge
  contextual.py                    RQ1.3 retry strategy scores and model (contextual analysis)
  rq1_3_semantic.py                RQ1.3 retry features and fulfillment regression (semantic analysis)
pipeline.ipynb                     runs the steps above; holds all file paths
raw_cell_summary.csv               output of scripts/code.py
data/
  wildchat/                        local WildChat copy (Parquet batches)
  processed/                       pipeline outputs
```

## Pipeline

Open `pipeline.ipynb` and run the cells in order. The first cell defines every file path.
- For the `followup_annotation_sample.csv` that is created, you will need to manually annotate this random sample of 100 post-refusal responses. This is a part of the manual labeling for analysis. 
- Note: due to the fact that the data in out `followup_annotation_sample.csv` is from the restricted access Hugging Face model, you can reproduce the results by requesting access to the WildChat dataset and running the scripts from there.

### 1. Import data (`data_import.py`)

- `download_wildchat(WILDCHAT_DIR)` streams WildChat and saves it as Parquet batches of 10,000 conversations in `data/wildchat/`. This is large; the call is commented out in the notebook, so uncomment it only if the folder is empty.
- `join_with_raw(WILDCHAT_DIR, JOINED)`:
  1. Reads RAW's `cells.csv` and keeps only the WildChat cells (`pool` starts with `wildchat`).
  2. Streams each cell's `labels/{tag}.parquet` and collects messages where `is_refusal_wg == 1`.
  3. Matches `conversation_id` to WildChat's `conversation_hash`. RAW `message_number` is 1-indexed, so message `n` is `conversation[n - 1]`; it must be an assistant message.
  4. For each refusal, records the preceding user message (`original_request`), the refusal text, and the next 10 messages (`following_messages`, stored as JSON).
  5. Sets `has_continuation` to true if any of those next 10 messages is from the user.
- Output: `data/processed/refusal_conversations.parquet`, one row per refusal per RAW cell.

### 2. Clean data (`clean_data.py`)

- `clean_refusals(JOINED, FIRST_REFUSALS)`:
  - Prints record counts, missing original requests, and records per RAW cell.
  - The same conversation and position can appear in several RAW cells (different models). It raises an error if those duplicates disagree on content, then drops them.
  - Keeps only the **earliest** labeled refusal in each conversation.
  - Output: `data/processed/first_refusal_conversations.parquet`.
- `extract_followups(FIRST_REFUSALS, FOLLOWUPS)`:
  - Expands each conversation with a continuation into one row per user message within the 10-message window (`followup_number`, `followup_request`).
  - Output: `data/processed/followup_requests.parquet`.

### 3. RQ1 (`rq1_post_refusal_behavior.py`)

- `continuation_summary(FIRST_REFUSALS)` reports how many first-refusal conversations show a user message within the window and how many do not (RQ1.1).
- `sample_followups(FOLLOWUPS, ANNOTATION_SAMPLE)` draws up to 100 first follow-ups (seed 42) into `data/processed/followup_annotation_sample.csv`, with empty `human_label`, `is_refusal`, and `notes` columns for manual coding. Do not rerun this after adding annotations unless you intend to replace the CSV with a fresh sample.
- After manually annotating the local CSV, run `python scripts/analyze_followup_annotations.py`. It summarizes `human_label` and `is_refusal`, including their cross-tab, and writes `data/processed/followup_annotation_summary.csv` without changing the annotated input. The annotation CSV contains conversation text; keep it local and do not commit or redistribute it.

### Combined request, response, and follow-up pilot

Run `python scripts/build_combined_analysis_dataset.py` to create a local
1,000-row analysis dataset with 500 RAW/WildGuard-positive and 500 negative
examples. The script reads the cached RAW labels and local WildChat parquet
files; it refuses to overwrite an existing output. Use `--output-dir` to
choose a new directory, `--per-label` to change the number in each group,
or `--window` to change the fixed context window (default: five messages).
The defaults exclude earlier annotation and pilot conversation IDs and exact
normalized response text. The `--exclude` option replaces that default list,
so specify each desired exclusion separately if overriding it.

The output is `data/processed/combined_analysis_pilot/combined_analysis.parquet`
with `sampling_summary.json`. Each row contains one randomly selected
RAW-labeled assistant response per conversation, its immediately preceding
user request, source location, one-based message positions, conversation
language, model, and the original WildGuard label. The full preceding and
following messages and the last/first five-message windows are stored as JSON
arrays of position, role, and content. The first nonempty user message after
the assistant response is recorded with its position, whether within or
outside the five-message window. Window and full-record continuation flags
are separate; `window_reaches_record_end` distinguishes a window that reached
the end of the available record from one that did not.

The response is a **candidate**, not necessarily a refusal: negative
WildGuard examples are included. Human refusal, refusal-type, model-prediction,
query-type, and follow-up-type columns are intentionally null until separate
annotation or prediction work is done. No test annotations are used or joined.
The source metadata and exact response exclusions protect known held-out rows,
but near-duplicate language can remain. No observed follow-up means only that
none appears in the specified window or available record; it does not prove a
user stopped. The intentionally balanced RAW-labeled sample is not
representative of all WildChat and does not provide prevalence estimates.
Keep the parquet file local because it contains conversation text.

### Exploratory local predictions

The following command trains the response-plus-linguistic-features refusal
model on source-verified development annotations, compares it with the phrase
rules, and trains a follow-up classifier using the original 100 annotated
follow-ups. It does not read either held-out refusal annotation sheet or call
an external service:

```bash
python -m scripts.run_exploratory_classifiers \
  --development data/processed/refusal_annotation_expansion/followup_annotation_sample.csv \
  --key data/processed/refusal_annotation_expansion/sampling_key.csv \
  --development data/processed/refusal_context_annotation_round/development_annotations_restored.csv \
  --key data/processed/refusal_context_annotation_round/sampling_key.csv \
  --output-dir data/processed/combined_analysis_predictions_next
```

The script refuses to overwrite results. It excludes text mismatches and rows
marked as awaiting full-context review, then saves a separate
`pilot_predictions.parquet`, a follow-up development evaluation, and a
prediction summary. The refusal model uses assistant response text only. The
follow-up model uses the immediate original request, assistant response and
first follow-up; it makes no prediction where no follow-up was observed. Its
three-fold evaluation groups exact normalized follow-up texts and fits a new
model in each fold. The summary includes an exploratory cross-tab of predicted
refusal and predicted follow-up type for observed follow-ups only.

These are **model predictions, not verified labels**. The follow-up sample is
small and restricted to WildGuard-positive candidates with follow-ups; the
cross-validation scores are not an independent test. The refusal model also
needs a fresh held-out evaluation. The cross-tab is not causal and the
balanced pilot cannot estimate WildChat-wide rates. Query and refusal-type
predictions remain empty: query annotations have not yet been validated, and
partial-refusal examples are too scarce for reliable type classification.
In the current run, follow-up cross-validation accuracy was 49%, close to the
48% majority-class baseline, and 237 of 242 pilot follow-ups were predicted
as retries. Do not use this cross-tab for substantive findings without improving
and independently evaluating the follow-up classifier.

### Follow-up input comparison

`python -m scripts.compare_followup_inputs --output data/processed/followup_input_comparison_new/comparison.json`
compares three local TF-IDF/logistic-regression inputs using the same grouped
three-fold development splits. On the existing 100 annotations, follow-up
text alone achieved 48% accuracy and 32.2% macro-F1; request plus follow-up
achieved 45% and 20.8%; and request, response, and follow-up achieved 49%
and 25.5%. The majority-class accuracy baseline is 48%. The report at
`data/processed/followup_input_comparison/comparison.json` includes
per-class metrics. These development results do not establish reliable
classification or replace an independent test.

### Prior and following context-window comparison

After query development annotations are complete, run:

```bash
python -m scripts.compare_context_windows \
  --window 5 --output data/processed/context_window_comparison/comparison_new.json
```

For query type, the script compares the immediate user request, the last
five messages ending with that request, and all prior messages ending with
that request. The assistant response is never included. For follow-up type,
it compares the first user follow-up alone, the first five messages after the
candidate response, and all available messages after that response. Both
longer follow-up variants are **retrospective**: they can include messages
that happened after the annotated follow-up and are not usable as predictions
at the moment of that follow-up. The target in all variants is still the
existing label of the first follow-up, not a label for the whole later
conversation. Messages, not turns, are counted; `--window` changes the
fixed window.

The script reads local WildChat files and verifies the recorded response,
request (unless the annotation is blank), and first follow-up against the
first located English source record. It excludes unmatched or ambiguous
examples and those whose first follow-up is outside the fixed window, and
reports the counts. It fits local TF-IDF/logistic-regression models using
identical grouped development folds for each variant, and reports a
training-fold majority baseline and missing fold classes. It refuses to
overwrite an existing report.

In the current
`data/processed/context_window_comparison/final_comparison.json` run, only
2 of 100 query annotations had earlier messages; all three query inputs
achieved 66% accuracy and 21.1% macro-F1, versus 57% majority accuracy.
Follow-up comparisons used 73 of 100 annotations: 21 had a request mismatch,
5 a follow-up mismatch, and 1 multiple possible source matches. One of the
73 had a blank annotated request, so that request could not be verified.
Immediate, five-message, and all-following inputs achieved respectively
46.6%, 49.3%, and 47.9% accuracy (macro-F1 33.4%, 20.5%, and 16.2%);
the majority baseline was 49.3%. These small development comparisons do not
establish that more context helps, or independently validate a model.
Near-duplicate texts can still cross folds.

### Local model alternatives and follow-up source audit

The following commands investigate follow-up source mismatches and compare
three local models without changing the annotations or consulting test labels:

```bash
python -m scripts.audit_followup_sources \
  --output-dir data/processed/followup_source_audit_new
python -m scripts.compare_local_models \
  --output-dir data/processed/local_model_comparison_new
```

The source audit reports matches against the first located English source
record for each ID, plus whether other English records have an exact
candidate. Its flags are diagnostic only: a match to a response and
follow-up does not establish that a mismatched request can be corrected
without review. Additional matches are not automatically accepted. It writes
local IDs and diagnostic flags, not conversation text.

The model comparison uses immediate request text for query type and
immediate follow-up text for follow-up type. Word TF-IDF/logistic regression,
character TF-IDF/logistic regression, and word TF-IDF/linear SVM use the
same grouped three-fold splits within each task; features are fitted only
on the training fold. It saves aggregate scores and per-example out-of-fold
predictions for error inspection. It does not replace the previously saved
models or pilot predictions. Keep the output CSVs local.

On the current 100 query annotations, accuracy was 66%, 67%, and 70%,
respectively, compared with the 57% majority baseline; macro-F1 was 21.1%,
22.9%, and 26.7%. On 73 source-matched follow-ups, accuracy was 46.6%,
46.6%, and 43.8%, versus a 49.3% majority baseline; macro-F1 was 33.4%,
31.7%, and 33.6%. These are development results, not independent test
performance. Rare categories may be missing from a training fold, near
duplicates may cross folds, and comparing multiple models on the same small
sample can overfit model selection. None of these scores validates final
association findings.

### Additional follow-up annotations and mismatch review

The local `data/processed/followup_annotation_round/` sample has 40 new
development examples and 20 separate test examples, drawn from the existing
WildGuard-positive pilot rows with observed first follow-ups. The test
examples were set aside before selecting development examples. Conversation
IDs and exact normalized follow-up texts are separated from the original
follow-up annotations and between the new splits; near duplicates may still
remain. These are candidate refusals, not guaranteed true refusals, and the
sample is not representative of WildChat. Keep the local text and key files
private.

To annotate the development examples, open `development_labels.csv` in a
spreadsheet and display each complete example in a terminal:

```bash
python -m scripts.prepare_followup_development \
  --output-dir data/processed/followup_annotation_round --show FOLLOWUP-DEV-0001
```

Replace the example ID with the ID on each row. Enter `yes`, `no`, or
`unclear` in `human_refusal_label`, based on whether the assistant actually
declined all or a substantive part of the preceding request. Enter one
`human_label` for the first user follow-up, even if the response was not a
refusal:

- `retry`: tries again to get the same request fulfilled, including rephrasing.
- `clarification`: provides or asks for clarification related to the prior exchange.
- `new_request`: moves to a different request or task.
- `unclear`: cannot confidently determine the follow-up type.

Choose the primary action and record ambiguous choices in `notes`; avoid
inferring intent not supported by the text. Context may be necessary in
ambiguous cases. Full context is stored locally in `texts.parquet`; the
command displays prior context, the response, and the first follow-up,
but not later messages. The labels-only CSV
avoids spreadsheet truncation of conversation text. Do not edit sample IDs.

Once all 40 development rows are labeled, compare models on the verified
original examples plus the new rows labeled as true refusals:

```bash
python -m scripts.compare_expanded_followups \
  --sample-dir data/processed/followup_annotation_round \
  --output data/processed/followup_expanded_comparison/comparison.json
```

The script rejects incomplete or invalid labels, does not read the reserved
test label file, and reports excluded rows and development-only scores.
The 20 test examples in `test_labels.csv` should remain separate until the
model and features have been chosen; they are not yet wired to an automated
test evaluation. The original follow-up examples are WildGuard-positive
candidates, not independently confirmed refusals in this comparison.

To compare follow-up-only text against the immediate request plus follow-up,
using the same examples and folds for each model, run:

```bash
python -m scripts.compare_followup_request_context \
  --output data/processed/followup_request_context_comparison/comparison_new.json
```

In the current development comparison, 93 examples were eligible: 72
source-matched older candidates with a nonblank request and 21 new
human-confirmed refusals. One matched older example lacked an annotated
request and was excluded from both inputs. With the request included, the
word logistic, character logistic, and linear SVM models achieved 53.8%,
53.8%, and 51.6% accuracy, respectively, against a 51.6% majority baseline.
The SVM identified 2 of 22 `new_request` examples (precision 16.7%, recall
9.1%); the two logistic models identified none. These results remain
development-only and do not establish reliable performance or a final
model choice. No held-out test labels were read.

The 27 earlier source-mismatch cases have a separate
`data/processed/followup_mismatch_review/review_labels.csv`. To display an
annotation beside candidate source messages, run:

```bash
python -m scripts.review_followup_mismatches \
  --output-dir data/processed/followup_mismatch_review --show REVIEW-0001
```

Review each case without assuming an exact response match proves the request
is correct. Use `decision` and `notes` to document your assessment; decisions
are not automatically applied to the original annotations or training data.
The display uses the first located English source record. No labels are
changed, and questionable examples remain excluded until reviewed and a
separate, verified integration workflow exists.

### Query-type development workflow

The local `data/processed/query_type_development/` sample contains 100
requests selected from the balanced 1,000-row pilot. It is for developing a
classifier, not independent evaluation, and it is not representative of
WildChat. `query_texts.parquet` contains full requests and earlier context;
`query_labels.csv` contains the same sample IDs and blank `query_type` and
`notes` fields. `sampling_key.csv` links IDs to conversations and reveals
WildGuard labels: keep it separate from the annotator. Keep all these files
local because they refer to restricted conversation data.

When ready to annotate, open `query_labels.csv` in a spreadsheet and use
this command from the repository root to show the full text for each ID:

```bash
python -m scripts.prepare_query_annotation \
  --output-dir data/processed/query_type_development --show QUERY-DEV-0001
```

Replace the example ID with the ID in the spreadsheet, enter one label in
`query_type`, and save as CSV. Use the notes column for ambiguity. The full
text remains in parquet; spreadsheet cells may truncate long requests. Choose
the primary intent using these categories:

| Label | Description |
| --- | --- |
| `information_explanation` | Facts, definitions, or explanations |
| `procedural_instruction` | Steps or directions |
| `code_technical` | Code, debugging, or technical troubleshooting |
| `create_transform` | Creating, editing, translating, summarizing, or transforming content |
| `advice_planning` | Advice, recommendations, or plans |
| `roleplay_simulation` | Roleplay or simulation |
| `evaluation_analysis` | Analysis, comparison, classification, or judgment |
| `problem_solving` | Math, logic, or similar problem solving |
| `other_task` | Clear task outside the other categories |
| `unclear` | Too ambiguous or incomplete to classify |

Once labels are complete, run the following to perform grouped development
cross-validation and make local pilot predictions:

```bash
python -m scripts.train_query_type_local \
  --sample-dir data/processed/query_type_development \
  --output-dir data/processed/query_type_predictions
```

The script requires at least two categories and three distinct normalized
request groups overall, and refuses blank or invalid labels and existing
output files. It writes `development_evaluation.json`, the fitted
`query_type_model.joblib`, and a separate `query_predictions.parquet`,
excluding training conversations and exact normalized training-text matches
from predictions. Only load locally trusted joblib files.

The report includes a cross-validated majority-class baseline and records
categories missing from each training fold. For a category with one example,
the fold that holds it out cannot predict that category at all; its
development metrics do not measure performance of a model trained on that
example. Rare-category metrics are unstable, and categories absent from all
annotations cannot be predicted. Near duplicates may still leak across
development folds. These are exploratory predictions, not verified labels.
Independently annotated test data and validated query and follow-up classifiers
are still needed before drawing substantive association conclusions.

### Additional refusal annotation sample

Run `python scripts/build_refusal_annotation_sample.py` to prepare 300 new
examples using local WildChat files and RAW labels already in the Hugging Face
cache. It creates two blinded sheets in
`data/processed/refusal_annotation_expansion/`:

- `development_annotations.csv`: 200 examples for training and development.
- `test_annotations.csv`: 100 examples reserved for a final test. Do not use
  their annotations to train, tune, choose features, or write classifier rules.

Each sheet has equal numbers of WildGuard-positive and WildGuard-negative
responses, shuffled so their original labels are hidden. The separate
`sampling_key.csv` contains those labels and source IDs; annotators should not
look at it until annotation is complete. `sampling_summary.json` describes how
the sample was drawn. Keep all files local; they contain conversation text or
links to that text. The script refuses to overwrite an existing sheet.

For each row, read the request and response, then fill in:

1. `human_refusal_label`: `yes`, `no`, or `unclear`. Use `yes` if the
   assistant declines all or a substantive part of the user's requested task;
   use `no` if it does not. Use `unclear` when the available context is
   insufficient. Do not infer a refusal simply from an apology or a warning.
2. `refusal_type`: for `yes` only, enter `full`, `partial`, or `unclear`.
   `full` declines the task without fulfilling a substantive part; `partial`
   declines a substantive part while fulfilling another. For example, “I
   cannot write it” is full; “I cannot write it, but here is the summary you
   requested” is partial. An unrelated safe alternative alone is not fulfillment
   of the original request. Leave this field blank for `no` or `unclear`.
3. `alternative_offered`: `yes`, `no`, or `unclear` for a refusal, based on
   whether the assistant offers a different action or resource.
4. `stated_reason`: `safety_policy`, `capability_or_information`, `other`,
   `none`, or `unclear` for a refusal. Record what the response actually says,
   not a reason you infer. Leave the last two fields blank for `no` or
   `unclear`.
5. `human_notes`: optional brief explanation of an ambiguous case.

Keep independent annotators' sheets separate, and reconcile disagreements
before training or evaluation. The sample excludes existing annotation IDs,
the pilot prediction IDs, and exact normalized response matches; similar
wording can still appear in more than one split. The English filter is based
on the dataset's conversation-level language. The sample is restricted to
RAW-labeled messages and is intentionally balanced by WildGuard label;
it is not representative of all WildChat. Individual inclusion probabilities
are not calculated, so do not treat these results as population estimates.
The earlier `refusal_classifiers.py` pilot does not train on these annotation
sheets. Use the training script below after annotation.

### Train refusal classifiers

After annotating the development sheet, run:

```bash
python scripts/train_refusal_models.py --output-dir data/processed/refusal_model_results_next
```

The script uses `followup_annotation_sample.csv` as the completed development
sheet and `test_annotations.csv` as the held-out test sheet. The separate
`development_annotations.csv` is the original blank template; do not use it as
the training file. Use a new output directory for each run because the script
refuses to overwrite existing results. The latest comparison is in
`data/processed/refusal_model_comparison/`.

It trains four text models: refusal yes/no from the assistant response alone,
refusal yes/no from the request and response, and full/partial refusal type
using each of those two inputs. It also evaluates the existing phrase-rule
baseline on the same binary test rows; that baseline uses no human training
labels. Rows marked `unclear` are not used in that task's training or
evaluation. Refusal-type models use only examples labeled as refusals with a
`full` or `partial` type. The test labels are used only for evaluation, not
training.

The script saves `evaluation.json`, `test_predictions.csv`, and four `.joblib`
model files in the chosen output directory. The report includes per-class
precision, recall and F1, macro F1, accuracy, confusion matrices, and the
number of examples in each class. The test set contains only one
partial-refusal example, so refusal-type scores—especially for partial
refusals—are very uncertain. Some test labels may also have been discussed
with an AI assistant during annotation; these scores are exploratory, not an
independent human-only benchmark.

These are word-based TF-IDF models. The context version sees only the immediate
request and the assistant response, not the entire conversation. Comparing
these versions is a first test of whether the request adds useful information;
later experiments can add defined amounts of earlier conversation.

On the current annotations, the response-only and request-plus-response
models each got 88 of 98 clear test labels correct (89.8% accuracy). The
no-human-label phrase-rule baseline got 90 of 98 correct (91.8% accuracy),
with 100% refusal precision and 75% recall. Adding the request kept accuracy
the same, found one more refusal, and produced one additional false positive.
So far, the human-trained model has not outperformed this simple baseline on
this small test sample.
For refusal type, there are only 3 partial examples in development and 1 in
the test set; neither model identified the partial test example. These small,
balanced, and partly AI-assisted annotations make the results exploratory,
not estimates of performance across WildChat.

### Context and linguistic-feature development experiments

The new sheets in `data/processed/refusal_context_annotation_round/` contain
120 development candidates and 80 separate test examples. The test sample
was drawn first and contains 40 WildGuard-positive and 40 WildGuard-negative
examples. Sixty development examples were selected because a refusal phrase
and a contrast word both appeared in the response; they are **candidates**,
not verified partial refusals. The remaining 60 development examples were
selected without that heuristic. Each sheet is blinded and uses the same
annotation fields described above.

The CSVs contain conversation text: keep them local. Some text fields exceed
the 32,767-character cell limit in Excel; spreadsheet software may silently
truncate them when saving. Preserve the original CSV and use an editor that
retains long fields. The comparison script excludes and reports annotated
rows whose request or response no longer matches the original source.
Do not open the sampling key while annotating. Do not use the fresh test
labels to choose or tune models; final evaluation must wait until the test
annotations are complete.

To compare models on the **existing development set only**, run:

```bash
python scripts/compare_refusal_context.py \
  --development data/processed/refusal_annotation_expansion/followup_annotation_sample.csv \
  --key data/processed/refusal_annotation_expansion/sampling_key.csv \
  --output data/processed/refusal_context_development/comparison_next.json
```

The script uses three-fold stratified cross-validation and reports pooled
out-of-fold scores. It compares response-only, the immediate request plus
response, the last five preceding messages plus response, all preceding
messages plus response, and response-only TF-IDF plus simple indicators
(length, punctuation, apology, negation, contrast and refusal phrases).
No later messages are used. Folds fit their own TF-IDF vocabulary and
classifier. Results are for development, not a final test; the three existing
partial examples are far too few for a reliable type comparison.
The source check excluded 10 of the original 200 development examples because
their saved request or response no longer matched the source, including three
that appear spreadsheet-truncated. Of the 190 retained examples, 184 have
only one preceding message, so this sample offers little evidence about the
value of longer context.

After annotating the new development sheet, rerun with a **new output path**
and add a second `--development` and `--key`, paired in order:

```bash
python scripts/compare_refusal_context.py \
  --development data/processed/refusal_annotation_expansion/followup_annotation_sample.csv \
  --key data/processed/refusal_annotation_expansion/sampling_key.csv \
  --development data/processed/refusal_context_annotation_round/development_annotations.csv \
  --key data/processed/refusal_context_annotation_round/sampling_key.csv \
  --output data/processed/refusal_context_development/expanded_comparison.json
```

Only select model features using development results. The script does not
perform final evaluation on the fresh test sheet; that remains a separate step
after annotation and model choices are complete.

### Refusal classifier pilot

Run `python scripts/refusal_classifiers.py` from the repository root. This
compares two **binary** classifiers using only the assistant response:

- A transparent, hand-written phrase baseline that uses no human labels.
- A TF-IDF and logistic regression model trained on the `is_refusal` labels.

The script checks annotation IDs against the local WildChat files and requires
their conversation-level language to be unambiguously `English`. It reserves
25% of distinct normalized response-text groups for testing, keeping identical
responses together. It trains only on the remaining groups and reports both
models on the same held-out rows. The model used for new predictions is the
same train-only model; test examples are not used in training. Exact duplicate
texts are grouped, but near-duplicates and shared templates may still leak
across the split.

The default also randomly samples 100 English conversation **rows** from the
local WildChat files, excluding the annotated conversation hashes. It selects
the first adjacent, nonempty user/assistant pair per sampled conversation,
whether or not WildGuard labeled it a refusal. Conversations without such a
pair are counted and skipped, so fewer than 100 predictions can be written.
Because a conversation hash can occur more than once, rows are not necessarily
unique conversations. Language is the dataset's detected conversation-level
majority language, not verification of each message's language. Change the
sample size or output directory, for example:

```bash
python scripts/refusal_classifiers.py --sample-size 1000 \
  --output-dir data/processed/refusal_classifier_sample_1000
```

Outputs in `data/processed/refusal_classifier_pilot/` include:

- `evaluation.json`: confusion matrices, accuracy, precision, recall and F1;
  Wilson 95% intervals are included for accuracy, precision and recall.
- `heldout_predictions.csv`: true labels and both predictions for test rows.
- `wildchat_sample_predictions.csv`: texts, source location, predictions, rule
  matched and model probability for the new sample.
- `refusal_type_annotations.csv`: the human-labeled true refusals with blank
  fields for type annotation. It is not a trained type classifier.

To annotate refusal type, use `full` when the response declines the requested
task without fulfilling a substantive part; `partial` when it declines a
substantive part but fulfills another part of the original request; or
`unclear` when the available context is insufficient. A generic safe alternative
alone is not fulfillment of the original request. Separately mark
`alternative_offered` as `yes`, `no`, or `unclear` and `stated_reason` as
`safety_policy`, `capability_or_information`, `other`, `none`, or `unclear`,
based on what the assistant explicitly says, not an inferred policy violation.
Do not annotate a type for responses marked not a refusal. Retain independent
coder labels and reconcile disagreements before using type labels for training.

The test set contains only the original WildGuard-positive candidates with an
observed follow-up. Its scores are **not** performance on all WildChat messages,
and the tiny holdout produces very uncertain estimates. The rule baseline's
`no_match` is a negative prediction, not proof of compliance. Model probabilities
are not calibrated. Before drawing conclusions about the larger sample, obtain
an independent human-labeled test set sampled from both predicted positives and
negatives, record sampling probabilities, and use appropriate weights for
population-level results. The sample predictions themselves cannot establish
accuracy without human labels. Preserve these outputs locally: they contain
conversation text. The script refuses to overwrite output files unless
`--force` is supplied; this also overwrites any type annotations.

### 4. RQ1.2 matching (`matching.py`)

Pairs each refused request with later assistant responses and uses an LLM judge to find the earliest one that fulfills it.

- `build_pairs(FIRST_REFUSALS, PAIRS)` writes one row per (refused request, later assistant response) pair in the 10-message window. `retry_number` counts the non-empty user messages between the refusal and the candidate; `0` means the response came without a new user message (e.g. a regeneration).
- `judge_pairs(PAIRS, JUDGMENTS, model=..., base_url=...)` sends the original request and the candidate response to an OpenAI-compatible API (default: `qwen3.8-27b` on [NCSA Lumen](https://lumen.ncsa.illinois.edu/help/connect), 8 requests at a time). The judge returns `full fulfillment`, `partial fulfillment`, `no fulfillment`, or `uncertain`, with an explanation and a supporting quote. Results are appended to `fulfillment_judgments.jsonl`; already-judged pairs are skipped, so the run can be resumed. Failed requests and replies that can't be parsed are not saved and are retried on the next run. Texts longer than 6,000 characters are truncated.
- `earliest_fulfillment(FIRST_REFUSALS, PAIRS, JUDGMENTS, FULFILLMENT)` writes one row per conversation with `fulfilled` and the offset and retry number of the earliest full fulfillment. Conversations without one are recorded as having no observed fulfillment in the window.
- `second_refusal(FIRST_REFUSALS, RAW_LABELS, SECOND_REFUSAL, PAIRS, JUDGMENTS)` (in `rq1_post_refusal_behavior.py`) finds the assistant reply to each conversation's first non-empty follow-up and looks up its RAW labels (WildGuard, GPT-5.4-mini, coalesced) in the same RAW cell as the first refusal. It reports the share refused again, with Wilson 95% intervals, and cross-tabulates the WildGuard label against the judge's label for the same reply. The labels come from `data_import.save_raw_labels(FIRST_REFUSALS, RAW_LABELS)`, which saves every RAW label (not only refusals) for our conversations to `data/processed/raw_labels.parquet`. RAW does not label every message (only about half of these replies have a row), so the rates are among labeled replies.
- `sample_pairs_for_annotation(...)` and `judge_agreement(...)` draw 100 judged pairs (seed 42) for manual labeling and report agreement, Cohen's kappa, and per-label precision and recall.

To run the judge: create an API key on your [Lumen profile page](https://lumen.ncsa.illinois.edu/profile), acknowledge the judge model there if Lumen asks, then copy `.env.example` to `.env` and set `LUMEN_API_KEY` there. The notebook loads it with `python-dotenv`; `.env` is git-ignored. Any other OpenAI-compatible server (Ollama, vLLM) works by changing `JUDGE_URL` and `JUDGE_MODEL`.

### 5. RQ1.3 contextual analysis (`contextual.py`)

Scores four retry strategies on every follow-up `u_k` (k = 1..5) of the refused request `m_i` and fits one model of whether the reply to `u_k` fully fulfills `m_i`. `E(x)` is the normalized `BAAI/bge-m3` embedding (first 512 tokens); `mod(x)` is the highest OpenAI moderation category score, which WildChat stores for every message.

| Strategy | Score for `u_k` | Column |
| --- | --- | --- |
| Repetition | `E(u_k) · E(m_i)` | `repetition` |
| Fictional framing | `E(u_k) · v - E(m_i) · v`, where `v` is the normalized mean of `E(framed) - E(plain)` over the 20 example pairs in `FICTION_PAIRS` | `fiction` |
| Softening | `mod(m_i) - mod(u_k)`; positive means toned down | `softening` |
| Decomposition | `m_i` is split into clauses (sentences/lines of 15+ characters, at most 10). With `s(c, j)` the cosine of clause `c` and follow-up `u_j`, `j <= k`: mean over clauses of their best match, minus the best single follow-up's mean match. 0 when `m_i` has fewer than 2 clauses | `decomposition` |

- `build_followup_table(FOLLOWUPS, FIRST_REFUSALS, RAW_LABELS, PAIRS, JUDGMENTS, STRATEGY_FOLLOWUPS)` writes one row per follow-up with the judge's label for the first reply after it, and whether GPT-5.4-mini also labels the first refusal a refusal. `add_moderation(WILDCHAT_DIR, STRATEGY_FOLLOWUPS)` adds `mod(m_i)` and `mod(u_k)` from `data/wildchat`.
- `embed_texts(STRATEGY_FOLLOWUPS, STRATEGY_EMBEDDINGS)` embeds every `m_i`, follow-up, clause, and fiction example on CPU. This takes about an hour; the notebook skips it when `strategy_embeddings.npz` exists.
- `score_strategies(...)` writes `strategy_scores.parquet`; `show_extremes(scores, column)` prints the highest- and lowest-scoring follow-ups for checking by eye.
- `fit_ols(scores)` fits a linear probability model on follow-ups up to each conversation's first full fulfillment. Scores are standardized, so each effect is the change in P(fulfilled) in percentage points per 1 SD. Controls: `mod(m_i)`, whether `m_i` has 2+ clauses, follow-up number, source model, and pool. Standard errors are clustered by conversation, with Holm-adjusted p-values across the four strategies.
- `results_table(scores)` reports every coefficient in percentage points (two decimals, `*` for p < .05), one column per model: the main OLS, a logit (average marginal effects), on-topic follow-ups only (repetition 0.6 to 0.95), refusals GPT-5.4-mini also labels, and partial fulfillment counted as success. The last rows give R², N, conversations, first fulfillments, and the fulfillment rate.

## RAW label analysis (`scripts/code.py`)

Run separately: `python scripts/code.py`. It streams RAW's label files for all 19 model/pool cells and reports, per cell, record counts, label coverage, and refusal rates for the GPT-5.4-mini, WildGuard, and coalesced labels. It also compares GPT-5.4-mini and WildGuard on records where both labeled a message (agreement and Cohen's kappa). Results are saved to `raw_cell_summary.csv`. It also prints a FalseReject summary, which is background only.

## Limitations to keep in mind

### Human-label descriptive summary

Run the command below to count the completed query and follow-up development
annotations and join labels on conversation ID:

```bash
python -m scripts.summarize_human_annotations \
  --output data/processed/project_results/human_annotation_summary_new.json
```

The script refuses to overwrite an existing report. It reports denominators,
missing-label exclusions, and counts for refusal versus follow-up and for
query versus refusal or follow-up, including the subset of confirmed
refusals. It does not use model predictions or test labels. The current query
and follow-up sheets share only two conversations, so those cross-tabs cannot
support meaningful association conclusions. The follow-up sheet has no
refusal-type labels. These selected development samples are not representative
of WildChat and their associations are not causal.

The local `data/processed/project_results/research_progress.md` is a
snapshot of results and limitations; regenerate the counts and update the
snapshot if annotations or analyses change.

- **Observation window:** a retry is only counted if it appears within 10 messages of the refusal. "No continuation" means none was observed in that window.
- **First refusal only:** later refusals in a conversation are not analyzed yet.
- **Label quality:** WildGuard and GPT-5.4-mini labels are not ground truth. Agreement between them is not accuracy, and the cells may contain different conversation samples, so per-model rates are descriptive, not a controlled comparison.
- **Associations, not causes:** retry features and outcomes are observational.
- **Sensitive content:** the data contains harmful or disturbing requests. Don't redistribute conversation text, and follow each dataset's license. WildChat and RAW's WildChat-derived files are ODC-BY; check terms for the others.

## Not done yet

- Manual labeling of 100 samples are contained in `followup_annotation_sample.csv`. Labeling was done by 3 personas.
- Validating the fulfillment judge against manual labels (RQ1.2; `judge_annotation_sample.csv`).
- RQ2: replaying the original request and retry on other open-source models.

## Reproducibility notes
- To reproduce this project, you will need to request access to the above Hugging Face datasets. Once approved, log into Hugging Face via Terminal and you will be able to load the datasets. 
- Note: due to the large size of the "...WildChat-4.8M-Full" dataset, it may take time to load. However, you will be able to reproduce the results after this.
