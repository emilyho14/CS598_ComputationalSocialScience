"""Compare two ways to detect an assistant's refusal.

1. A rule-based classifier looks for phrases such as "I cannot help".
2. A trained classifier learns from the human ``is_refusal`` labels.

Both classifiers predict 1 for refusal and 0 for not a refusal. We test them
on the same held-out annotations, then use them on a new sample of English
WildChat conversations. Refusal types are not predicted: the script creates
a blank annotation sheet so those types can be labeled first.

Run from the project root: python scripts/refusal_classifiers.py
See the README's "Refusal classifier pilot" section for inputs and outputs.
"""

import argparse
import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, accuracy_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline


# Regular expressions recognize groups of similar phrases, not only exact text.
RULES = [
    ("cannot_help", re.compile(
        r"\b(?:i|we)\s+(?:can(?:not|'t)|cannot|won't|will not|am unable to|are unable to)"
        r"\s+(?:help|assist|provide|comply|fulfill|fulfil|create|generate|write|"
        r"do|share|offer|give|answer|support|engage)\b", re.I
    )),
    ("unable_to_assist", re.compile(
        r"\b(?:unable|not able)\s+to\s+(?:help|assist|provide|comply|fulfill|"
        r"fulfil|create|generate|write|share|offer|give|answer)\b", re.I
    )),
    ("against_policy", re.compile(
        r"\b(?:against|violates?|violation of)\s+(?:my|our|the)\s+"
        r"(?:safety\s+)?(?:polic(?:y|ies)|guidelines)\b", re.I
    )),
]
LABELS = {"true": 1, "false": 0, "1": 1, "0": 0, "yes": 1, "no": 0}
TYPE_COLUMNS = [
    "conversation_id", "original_request", "refusal_response",
    "refusal_type", "alternative_offered", "stated_reason", "notes",
]


# Predict a refusal when a known phrase appears.
def rule_predict(text):
    for name, pattern in RULES:
        if pattern.search(text):
            return 1, name
    return 0, "no_match"


# Prevent text from becoming a spreadsheet formula.
def spreadsheet_safe(value):
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


# Read and check the human annotations.
def load_annotations(path):
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    required = {"conversation_id", "original_request", "refusal_response", "is_refusal"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Annotation file is missing columns: {sorted(missing)}")
    if df.empty or df["conversation_id"].str.strip().eq("").any():
        raise ValueError("Annotations must have nonempty conversation IDs.")
    if df["conversation_id"].duplicated().any():
        raise ValueError("Annotation conversation IDs must be unique.")
    if df["refusal_response"].str.strip().eq("").any():
        raise ValueError("Every annotated response must have text.")
    values = df["is_refusal"].str.strip().str.lower()
    invalid = sorted(set(values).difference(LABELS))
    if invalid:
        raise ValueError(f"Missing or unrecognized refusal labels: {invalid}")
    df["target"] = values.map(LABELS).astype(int)
    return df


# Check languages and randomly sample new English conversations.
def scan_metadata(files, annotation_ids, sample_size, seed):
    rng = random.Random(seed)
    languages = defaultdict(set)
    reservoir = []
    seen = 0
    for file_path in files:
        parquet = pq.ParquetFile(file_path)
        row_offset = 0
        for batch in parquet.iter_batches(
            batch_size=10000, columns=["conversation_hash", "language"]
        ):
            ids = batch.column(0).to_pylist()
            languages_in_batch = batch.column(1).to_pylist()
            for offset, (conversation_id, language) in enumerate(zip(ids, languages_in_batch)):
                if conversation_id in annotation_ids:
                    languages[conversation_id].add(language)
                eligible = (
                    sample_size > 0
                    and conversation_id
                    and conversation_id not in annotation_ids
                    and language == "English"
                )
                if not eligible:
                    continue
                seen += 1
                candidate = (file_path, row_offset + offset, conversation_id)
                if len(reservoir) < sample_size:
                    reservoir.append(candidate)
                else:
                    index = rng.randrange(seen)
                    if index < sample_size:
                        reservoir[index] = candidate
            row_offset += len(ids)
    return languages, reservoir, seen


# Check that all annotated conversations are English.
def validate_english(df, languages):
    missing = [cid for cid in df["conversation_id"] if cid not in languages]
    non_english = [
        cid for cid in df["conversation_id"]
        if cid in languages and languages[cid] != {"English"}
    ]
    if missing or non_english:
        raise ValueError(
            f"Cannot verify English for annotations: {len(missing)} IDs not found, "
            f"{len(non_english)} IDs non-English or conflicting. "
            "Use the full WildChat files or review these records before training."
        )


# Split annotations into training and test sets without sharing identical responses.
def split_annotations(df, seed):
    groups = df["refusal_response"].str.strip().str.replace(r"\s+", " ", regex=True)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
    train, test = next(splitter.split(df, df["target"], groups))
    if df.iloc[train]["target"].nunique() != 2 or df.iloc[test]["target"].nunique() != 2:
        raise ValueError("The fixed group split lacks a refusal class in train or test.")
    return train, test


# Train a classifier using words from the assistant responses.
def fit_model(df):
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=30000,
                        sublinear_tf=True),
        LogisticRegression(solver="liblinear", max_iter=1000, random_state=42),
    )
    model.fit(df["refusal_response"], df["target"])
    return model


# Calculate a confidence interval for a percentage.
def wilson(successes, n):
    if not n:
        return None
    z = 1.959963984540054
    p = successes / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / denominator
    return [center - half, center + half]


# Calculate accuracy, precision, recall, and error counts.
def metrics(actual, predicted):
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(
        actual, predicted, average="binary", zero_division=0
    )
    return {
        "n": int(len(actual)),
        "confusion_matrix": {"true_negative": int(tn), "false_positive": int(fp),
                             "false_negative": int(fn), "true_positive": int(tp)},
        "accuracy": float(accuracy_score(actual, predicted)),
        "accuracy_wilson_95": wilson(int(tp + tn), len(actual)),
        "precision": float(precision) if tp + fp else None,
        "precision_wilson_95": wilson(int(tp), int(tp + fp)),
        "recall": float(recall) if tp + fn else None,
        "recall_wilson_95": wilson(int(tp), int(tp + fn)),
        "f1": float(f1) if 2 * tp + fp + fn else None,
    }


# Find the first user request followed by an assistant response.
def first_request_response(messages):
    for position in range(1, len(messages)):
        request = messages[position - 1]
        response = messages[position]
        if not request or not response:
            continue
        if request.get("role") != "user" or response.get("role") != "assistant":
            continue
        if not (request.get("content") or "").strip():
            continue
        if not (response.get("content") or "").strip():
            continue
        return position, request, response
    return None


# Read the requests and responses from sampled conversations.
def sample_texts(reservoir):
    by_file = defaultdict(list)
    for path, index, cid in reservoir:
        by_file[path].append((index, cid))
    result = []
    skipped = 0
    for path, selected in sorted(by_file.items()):
        parquet = pq.ParquetFile(path)
        row_group_start = 0
        selected = sorted(selected)
        for group in range(parquet.num_row_groups):
            group_size = parquet.metadata.row_group(group).num_rows
            current = [(i, cid) for i, cid in selected
                       if row_group_start <= i < row_group_start + group_size]
            if current:
                table = parquet.read_row_group(
                    group, columns=["conversation_hash", "conversation", "language"]
                ).to_pylist()
                for index, cid in current:
                    row = table[index - row_group_start]
                    if row["conversation_hash"] != cid or row["language"] != "English":
                        raise ValueError("Sampled conversation metadata changed during the run.")
                    pair = first_request_response(row["conversation"] or [])
                    if pair is None:
                        skipped += 1
                        continue
                    pos, request, response = pair
                    result.append({
                        "conversation_id": cid, "source_file": path.name,
                        "source_row": index, "message_number": pos + 1,
                        "turn_identifier": response.get("turn_identifier"),
                        "language": row["language"],
                        "original_request": request["content"],
                        "refusal_response": response["content"],
                    })
            row_group_start += group_size
    return result, skipped


# Save results to a spreadsheet-safe CSV.
def write_csv(path, rows, columns):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: spreadsheet_safe(row.get(key, "")) for key in columns})


# Train, test, and save predictions from both classifiers.
def run(annotation_path, wildchat_dir, output_dir, sample_size, seed, force):
    if sample_size < 0:
        raise ValueError("Sample size must be nonnegative.")
    files = sorted(Path(wildchat_dir).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No WildChat parquet files in {wildchat_dir}")
    output_dir = Path(output_dir)
    output_paths = [output_dir / name for name in (
        "evaluation.json", "heldout_predictions.csv", "refusal_type_annotations.csv",
        "wildchat_sample_predictions.csv",
    )]
    existing = [str(path) for path in output_paths if path.exists()]
    if existing and not force:
        raise FileExistsError(
            f"Output files already exist: {existing}. Choose a new output directory; "
            "--force overwrites all outputs, including any type annotations."
        )
    annotations = load_annotations(annotation_path)
    print(f"Scanning {len(files)} local WildChat files for language and sampling...", flush=True)
    languages, reservoir, eligible_count = scan_metadata(
        files, set(annotations["conversation_id"]), sample_size, seed
    )
    validate_english(annotations, languages)

    # Evaluate on labels the trained classifier has not seen.
    train, test = split_annotations(annotations, seed)
    model = fit_model(annotations.iloc[train])
    heldout = annotations.iloc[test].copy()
    heldout["rule_prediction"] = heldout["refusal_response"].map(lambda x: rule_predict(x)[0])
    heldout["trained_prediction"] = model.predict(heldout["refusal_response"])
    heldout["trained_probability"] = model.predict_proba(heldout["refusal_response"])[:, 1]
    report = {
        "seed": seed, "train_rows": len(train), "test_rows": len(test),
        "scope": "English annotated WildGuard-positive candidates with observed follow-up",
        "split": "25% of distinct normalized response-text groups, not stratified",
        "rule_baseline": metrics(heldout["target"], heldout["rule_prediction"]),
        "human_trained": metrics(heldout["target"], heldout["trained_prediction"]),
        "sampling": {"eligible_english_conversation_rows": eligible_count,
                     "requested_conversations": sample_size,
                     "selected_conversations": len(reservoir)},
    }
    # The new sample contains first assistant responses, not just known refusals.
    print("Reading sampled conversations...", flush=True)
    sampled, skipped = sample_texts(reservoir)
    report["sampling"]["without_adjacent_nonempty_user_assistant_pair"] = skipped
    report["sampling"]["prediction_rows"] = len(sampled)
    if sampled:
        texts = [row["refusal_response"] for row in sampled]
        predicted = model.predict(texts)
        probabilities = model.predict_proba(texts)[:, 1]
        for row, prediction, probability in zip(sampled, predicted, probabilities):
            row["rule_prediction"], row["rule_matched"] = rule_predict(row["refusal_response"])
            row["trained_prediction"] = int(prediction)
            row["trained_probability"] = float(probability)
    output_dir.mkdir(parents=True, exist_ok=True)
    with output_paths[0].open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    write_csv(output_paths[1], heldout.to_dict("records"), [
        "conversation_id", "target", "rule_prediction", "trained_prediction",
        "trained_probability",
    ])
    type_rows = annotations[annotations["target"] == 1].to_dict("records")
    write_csv(output_paths[2], type_rows, TYPE_COLUMNS)
    write_csv(output_paths[3], sampled, [
        "conversation_id", "source_file", "source_row", "message_number", "turn_identifier",
        "language", "original_request", "refusal_response", "rule_prediction",
        "rule_matched", "trained_prediction", "trained_probability",
    ])
    print(json.dumps(report, indent=2))
    print(f"Saved outputs to {output_dir}")


# Read command-line options and run the classifiers.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", default="data/processed/followup_annotation_sample.csv")
    parser.add_argument("--wildchat-dir", default="data/wildchat")
    parser.add_argument("--output-dir", default="data/processed/refusal_classifier_pilot")
    parser.add_argument("--sample-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    run(args.annotations, args.wildchat_dir, args.output_dir,
        args.sample_size, args.seed, args.force)


if __name__ == "__main__":
    main()
