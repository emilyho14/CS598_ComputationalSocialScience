"""Compare refusal models using development annotations and earlier messages."""

import argparse
import json
import math
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

if __package__:
    from .build_refusal_annotation_sample import normalized_text
    from .refusal_classifiers import rule_predict
    from .train_refusal_models import load_annotations, score_model
else:
    from build_refusal_annotation_sample import normalized_text
    from refusal_classifiers import rule_predict
    from train_refusal_models import load_annotations, score_model


# Read only the saved development conversations and verify their source texts.
def add_conversation_context(annotations, key_path, wildchat_dir, exclude_mismatched=False):
    key = pd.read_csv(key_path, dtype=str, keep_default_na=False)
    required = {"sample_id", "split", "conversation_id", "source_file",
                "source_row", "message_number"}
    if not required.issubset(key.columns):
        raise ValueError(f"{key_path} is missing required sampling-key columns.")
    if key["sample_id"].duplicated().any():
        raise ValueError(f"{key_path} has duplicate sample IDs.")
    rows = annotations.merge(key, on="sample_id", how="left", validate="one_to_one")
    if rows["conversation_id"].isna().any() or not rows["split"].eq("development").all():
        raise ValueError("Every annotation must match a development row in the sampling key.")
    if rows["conversation_id"].duplicated().any():
        raise ValueError("Development annotations contain repeated conversations.")

    contexts = {}
    truncated_ids = []
    mismatched_ids = []
    skipped_indices = set()
    for filename, group in rows.groupby("source_file", sort=True):
        if Path(filename).name != filename:
            raise ValueError(f"Invalid source filename: {filename}")
        source = pq.ParquetFile(Path(wildchat_dir) / filename)
        positions = {}
        for index, row in group.iterrows():
            position = int(row["source_row"])
            if position < 0:
                raise ValueError("Source row cannot be negative.")
            positions.setdefault(position, []).append((index, row))
        start = 0
        for group_number in range(source.num_row_groups):
            end = start + source.metadata.row_group(group_number).num_rows
            wanted = [position for position in positions if start <= position < end]
            if wanted:
                records = source.read_row_group(
                    group_number, columns=["conversation_hash", "language", "conversation"]
                ).to_pylist()
                for position in wanted:
                    record = records[position - start]
                    for index, row in positions[position]:
                        messages = record["conversation"] or []
                        response_index = int(row["message_number"]) - 1
                        if (record["conversation_hash"] != row["conversation_id"]
                                or record["language"] != "English"
                                or not 0 < response_index < len(messages)):
                            raise ValueError(f"Invalid source location for {row['sample_id']}.")
                        request, response = messages[response_index - 1:response_index + 1]
                        if (not request or not response or request.get("role") != "user"
                                or response.get("role") != "assistant"):
                            raise ValueError(f"Source text mismatch for {row['sample_id']}.")
                        pairs = [
                            (row["original_request"], request.get("content")),
                            (row["refusal_response"], response.get("content")),
                        ]
                        mismatches = [
                            (annotated, source_text) for annotated, source_text in pairs
                            if normalized_text(annotated) != normalized_text(source_text)
                        ]
                        if mismatches:
                            if all(
                                len(annotated) >= 32000
                                and normalized_text(source_text).startswith(normalized_text(annotated))
                                for annotated, source_text in mismatches
                            ):
                                skipped_indices.add(index)
                                truncated_ids.append(row["sample_id"])
                                continue
                            if exclude_mismatched:
                                skipped_indices.add(index)
                                mismatched_ids.append(row["sample_id"])
                                continue
                            raise ValueError(f"Source text mismatch for {row['sample_id']}.")
                        prior = messages[:response_index]
                        if any(not message or not isinstance(message.get("content"), str)
                               or not message.get("role") for message in prior):
                            raise ValueError(f"Missing earlier message content for {row['sample_id']}.")
                        contexts[index] = {
                            "immediate": format_messages(prior[-1:], response),
                            "last_five": format_messages(prior[-5:], response),
                            "all_prior": format_messages(prior, response),
                            "prior_message_count": len(prior),
                        }
            start = end
        if any(index not in contexts and index not in skipped_indices for index in group.index):
            raise ValueError(f"Source row not found in {filename}.")
    if truncated_ids:
        warnings.warn(f"Excluded spreadsheet-truncated annotation text: {truncated_ids}")
    if mismatched_ids:
        warnings.warn(f"Excluded annotation/source text mismatches: {mismatched_ids}")
    rows = rows.drop(index=list(skipped_indices))
    result = pd.concat([rows, pd.DataFrame.from_dict(contexts, orient="index")], axis=1)
    result.attrs["excluded_truncated_sample_ids"] = truncated_ids
    result.attrs["excluded_mismatched_sample_ids"] = mismatched_ids
    return result


# Combine earlier messages with the response being classified, never later messages.
def format_messages(prior, response):
    return "\n".join(
        [f"{message['role'].upper()}: {message['content']}" for message in prior]
        + [f"ASSISTANT RESPONSE: {response['content']}"]
    )


# Turn simple response-language indicators into numbers.
def linguistic_features(texts):
    features = []
    for text in texts:
        words = re.findall(r"\b\w+\b", text.lower())
        features.append({
            "log_word_count": math.log1p(len(words)),
            "log_question_marks": math.log1p(text.count("?")),
            "log_exclamation_marks": math.log1p(text.count("!")),
            "apology": int(bool(re.search(r"\b(?:sorry|apologize|apologies)\b", text, re.I))),
            "negation": int(bool(re.search(r"\b(?:no|not|cannot|can't|won't|never)\b", text, re.I))),
            "contrast": int(bool(re.search(r"\b(?:but|however|although|instead)\b", text, re.I))),
            "phrase_rule": rule_predict(text)[0],
        })
    return features


# Build either a text-only model or one with added response-language indicators.
def make_experiment_model(with_linguistics=False):
    text_features = TfidfVectorizer(
        ngram_range=(1, 2), min_df=1, max_features=30000, sublinear_tf=True
    )
    if with_linguistics:
        features = FeatureUnion([
            ("text", text_features),
            ("linguistics", Pipeline([
                ("extract", FunctionTransformer(linguistic_features, validate=False)),
                ("encode", DictVectorizer()),
                ("scale", StandardScaler(with_mean=False)),
            ])),
        ])
    else:
        features = text_features
    return Pipeline([
        ("features", features),
        ("classifier", LogisticRegression(
            solver="liblinear", class_weight="balanced", max_iter=1000, random_state=42
        )),
    ])


# Compare fixed feature choices with the same development-only folds.
def evaluate_development(rows, folds=3):
    inputs = {
        "response_only": rows["refusal_response"],
        "immediate_request": rows["immediate"],
        "last_five_messages": rows["last_five"],
        "all_prior_messages": rows["all_prior"],
        "response_plus_linguistics": rows["refusal_response"],
    }
    results = {}
    for task, target, classes, eligible in [
        ("refusal", "human_refusal_label", ["no", "yes"],
         rows["human_refusal_label"].isin(["no", "yes"])),
        ("refusal_type", "refusal_type", ["full", "partial"],
         rows["human_refusal_label"].eq("yes") & rows["refusal_type"].isin(["full", "partial"])),
    ]:
        subset = rows[eligible].reset_index(drop=True)
        counts = subset[target].value_counts().to_dict()
        if any(counts.get(label, 0) < folds for label in classes):
            results[task] = {
                "class_counts": counts,
                "status": f"Not evaluated: each class needs at least {folds} examples.",
            }
            continue
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
        splits = list(splitter.split(subset, subset[target]))
        task_metrics = {}
        for name, all_text in inputs.items():
            texts = all_text[eligible].reset_index(drop=True)
            predicted = np.empty(len(subset), dtype=object)
            for train_index, validation_index in splits:
                model = make_experiment_model(name == "response_plus_linguistics")
                model.fit(texts.iloc[train_index], subset[target].iloc[train_index])
                predicted[validation_index] = model.predict(texts.iloc[validation_index])
            task_metrics[name] = score_model(
                subset[target].tolist(), predicted.tolist(), classes
            )
        results[task] = {"class_counts": counts, "metrics": task_metrics}
    return results


# Run the comparison without loading any held-out annotation labels.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", action="append", required=True)
    parser.add_argument("--key", action="append", required=True)
    parser.add_argument("--wildchat-dir", default="data/wildchat")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if len(args.development) != len(args.key):
        parser.error("Provide one --key for each --development file, in the same order.")
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    parts = [
        add_conversation_context(
            load_annotations(dev), key, args.wildchat_dir, exclude_mismatched=True
        )
        for dev, key in zip(args.development, args.key)
    ]
    excluded_truncated = [
        sample_id for part in parts
        for sample_id in part.attrs.get("excluded_truncated_sample_ids", [])
    ]
    excluded_mismatched = [
        sample_id for part in parts
        for sample_id in part.attrs.get("excluded_mismatched_sample_ids", [])
    ]
    rows = pd.concat(parts, ignore_index=True)
    if rows["sample_id"].duplicated().any() or rows["conversation_id"].duplicated().any():
        raise ValueError("Development files have overlapping IDs or conversations.")
    normalized = rows["refusal_response"].map(normalized_text)
    if normalized.duplicated().any():
        raise ValueError("Development files contain duplicate response text.")
    report = {
        "scope": "Development-only, three-fold stratified cross-validation; no test labels read.",
        "development_files": args.development,
        "excluded_truncated_sample_ids": excluded_truncated,
        "excluded_mismatched_sample_ids": excluded_mismatched,
        "prior_message_counts": {
            "one": int((rows["prior_message_count"] == 1).sum()),
            "two_to_five": int(rows["prior_message_count"].between(2, 5).sum()),
            "more_than_five": int((rows["prior_message_count"] > 5).sum()),
        },
        "limitations": (
            "Development-only results are for model selection, not final evaluation. "
            "Type results are unreliable when partial refusals are scarce. "
            "Near-duplicate texts can still appear in different folds."
        ),
        "results": evaluate_development(rows),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print(json.dumps(report, indent=2))
    print(f"Saved development results to {output}")


if __name__ == "__main__":
    main()
