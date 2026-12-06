"""Compare local query and follow-up classifiers using different context windows."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from sklearn.model_selection import StratifiedGroupKFold

if __package__:
    from .build_refusal_annotation_sample import locate_english, normalized_text
    from .run_exploratory_classifiers import load_followup_annotations, make_followup_model
    from .train_query_type_local import load_development, make_model
    from .train_refusal_models import score_model
else:
    from build_refusal_annotation_sample import locate_english, normalized_text
    from run_exploratory_classifiers import load_followup_annotations, make_followup_model
    from train_query_type_local import load_development, make_model
    from train_refusal_models import score_model


# Format only the role and text, omitting source metadata.
def format_messages(messages):
    for message in messages:
        if (not isinstance(message, dict) or not isinstance(message.get("role"), str)
                or not isinstance(message.get("content"), str)):
            raise ValueError("A context message is missing a role or text.")
    return "\n".join(f"{message['role'].upper()}: {message['content']}" for message in messages)


# Earlier context ends immediately before the annotated user request.
def query_inputs(df, window):
    if window < 1:
        raise ValueError("Window must be at least one message.")
    result = {"immediate": [], "fixed_window": [], "all_prior": []}
    earlier_counts = []
    for row in df.itertuples():
        prior = json.loads(row.preceding_context_json)
        if not isinstance(prior, list):
            raise ValueError(f"Earlier context must be a list for {row.sample_id}.")
        request = {"role": "user", "content": row.query_text}
        earlier_counts.append(len(prior))
        result["immediate"].append(format_messages([request]))
        result["fixed_window"].append(format_messages(prior[-(window - 1):] + [request]
                                                       if window > 1 else [request]))
        result["all_prior"].append(format_messages(prior + [request]))
    return result, earlier_counts


# Recover the exact annotated first follow-up and its later available messages.
def recover_followup_context(annotations, wildchat_dir):
    files = sorted(Path(wildchat_dir).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No WildChat parquet files in {wildchat_dir}")
    locations = locate_english(files, set(annotations["conversation_id"]))
    by_file = defaultdict(list)
    for index, row in annotations.iterrows():
        if row["conversation_id"] in locations:
            path, position = locations[row["conversation_id"]]
            by_file[path].append((position, index))
    found = {}
    reasons = defaultdict(int)
    reasons["source_not_found"] = len(annotations) - len(locations)
    for path, wanted in sorted(by_file.items()):
        parquet = pq.ParquetFile(path)
        offset = 0
        for group in range(parquet.num_row_groups):
            end = offset + parquet.metadata.row_group(group).num_rows
            selected = [(position, index) for position, index in wanted if offset <= position < end]
            if selected:
                records = parquet.read_row_group(
                    group, columns=["conversation_hash", "language", "conversation"]
                ).to_pylist()
                for position, index in selected:
                    row = annotations.loc[index]
                    source = records[position - offset]
                    if source["conversation_hash"] != row["conversation_id"] or source["language"] != "English":
                        raise ValueError("WildChat source changed while reading follow-up contexts.")
                    messages = source["conversation"] or []
                    format_messages(messages)
                    response_matches = []
                    request_matches = []
                    matches = []
                    for i in range(1, len(messages)):
                        request, response = messages[i - 1:i + 1]
                        if request["role"] != "user" or response["role"] != "assistant":
                            continue
                        if normalized_text(response["content"]) != normalized_text(row["refusal_response"]):
                            continue
                        response_matches.append(i)
                        if row["original_request"].strip() and normalized_text(request["content"]) != normalized_text(row["original_request"]):
                            continue
                        request_matches.append(i)
                        following = messages[i + 1:]
                        first = next((message for message in following
                                      if message["role"] == "user" and message["content"].strip()), None)
                        if first and normalized_text(first["content"]) == normalized_text(row["followup_request"]):
                            matches.append(following)
                    if len(matches) == 1:
                        found[index] = matches[0]
                    elif not response_matches:
                        reasons["response_mismatch"] += 1
                    elif not request_matches:
                        reasons["request_mismatch"] += 1
                    elif not matches:
                        reasons["followup_mismatch"] += 1
                    else:
                        reasons["ambiguous_source_matches"] += 1
            offset = end
    recovered = annotations.loc[list(found)].copy()
    recovered["following_messages"] = pd.Series(found)
    recovered = recovered.sort_index()
    return recovered, dict(reasons)


# The target remains the first follow-up label even when later messages are included.
def followup_inputs(df, window):
    if window < 1:
        raise ValueError("Window must be at least one message.")
    result = {"immediate": [], "fixed_window": [], "all_following": []}
    counts = []
    for row in df.itertuples():
        messages = row.following_messages
        first_index = next((i for i, message in enumerate(messages)
                            if message["role"] == "user" and message["content"].strip()), None)
        if first_index is None or normalized_text(messages[first_index]["content"]) != normalized_text(row.followup_request):
            raise ValueError("Recovered messages do not match the annotated first follow-up.")
        if first_index >= window:
            raise ValueError("The fixed window does not contain the annotated first follow-up.")
        counts.append(len(messages))
        result["immediate"].append(format_messages([messages[first_index]]))
        result["fixed_window"].append(format_messages(messages[:window]))
        result["all_following"].append(format_messages(messages))
    return result, counts


# Use identical grouped folds for each input and compute a training-only baseline.
def compare_windows(df, inputs, labels, groups, model_factory):
    classes = sorted(labels.unique())
    if len(classes) < 2 or groups.nunique() < 3:
        raise ValueError("Comparison needs at least two classes and three distinct text groups.")
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    splits = list(splitter.split(df, labels, groups))
    predictions = {name: pd.Series(index=df.index, dtype="object") for name in inputs}
    baseline = pd.Series(index=df.index, dtype="object")
    folds = []
    for number, (train, validation) in enumerate(splits, 1):
        train_labels = labels.iloc[train]
        if train_labels.nunique() < 2 or set(groups.iloc[train]) & set(groups.iloc[validation]):
            raise ValueError(f"Invalid training classes or overlapping groups in fold {number}.")
        baseline_label = sorted(train_labels.value_counts().items(), key=lambda item: (-item[1], item[0]))[0][0]
        baseline.iloc[validation] = baseline_label
        folds.append({"fold": number, "training_rows": len(train), "validation_rows": len(validation),
                      "missing_training_classes": sorted(set(classes) - set(train_labels))})
        for name, values in inputs.items():
            texts = pd.Series(values, index=df.index)
            model = model_factory()
            model.fit(texts.iloc[train], train_labels)
            predictions[name].iloc[validation] = model.predict(texts.iloc[validation])
    if baseline.isna().any() or any(values.isna().any() for values in predictions.values()):
        raise ValueError("Some examples did not receive out-of-fold predictions.")
    return {
        "folds": folds, "class_counts": labels.value_counts().to_dict(),
        "majority_baseline": score_model(labels.tolist(), baseline.tolist(), classes),
        "results": {name: score_model(labels.tolist(), values.tolist(), classes)
                    for name, values in predictions.items()},
    }


# Compare both tasks using the same annotations and folds within each task.
def run(sample_dir, followup_path, wildchat_dir, output, window):
    output = Path(output)
    if window < 1:
        raise ValueError("Window must be at least one message.")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    queries = load_development(sample_dir)
    query_texts, prior_counts = query_inputs(queries, window)
    query_report = compare_windows(queries, query_texts, queries["query_type"],
                                   queries["query_text"].map(normalized_text), make_model)
    query_report["context_counts"] = {
        "rows": len(queries), "rows_with_earlier_messages": sum(count > 0 for count in prior_counts),
        "rows_with_more_than_window_messages": sum(count + 1 > window for count in prior_counts),
    }
    annotations = load_followup_annotations(followup_path)
    recovered, exclusions = recover_followup_context(annotations, wildchat_dir)
    within_window = recovered["following_messages"].map(
        lambda messages: any(message["role"] == "user" and message["content"].strip()
                             for message in messages[:window])
    )
    eligible = recovered.loc[within_window].copy()
    followup_texts, following_counts = followup_inputs(eligible, window)
    followup_report = compare_windows(eligible, followup_texts, eligible["human_label"],
                                      eligible["followup_request"].map(normalized_text),
                                      make_followup_model)
    followup_report["context_counts"] = {
        "annotation_rows": len(annotations), "source_verified_rows": len(recovered),
        "verified_rows_with_blank_annotated_request": int(recovered["original_request"].str.strip().eq("").sum()),
        "first_followup_outside_window": int((~within_window).sum()),
        "comparison_rows": len(eligible), "excluded": exclusions,
        "rows_with_more_than_one_following_message": sum(count > 1 for count in following_counts),
        "rows_with_more_than_window_messages": sum(count > window for count in following_counts),
    }
    report = {
        "window_messages": window,
        "method": "Three-fold grouped development cross-validation; identical folds within each task.",
        "query": query_report, "followup": followup_report,
        "limitations": "Development comparisons only, not independent evaluation. Query context "
                       "excludes the response. Follow-up target is the first user follow-up: "
                       "longer inputs include later messages and are retrospective, not "
                       "predictions available immediately after that follow-up. Neither task's "
                       "labels describe the full conversation. Rare categories may be missing "
                       "from a training fold. Near-duplicate texts can cross folds.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-dir", default="data/processed/query_type_development")
    parser.add_argument("--followups", default="data/processed/ORIGINAL_followup_annotation_sample.csv")
    parser.add_argument("--wildchat-dir", default="data/wildchat")
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    run(args.sample_dir, args.followups, args.wildchat_dir, args.output, args.window)


if __name__ == "__main__":
    main()
