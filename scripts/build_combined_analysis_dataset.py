"""Build a balanced RAW-labeled WildChat dataset with before and after context."""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

if __package__:
    from .build_refusal_annotation_sample import (
        choose_rows, locate_english, normalized_text, raw_candidates,
        read_candidate_texts, read_existing,
    )
    from .data_import import RAW_REPO
else:
    from build_refusal_annotation_sample import (
        choose_rows, locate_english, normalized_text, raw_candidates,
        read_candidate_texts, read_existing,
    )
    from data_import import RAW_REPO


DEFAULT_EXCLUSIONS = [
    "data/processed/ORIGINAL_followup_annotation_sample.csv",
    "data/processed/refusal_classifier_pilot_verified/wildchat_sample_predictions.csv",
    "data/processed/refusal_annotation_expansion/sampling_key.csv",
    "data/processed/refusal_annotation_expansion/followup_annotation_sample.csv",
    "data/processed/refusal_annotation_expansion/test_annotations.csv",
    "data/processed/refusal_context_annotation_round/sampling_key.csv",
    "data/processed/refusal_context_annotation_round/development_annotations_restored.csv",
    "data/processed/refusal_context_annotation_round/test_annotations.csv",
]


# Keep only message positions, roles, and text rather than personal metadata.
def simplify_messages(messages):
    cleaned = []
    for position, message in enumerate(messages, 1):
        if (not isinstance(message, dict) or not isinstance(message.get("role"), str)
                or not isinstance(message.get("content"), str)):
            raise ValueError(f"Message {position} has a missing role or text.")
        cleaned.append({
            "position": position,
            "role": message["role"],
            "content": message["content"],
        })
    return cleaned


# Build one analysis row around the selected RAW-labeled assistant response.
def make_analysis_row(candidate, source, window):
    messages = simplify_messages(source["conversation"] or [])
    index = candidate["message_number"] - 1
    if source["conversation_hash"] != candidate["conversation_id"] or source["language"] != "English":
        raise ValueError(f"Source metadata mismatch for {candidate['conversation_id']}.")
    if not 0 < index < len(messages):
        raise ValueError(f"Invalid message position for {candidate['conversation_id']}.")
    request, response = messages[index - 1:index + 1]
    if (request["role"] != "user" or response["role"] != "assistant"
            or normalized_text(request["content"]) != normalized_text(candidate["original_request"])
            or normalized_text(response["content"]) != normalized_text(candidate["refusal_response"])):
        raise ValueError(f"Source text mismatch for {candidate['conversation_id']}.")
    prior = messages[:index]
    after = messages[index + 1:]
    first_followup = next(
        (message for message in after
         if message["role"] == "user" and message["content"].strip()), None
    )
    window_followup = next(
        (message for message in after[:window]
         if message["role"] == "user" and message["content"].strip()), None
    )
    return {
        "conversation_id": candidate["conversation_id"],
        "source_file": candidate["source_file"],
        "source_row": candidate["source_row"],
        "language": source["language"],
        "model": source["model"],
        "raw_cells": json.dumps(candidate["raw_cells"]),
        "response_position": response["position"],
        "request_position": request["position"],
        "response_turn_identifier": candidate["turn_identifier"],
        "original_request": request["content"],
        "assistant_response": response["content"],
        "wildguard_refusal_label": candidate["wildguard_label"],
        "prior_messages_json": json.dumps(prior, ensure_ascii=False),
        "prior_window_json": json.dumps(prior[-window:], ensure_ascii=False),
        "following_messages_json": json.dumps(after, ensure_ascii=False),
        "following_window_json": json.dumps(after[:window], ensure_ascii=False),
        "prior_message_count": len(prior),
        "following_message_count": len(after),
        "window_size": window,
        "followup_observed_in_window": window_followup is not None,
        "followup_observed_in_record": first_followup is not None,
        "first_followup_position": first_followup["position"] if first_followup else None,
        "first_followup_text": first_followup["content"] if first_followup else None,
        "window_reaches_record_end": len(after) <= window,
        "observation_limit": "end_of_available_record",
        "human_refusal_label": None,
        "human_refusal_type": None,
        "refusal_model_prediction": None,
        "refusal_type_model_prediction": None,
        "query_type": None,
        "followup_type": None,
    }


# Load selected source rows once per parquet row group.
def read_analysis_rows(selected, wildchat_dir, window):
    by_file = defaultdict(list)
    for candidate in selected:
        by_file[candidate["source_file"]].append(candidate)
    found = {}
    for filename, candidates in sorted(by_file.items()):
        if Path(filename).name != filename:
            raise ValueError(f"Invalid source filename: {filename}")
        source = pq.ParquetFile(Path(wildchat_dir) / filename)
        start = 0
        for group in range(source.num_row_groups):
            end = start + source.metadata.row_group(group).num_rows
            wanted = [row for row in candidates if start <= row["source_row"] < end]
            if wanted:
                records = source.read_row_group(
                    group, columns=["conversation_hash", "language", "model", "conversation"]
                ).to_pylist()
                for candidate in wanted:
                    record = records[candidate["source_row"] - start]
                    found[candidate["conversation_id"]] = make_analysis_row(candidate, record, window)
            start = end
    if len(found) != len(selected):
        raise ValueError("Some selected source rows were not found or were duplicated.")
    return [found[row["conversation_id"]] for row in selected]


# Select one RAW-labeled response per conversation and keep strata balanced.
def build_dataset(manifest, labels_dir, wildchat_dir, exclusions, output_dir,
                  per_label=500, seed=1234, window=5, batch_size=1000):
    if per_label < 1 or window < 1 or batch_size < 1:
        raise ValueError("Sample size, window and batch size must be positive.")
    output_dir = Path(output_dir)
    dataset_path = output_dir / "combined_analysis.parquet"
    summary_path = output_dir / "sampling_summary.json"
    if dataset_path.exists() or summary_path.exists():
        raise FileExistsError("Output already exists; choose a new output directory.")
    files = sorted(Path(wildchat_dir).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No WildChat parquet files in {wildchat_dir}")
    excluded_ids, excluded_responses = read_existing(exclusions)
    rng = random.Random(seed)
    candidates, conflicts = raw_candidates(manifest, labels_dir, excluded_ids, rng)
    print(f"Finding English conversations in {len(files)} WildChat files...", flush=True)
    locations = locate_english(files, candidates)
    ordered = [candidates[cid] for cid in sorted(locations)]
    rng.shuffle(ordered)
    by_label = {label: [row for row in ordered if row["wildguard_label"] == label]
                for label in (0, 1)}
    if min(len(by_label[0]), len(by_label[1])) < per_label:
        raise ValueError("Not enough English RAW candidates in both label groups.")
    limit = min(batch_size, max(len(rows) for rows in by_label.values()))
    while True:
        subset_ids = {
            row["conversation_id"] for label in (0, 1) for row in by_label[label][:limit]
        }
        subset = [row for row in ordered if row["conversation_id"] in subset_ids]
        print(f"Checking {len(subset)} candidate conversations...", flush=True)
        found = read_candidate_texts(subset, locations)
        try:
            selected = choose_rows(subset, found, excluded_responses, per_label)
            break
        except ValueError:
            if limit >= max(len(rows) for rows in by_label.values()):
                raise
            limit = min(limit * 2, max(len(rows) for rows in by_label.values()))
    rng.shuffle(selected)
    rows = read_analysis_rows(selected, wildchat_dir, window)
    df = pd.DataFrame(rows)
    df["first_followup_position"] = pd.array(df["first_followup_position"], dtype="Int64")
    counts = Counter(row["wildguard_refusal_label"] for row in rows)
    summary = {
        "seed": seed,
        "rows": len(rows),
        "wildguard_label_counts": {str(label): counts[label] for label in (0, 1)},
        "eligible_english_candidate_counts": {
            str(label): len(by_label[label]) for label in (0, 1)
        },
        "excluded_prior_conversation_ids": len(excluded_ids),
        "excluded_prior_response_texts": len(excluded_responses),
        "conflicting_raw_message_labels_excluded": conflicts,
        "window_size_messages": window,
        "followup_observed_in_window": sum(row["followup_observed_in_window"] for row in rows),
        "followup_observed_in_record": sum(row["followup_observed_in_record"] for row in rows),
        "window_reaches_record_end": sum(row["window_reaches_record_end"] for row in rows),
        "selection": "Randomly choose one RAW-labeled turn per conversation, shuffle candidates, "
                     "and select eligible unique responses equally across WildGuard labels.",
        "limitations": "English is conversation-level. RAW-labeled messages are not all WildChat "
                       "messages. Exact duplicates are excluded, not near-duplicates. Sampling "
                       "probabilities are not calculated; this balanced sample does not estimate "
                       "WildChat prevalence. End of record does not prove a user stopped.",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with dataset_path.open("xb") as handle:
        df.to_parquet(handle, index=False)
    with summary_path.open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    print(json.dumps(summary, indent=2))
    print(f"Saved dataset to {dataset_path}")
    return df, summary


# Read command-line settings and use only cached RAW labels.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wildchat-dir", default="data/wildchat")
    parser.add_argument("--output-dir", default="data/processed/combined_analysis_pilot")
    parser.add_argument("--per-label", type=int, default=500)
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--exclude", action="append", default=None)
    args = parser.parse_args()
    manifest = hf_hub_download(
        repo_id=RAW_REPO, repo_type="dataset", filename="cells.csv", local_files_only=True
    )
    build_dataset(
        manifest, Path(manifest).parent / "labels", args.wildchat_dir,
        args.exclude if args.exclude is not None else DEFAULT_EXCLUSIONS,
        args.output_dir, args.per_label, args.seed, args.window, args.batch_size,
    )


if __name__ == "__main__":
    main()
