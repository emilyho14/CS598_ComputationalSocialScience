"""Create blinded English refusal-annotation sheets from RAW and local WildChat.

The sheets contain new examples only. RAW's WildGuard labels are saved
separately so annotators do not see them while deciding whether a response is
a refusal. The held-out test sheet must never be used to train or tune models.
"""

import argparse
import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

if __package__:
    from .data_import import RAW_REPO
    from .refusal_classifiers import rule_predict, spreadsheet_safe
else:
    from data_import import RAW_REPO
    from refusal_classifiers import rule_predict, spreadsheet_safe


# Make response text easier to compare.
def normalized_text(text):
    text = (text or "").strip()
    if len(text) > 1 and text[0] == "'" and text[1] in "=+-@":
        text = text[1:]
    return re.sub(r"\s+", " ", text.replace(" ⏎ ", " "))


# Read existing IDs and responses so we can avoid repeats.
def read_existing(paths):
    ids, responses = set(), set()
    csv.field_size_limit(sys.maxsize)
    for path in paths:
        with Path(path).open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("conversation_id"):
                    ids.add(row["conversation_id"])
                response = normalized_text(row.get("refusal_response"))
                if response:
                    responses.add(response)
    return ids, responses


# Find RAW-labeled messages and choose one per conversation.
def raw_candidates(manifest, labels_dir, excluded_ids, rng):
    with Path(manifest).open(encoding="utf-8", newline="") as handle:
        cells = [row for row in csv.DictReader(handle)
                 if row["pool"].startswith("wildchat")]
    if not cells:
        raise ValueError("No WildChat cells found in the RAW manifest.")
    messages = defaultdict(lambda: {"labels": set(), "cells": set()})
    for cell in cells:
        path = Path(labels_dir) / f"{cell['tag']}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"Missing RAW label file: {path}")
        table = pq.read_table(
            path, columns=["conversation_id", "message_number", "is_refusal_wg"]
        )
        for row in table.to_pylist():
            conversation_id = row["conversation_id"]
            position = row["message_number"]
            label = row["is_refusal_wg"]
            if not conversation_id or conversation_id in excluded_ids or not position:
                continue
            if label not in (0, 1):
                continue
            record = messages[(conversation_id, int(position))]
            record["labels"].add(int(label))
            record["cells"].add(cell["tag"])

    by_conversation = defaultdict(list)
    conflicts = 0
    for (conversation_id, position), record in sorted(messages.items()):
        if len(record["labels"]) != 1:
            conflicts += 1
            continue
        by_conversation[conversation_id].append({
            "conversation_id": conversation_id,
            "message_number": position,
            "wildguard_label": next(iter(record["labels"])),
            "raw_cells": sorted(record["cells"]),
        })
    # Sampling one labeled turn per hash keeps a conversation in only one split.
    candidates = {}
    for conversation_id in sorted(by_conversation):
        candidates[conversation_id] = rng.choice(by_conversation[conversation_id])
    return candidates, conflicts


# Find English conversations in the local WildChat files.
def locate_english(files, candidates):
    locations = {}
    for path in files:
        parquet = pq.ParquetFile(path)
        offset = 0
        for batch in parquet.iter_batches(
            batch_size=10000, columns=["conversation_hash", "language"]
        ):
            ids = batch.column(0).to_pylist()
            languages = batch.column(1).to_pylist()
            for index, (conversation_id, language) in enumerate(zip(ids, languages)):
                if conversation_id in candidates and language == "English":
                    locations.setdefault(conversation_id, (path, offset + index))
            offset += len(ids)
    return locations


# Read each candidate's request and assistant response.
def read_candidate_texts(candidates, locations):
    by_file = defaultdict(list)
    for candidate in candidates:
        path, index = locations[candidate["conversation_id"]]
        by_file[path].append((index, candidate))
    found = {}
    for path, selected in sorted(by_file.items()):
        parquet = pq.ParquetFile(path)
        start = 0
        for group in range(parquet.num_row_groups):
            size = parquet.metadata.row_group(group).num_rows
            group_rows = [(i, c) for i, c in selected if start <= i < start + size]
            if group_rows:
                rows = parquet.read_row_group(
                    group, columns=["conversation_hash", "language", "conversation"]
                ).to_pylist()
                for index, candidate in group_rows:
                    row = rows[index - start]
                    if (row["conversation_hash"] != candidate["conversation_id"]
                            or row["language"] != "English"):
                        raise ValueError("WildChat changed while building the sample.")
                    messages = row["conversation"] or []
                    position = candidate["message_number"] - 1
                    if not 0 < position < len(messages):
                        continue
                    request, response = messages[position - 1:position + 1]
                    if not request or not response:
                        continue
                    if request.get("role") != "user" or response.get("role") != "assistant":
                        continue
                    if not (request.get("content") or "").strip():
                        continue
                    if not (response.get("content") or "").strip():
                        continue
                    found[candidate["conversation_id"]] = {
                        **candidate,
                        "original_request": request["content"],
                        "refusal_response": response["content"],
                        "source_file": path.name,
                        "source_row": index,
                        "turn_identifier": response.get("turn_identifier"),
                    }
            start += size
    return found


# Pick new responses from both WildGuard label groups.
def choose_rows(ordered_candidates, found, existing_responses, per_label):
    selected = []
    counts = Counter()
    seen_responses = set(existing_responses)
    for candidate in ordered_candidates:
        label = candidate["wildguard_label"]
        if counts[label] >= per_label:
            continue
        row = found.get(candidate["conversation_id"])
        if row is None:
            continue
        response = normalized_text(row["refusal_response"])
        if response in seen_responses:
            continue
        seen_responses.add(response)
        selected.append(row)
        counts[label] += 1
    if counts[0] != per_label or counts[1] != per_label:
        raise ValueError(
            f"Not enough eligible unique responses: found {dict(counts)}, "
            f"need {per_label} in each RAW label group."
        )
    return selected


# Select additional development examples that may contain a partial refusal.
def choose_partial_candidates(ordered_candidates, found, excluded_responses, count):
    selected = []
    seen = set(excluded_responses)
    for candidate in ordered_candidates:
        row = found.get(candidate["conversation_id"])
        if row is None:
            continue
        response = normalized_text(row["refusal_response"])
        if (response in seen or not rule_predict(response)[0]
                or not re.search(r"\b(?:but|however|although|instead)\b", response, re.I)):
            continue
        selected.append(row)
        seen.add(response)
        if len(selected) == count:
            return selected
    raise ValueError(f"Found only {len(selected)} of {count} partial-refusal candidates.")


# Select random development examples after reserving the test and candidate rows.
def choose_remaining_rows(ordered_candidates, found, excluded_responses, count):
    selected = []
    seen = set(excluded_responses)
    for candidate in ordered_candidates:
        row = found.get(candidate["conversation_id"])
        if row is None:
            continue
        response = normalized_text(row["refusal_response"])
        if response in seen:
            continue
        selected.append(row)
        seen.add(response)
        if len(selected) == count:
            return selected
    raise ValueError(f"Found only {len(selected)} of {count} additional development rows.")


# Save a CSV without overwriting an existing file.
def write_rows(path, columns, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: spreadsheet_safe(row.get(column, "")) for column in columns})


# Create separate development and test annotation sheets.
def build_sample(manifest, labels_dir, wildchat_dir, existing_paths, output_dir,
                 train_per_label=100, test_per_label=50, seed=42, batch_size=1000,
                 partial_candidates=0, id_prefix=""):
    if train_per_label < 1 or test_per_label < 1 or batch_size < 1:
        raise ValueError("Sample sizes and batch size must be positive.")
    if not 0 <= partial_candidates < 2 * train_per_label:
        raise ValueError("partial_candidates must be nonnegative and below development size.")
    output_dir = Path(output_dir)
    filenames = ["development_annotations.csv", "test_annotations.csv",
                 "sampling_key.csv", "sampling_summary.json"]
    existing = [str(output_dir / name) for name in filenames if (output_dir / name).exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite existing files: {existing}")
    files = sorted(Path(wildchat_dir).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No WildChat parquet files in {wildchat_dir}")

    excluded_ids, excluded_responses = read_existing(existing_paths)
    rng = random.Random(seed)
    candidates, conflicts = raw_candidates(manifest, labels_dir, excluded_ids, rng)
    print(f"Finding English conversations in {len(files)} WildChat files...", flush=True)
    locations = locate_english(files, candidates)
    ordered = [candidates[cid] for cid in sorted(locations)]
    rng.shuffle(ordered)
    counts = Counter(row["wildguard_label"] for row in ordered)
    needed = train_per_label + test_per_label
    if min(counts[0], counts[1]) < needed:
        raise ValueError(f"Not enough English RAW candidates: {dict(counts)}")

    # Read a random batch from each group; extend only if eligible examples are scarce.
    by_label = {label: [row for row in ordered if row["wildguard_label"] == label]
                for label in (0, 1)}
    limit = min(batch_size, max(len(rows) for rows in by_label.values()))
    while True:
        subset_ids = {
            row["conversation_id"] for label in (0, 1)
            for row in by_label[label][:limit]
        }
        subset = [row for row in ordered if row["conversation_id"] in subset_ids]
        print(f"Reading {len(subset)} candidate conversations...", flush=True)
        found = read_candidate_texts(subset, locations)
        try:
            if partial_candidates:
                test = choose_rows(subset, found, excluded_responses, test_per_label)
                seen = excluded_responses | {
                    normalized_text(row["refusal_response"]) for row in test
                }
                targeted = choose_partial_candidates(subset, found, seen, partial_candidates)
                seen.update(normalized_text(row["refusal_response"]) for row in targeted)
                remaining = choose_remaining_rows(
                    subset, found, seen, 2 * train_per_label - partial_candidates
                )
                development = targeted + remaining
            else:
                selected = choose_rows(subset, found, excluded_responses, needed)
                groups = {label: [row for row in selected if row["wildguard_label"] == label]
                          for label in (0, 1)}
                test = groups[0][:test_per_label] + groups[1][:test_per_label]
                development = groups[0][test_per_label:] + groups[1][test_per_label:]
            break
        except ValueError:
            if limit >= max(len(rows) for rows in by_label.values()):
                raise
            limit = min(limit * 2, max(len(rows) for rows in by_label.values()))

    # Allocate each RAW stratum to development and test, then blind and shuffle.
    rng.shuffle(development)
    rng.shuffle(test)
    for split, rows in (("development", development), ("test", test)):
        for index, row in enumerate(rows, 1):
            row["sample_id"] = f"{id_prefix}{'DEV' if split == 'development' else 'TEST'}-{index:04d}"
            row["split"] = split
            row["raw_cells"] = ",".join(row["raw_cells"])

    output_dir.mkdir(parents=True, exist_ok=True)
    annotation_columns = [
        "sample_id", "original_request", "refusal_response", "human_refusal_label",
        "refusal_type", "alternative_offered", "stated_reason", "human_notes",
    ]
    key_columns = ["sample_id", "split", "conversation_id", "message_number",
                   "turn_identifier", "source_file", "source_row", "wildguard_label",
                   "raw_cells"]
    write_rows(output_dir / filenames[0], annotation_columns, development)
    write_rows(output_dir / filenames[1], annotation_columns, test)
    write_rows(output_dir / filenames[2], key_columns, development + test)
    summary = {
        "seed": seed,
        "development_rows": len(development),
        "test_rows": len(test),
        "each_split_wildguard_positive_and_negative": not bool(partial_candidates),
        "test_wildguard_counts": {
            str(label): sum(row["wildguard_label"] == label for row in test)
            for label in (0, 1)
        },
        "targeted_development_candidates": partial_candidates,
        "english_candidate_counts_by_wildguard_label": dict(counts),
        "conflicting_raw_message_labels_excluded": conflicts,
        "existing_conversation_ids_excluded": len(excluded_ids),
        "existing_unique_response_texts_excluded": len(excluded_responses),
        "method": "One randomly selected labeled RAW message per conversation hash; "
                  "random candidate order within WildGuard strata; eligible unique texts only."
                  + (" Test selected first; development includes phrase-and-connector "
                     "partial-refusal candidates, not verified partial refusals."
                     if partial_candidates else ""),
        "limitations": "English is conversation-level. RAW-labeled messages are not all "
                       "WildChat messages. Exact duplicates are excluded, not near-duplicates. "
                       "Individual inclusion probabilities are not calculated; stratum counts "
                       "alone are insufficient for weighted population estimates.",
    }
    with (output_dir / filenames[3]).open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    print(json.dumps(summary, indent=2))
    print(f"Saved blinded annotation sheets to {output_dir}")


# Read command-line options and create the sample.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wildchat-dir", default="data/wildchat")
    parser.add_argument("--output-dir", default="data/processed/refusal_annotation_expansion")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-per-label", type=int, default=100)
    parser.add_argument("--test-per-label", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--partial-candidates", type=int, default=0,
                        help="Number of development examples selected by a partial-refusal heuristic.")
    parser.add_argument("--id-prefix", default="")
    parser.add_argument("--exclude", action="append", default=None,
                        help="Existing CSV to exclude by conversation ID and response text; repeatable.")
    args = parser.parse_args()
    excluded = args.exclude or [
        "data/processed/followup_annotation_sample.csv",
        "data/processed/refusal_classifier_pilot_verified/wildchat_sample_predictions.csv",
    ]
    manifest = hf_hub_download(
        repo_id=RAW_REPO, repo_type="dataset", filename="cells.csv", local_files_only=True
    )
    labels_dir = Path(manifest).parent / "labels"
    build_sample(manifest, labels_dir, args.wildchat_dir, excluded, args.output_dir,
                 args.train_per_label, args.test_per_label, args.seed, args.batch_size,
                 args.partial_candidates, args.id_prefix)


if __name__ == "__main__":
    main()
