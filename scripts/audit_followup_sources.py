"""Audit source-matching exclusions without changing human annotations."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

if __package__:
    from .build_refusal_annotation_sample import normalized_text
    from .compare_context_windows import format_messages
    from .run_exploratory_classifiers import load_followup_annotations
else:
    from build_refusal_annotation_sample import normalized_text
    from compare_context_windows import format_messages
    from run_exploratory_classifiers import load_followup_annotations


# Count matches rather than guessing which repeated response was annotated.
def audit_row(row, messages):
    format_messages(messages)
    annotated_request = normalized_text(row.original_request)
    annotated_response = normalized_text(row.refusal_response)
    annotated_followup = normalized_text(row.followup_request)
    candidates = []
    for i in range(1, len(messages)):
        if messages[i - 1]["role"] != "user" or messages[i]["role"] != "assistant":
            continue
        if normalized_text(messages[i]["content"]) != annotated_response:
            continue
        following = [message for message in messages[i + 1:]
                     if message["role"] == "user" and message["content"].strip()]
        request_matches = not annotated_request or normalized_text(messages[i - 1]["content"]) == annotated_request
        first_matches = bool(following) and normalized_text(following[0]["content"]) == annotated_followup
        later_matches = any(normalized_text(message["content"]) == annotated_followup for message in following[1:])
        prior_matches = bool(annotated_request) and any(
            message["role"] == "user" and normalized_text(message["content"]) == annotated_request
            for message in messages[:i - 1]
        )
        candidates.append((request_matches, first_matches, later_matches, prior_matches))
    exact = [entry for entry in candidates if entry[0] and entry[1]]
    if len(exact) == 1:
        status = "matched"
    elif len(exact) > 1:
        status = "ambiguous_source_matches"
    elif not candidates:
        status = "response_mismatch"
    elif not any(entry[0] for entry in candidates):
        status = "request_mismatch"
    else:
        status = "followup_mismatch"
    return {
        "status": status, "response_candidate_count": len(candidates),
        "exact_candidate_count": len(exact),
        "response_and_first_followup_match_ignoring_request": any(entry[1] for entry in candidates),
        "annotated_request_in_earlier_context": any(entry[3] for entry in candidates),
        "annotated_followup_is_later_user_message": any(entry[0] and entry[2] for entry in candidates),
        "annotated_request_blank": not bool(annotated_request),
    }


# Audit the first English source record and check additional records for exact matches.
def audit(annotations, wildchat_dir):
    files = sorted(Path(wildchat_dir).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No WildChat parquet files in {wildchat_dir}")
    ids = set(annotations["conversation_id"])
    locations = defaultdict(list)
    for path in files:
        parquet = pq.ParquetFile(path)
        offset = 0
        for batch in parquet.iter_batches(batch_size=10000, columns=["conversation_hash", "language"]):
            for index, (ident, language) in enumerate(zip(batch.column(0).to_pylist(),
                                                          batch.column(1).to_pylist())):
                if ident in ids and language == "English":
                    locations[ident].append((path, offset + index))
            offset += len(batch)
    by_file = defaultdict(list)
    results = {}
    for index, row in annotations.iterrows():
        if row["conversation_id"] not in locations:
            results[index] = {"status": "source_not_found"}
        else:
            for number, (path, position) in enumerate(locations[row["conversation_id"]]):
                by_file[path].append((position, index, number))
    additional = Counter()
    additional_matches = Counter()
    for path, wanted in sorted(by_file.items()):
        parquet = pq.ParquetFile(path)
        offset = 0
        for group in range(parquet.num_row_groups):
            end = offset + parquet.metadata.row_group(group).num_rows
            selected = [(position, index, number) for position, index, number in wanted
                        if offset <= position < end]
            if selected:
                records = parquet.read_row_group(
                    group, columns=["conversation_hash", "language", "conversation"]).to_pylist()
                for position, index, number in selected:
                    row = annotations.loc[index]
                    source = records[position - offset]
                    if source["conversation_hash"] != row["conversation_id"] or source["language"] != "English":
                        raise ValueError("WildChat source changed while auditing.")
                    details = audit_row(row, source["conversation"] or [])
                    if number == 0:
                        results[index] = details
                    else:
                        additional[index] += 1
                        additional_matches[index] += int(details["exact_candidate_count"] > 0)
            offset = end
    if len(results) != len(annotations):
        raise ValueError("Could not audit every annotated row.")
    rows = pd.DataFrame.from_dict(results, orient="index").sort_index()
    rows.insert(0, "conversation_id", annotations.loc[rows.index, "conversation_id"])
    rows["additional_english_source_records"] = [additional[index] for index in rows.index]
    rows["additional_records_with_exact_candidate"] = [additional_matches[index] for index in rows.index]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", default="data/processed/ORIGINAL_followup_annotation_sample.csv")
    parser.add_argument("--wildchat-dir", default="data/wildchat")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    output = Path(args.output_dir)
    csv_path = output / "source_audit.csv"
    json_path = output / "summary.json"
    if csv_path.exists() or json_path.exists():
        raise FileExistsError("Output exists; choose a new directory.")
    annotations = load_followup_annotations(args.annotations)
    rows = audit(annotations, args.wildchat_dir)
    excluded = rows[rows["status"] != "matched"]
    summary = {
        "annotation_rows": len(rows),
        "status_counts": dict(Counter(rows["status"])),
        "excluded_with_matching_response_and_first_followup_ignoring_request":
            int(excluded["response_and_first_followup_match_ignoring_request"].fillna(False).sum()),
        "excluded_with_annotated_request_in_earlier_context":
            int(excluded["annotated_request_in_earlier_context"].fillna(False).sum()),
        "excluded_with_annotated_followup_later":
            int(excluded["annotated_followup_is_later_user_message"].fillna(False).sum()),
        "excluded_with_exact_candidate_in_additional_source":
            int(excluded["additional_records_with_exact_candidate"].gt(0).sum()),
        "limitation": "First-source status matches the context comparison. Additional English "
                      "records are checked for exact candidates but are not automatically "
                      "accepted; duplicate content or multiple matches may remain. Flags are "
                      "diagnostic, not validated corrections. Human labels and source data "
                      "were not changed.",
    }
    output.mkdir(parents=True, exist_ok=True)
    with csv_path.open("x", encoding="utf-8", newline="") as handle:
        rows.to_csv(handle, index=False)
    with json_path.open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
