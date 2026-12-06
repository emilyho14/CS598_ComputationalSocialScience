"""Prepare and display source mismatches for manual follow-up review."""

import argparse
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

if __package__:
    from .build_refusal_annotation_sample import locate_english, normalized_text
    from .run_exploratory_classifiers import load_followup_annotations
else:
    from build_refusal_annotation_sample import locate_english, normalized_text
    from run_exploratory_classifiers import load_followup_annotations


# Keep original annotations and audit files unchanged.
def prepare(audit_path, output_dir):
    audit = pd.read_csv(audit_path, dtype=str, keep_default_na=False)
    if not {"conversation_id", "status"}.issubset(audit.columns) or audit["conversation_id"].duplicated().any():
        raise ValueError("Audit must have unique conversation IDs and statuses.")
    excluded = audit[audit["status"] != "matched"].reset_index(drop=True)
    if excluded.empty:
        raise ValueError("The audit has no excluded rows.")
    excluded.insert(0, "review_id", [f"REVIEW-{i:04d}" for i in range(1, len(excluded) + 1)])
    output = Path(output_dir)
    paths = [output / "review_labels.csv", output / "review_key.csv"]
    if any(path.exists() for path in paths):
        raise FileExistsError("Output exists; choose a new directory.")
    labels = excluded[["review_id", "status"]].copy()
    labels["decision"] = ""
    labels["notes"] = ""
    output.mkdir(parents=True, exist_ok=True)
    for path, frame in ((paths[0], labels), (paths[1], excluded)):
        with path.open("x", encoding="utf-8-sig", newline="") as handle:
            frame.to_csv(handle, index=False)
    print(f"Prepared {len(labels)} review cases. Original annotations remain unchanged.")
    return labels


# Display the annotated texts and candidate source positions for a single review ID.
def show(output_dir, review_id, annotations_path, wildchat_dir):
    key = pd.read_csv(Path(output_dir) / "review_key.csv", dtype=str, keep_default_na=False)
    match = key[key["review_id"] == review_id]
    if len(match) != 1:
        raise ValueError(f"Expected one review ID; found {len(match)}.")
    ident = match.iloc[0]["conversation_id"]
    annotations = load_followup_annotations(annotations_path)
    row = annotations[annotations["conversation_id"] == ident]
    if len(row) != 1:
        raise ValueError("Review case does not match exactly one annotation.")
    row = row.iloc[0]
    files = sorted(Path(wildchat_dir).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No WildChat parquet files in {wildchat_dir}")
    locations = locate_english(files, {ident})
    if ident not in locations:
        raise ValueError("No matching English source found for review case.")
    path, position = locations[ident]
    source = pq.ParquetFile(path)
    offset = 0
    messages = None
    for group in range(source.num_row_groups):
        end = offset + source.metadata.row_group(group).num_rows
        if offset <= position < end:
            record = source.read_row_group(group, columns=["conversation_hash", "conversation"]).to_pylist()[position - offset]
            if record["conversation_hash"] != ident:
                raise ValueError("Source conversation ID changed.")
            messages = record["conversation"]
            break
        offset = end
    if messages is None:
        raise ValueError("Source row not found.")
    print(f"Review: {review_id}; status: {match.iloc[0]['status']}; human follow-up label: {row['human_label']}")
    for title, column in (("ANNOTATED REQUEST", "original_request"),
                          ("ANNOTATED RESPONSE", "refusal_response"),
                          ("ANNOTATED FOLLOW-UP", "followup_request")):
        print(f"\n{title}:\n{row[column]}")
    count = 0
    for i, message in enumerate(messages):
        if message["role"] == "assistant" and normalized_text(message["content"]) == normalized_text(row["refusal_response"]):
            count += 1
            print(f"\nSOURCE RESPONSE CANDIDATE AT MESSAGE {i + 1}:")
            for j in range(max(0, i - 1), min(len(messages), i + 4)):
                print(f"\nMESSAGE {j + 1} ({messages[j]['role']}):\n{messages[j]['content']}")
    if not count:
        print("\nNo exact response candidate in the first located English source.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", default="data/processed/followup_source_audit_all_records/source_audit.csv")
    parser.add_argument("--annotations", default="data/processed/ORIGINAL_followup_annotation_sample.csv")
    parser.add_argument("--wildchat-dir", default="data/wildchat")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--show")
    args = parser.parse_args()
    if args.show:
        show(args.output_dir, args.show, args.annotations, args.wildchat_dir)
    else:
        prepare(args.audit, args.output_dir)


if __name__ == "__main__":
    main()
