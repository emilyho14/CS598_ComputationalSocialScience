"""Compare follow-up models with and without the original user request."""

import argparse
import json
from pathlib import Path

import pandas as pd

if __package__:
    from .build_refusal_annotation_sample import normalized_text
    from .compare_context_windows import recover_followup_context
    from .compare_expanded_followups import load_new_development
    from .compare_local_models import compare_models
    from .run_exploratory_classifiers import load_followup_annotations
else:
    from build_refusal_annotation_sample import normalized_text
    from compare_context_windows import recover_followup_context
    from compare_expanded_followups import load_new_development
    from compare_local_models import compare_models
    from run_exploratory_classifiers import load_followup_annotations


# Use the same source-checked original rows and confirmed new refusals for both inputs.
def make_development(sample_dir, old_path, wildchat_dir):
    new = load_new_development(sample_dir)
    original = load_followup_annotations(old_path)
    recovered, exclusions = recover_followup_context(original, wildchat_dir)
    if set(original.conversation_id) & set(new.conversation_id):
        raise ValueError("New development conversations overlap the original annotations.")
    if set(original.followup_request.map(normalized_text)) & set(new.first_followup_text.map(normalized_text)):
        raise ValueError("New development texts overlap original follow-ups.")
    confirmed = new[new.human_refusal_label == "yes"].copy()
    old_rows = recovered[["conversation_id", "original_request", "followup_request", "human_label"]]
    new_rows = confirmed[["conversation_id", "original_request", "first_followup_text", "human_label"]].rename(
        columns={"first_followup_text": "followup_request"}
    )
    combined = pd.concat([old_rows, new_rows], ignore_index=True)
    missing_request = combined["original_request"].isna() | combined["original_request"].fillna("").str.strip().eq("")
    counts = {
        "original_annotations": len(original),
        "original_source_matched": len(recovered),
        "original_source_exclusions": exclusions,
        "new_development_annotations": len(new),
        "new_confirmed_refusals": len(confirmed),
        "excluded_missing_request": int(missing_request.sum()),
    }
    return combined.loc[~missing_request].reset_index(drop=True), counts


# Compare the same folds; do not use response or any later messages.
def run(sample_dir, old_path, wildchat_dir, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    rows, counts = make_development(sample_dir, old_path, wildchat_dir)
    groups = rows.followup_request.map(normalized_text)
    followup = "USER: " + rows.followup_request
    request_followup = "USER REQUEST: " + rows.original_request + "\nUSER FOLLOWUP: " + rows.followup_request
    immediate, immediate_oof = compare_models(rows, followup, rows.human_label, groups)
    with_request, request_oof = compare_models(rows, request_followup, rows.human_label, groups)
    if not immediate_oof["fold"].equals(request_oof["fold"]):
        raise ValueError("Comparison inputs did not use the same folds.")
    report = {
        "method": "Three-fold grouped development cross-validation, with identical rows "
                  "and folds for both inputs. Groups are exact normalized follow-up texts.",
        "source_counts": counts,
        "followup_only": immediate,
        "request_and_followup": with_request,
        "limitations": "Development results only, not independent evaluation. New examples "
                       "are human-confirmed refusals; older source-matched examples were "
                       "WildGuard-positive candidates and not independently confirmed here. "
                       "One original example has a blank request and is excluded from both "
                       "comparisons if present. Small samples and repeated model selection "
                       "can overfit. Near duplicates may cross folds. The test labels are not read.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-dir", default="data/processed/followup_annotation_round")
    parser.add_argument("--original", default="data/processed/ORIGINAL_followup_annotation_sample.csv")
    parser.add_argument("--wildchat-dir", default="data/wildchat")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    run(args.sample_dir, args.original, args.wildchat_dir, args.output)


if __name__ == "__main__":
    main()
