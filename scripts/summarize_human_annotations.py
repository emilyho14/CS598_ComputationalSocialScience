"""Summarize human-labeled development samples without using model predictions."""

import argparse
import json
from pathlib import Path

import pandas as pd

if __package__:
    from .compare_expanded_followups import load_new_development
    from .train_query_type_local import load_development
else:
    from compare_expanded_followups import load_new_development
    from train_query_type_local import load_development


# Count each pair of labels and retain the denominator for each table.
def cross_tab(rows, first, second):
    eligible = rows.dropna(subset=[first, second])
    counts = pd.crosstab(eligible[first], eligible[second])
    return {
        "eligible_rows": len(eligible),
        "excluded_missing_labels": len(rows) - len(eligible),
        "counts": {str(index): {str(column): int(counts.loc[index, column])
                               for column in counts.columns}
                   for index in counts.index},
    }


# Join only human labels from the same conversation, never classifier predictions.
def summarize(query, followup):
    if query["conversation_id"].duplicated().any() or followup["conversation_id"].duplicated().any():
        raise ValueError("Both human annotation samples must have unique conversation IDs.")
    matched = query[["conversation_id", "query_type"]].merge(
        followup[["conversation_id", "human_refusal_label", "human_label"]],
        on="conversation_id", how="inner", validate="one_to_one"
    )
    confirmed = matched[matched["human_refusal_label"] == "yes"]
    return {
        "query_development": {
            "rows": len(query), "query_type_counts": query["query_type"].value_counts().to_dict()
        },
        "followup_development": {
            "rows": len(followup),
            "refusal_counts": followup["human_refusal_label"].value_counts().to_dict(),
            "followup_counts": followup["human_label"].value_counts().to_dict(),
            "refusal_by_followup": cross_tab(followup, "human_refusal_label", "human_label"),
        },
        "matched_human_annotations": {
            "rows": len(matched),
            "query_only_conversations": len(query) - len(matched),
            "followup_only_conversations": len(followup) - len(matched),
            "query_by_refusal": cross_tab(matched, "query_type", "human_refusal_label"),
            "query_by_followup_all": cross_tab(matched, "query_type", "human_label"),
            "query_by_followup_confirmed_refusals": cross_tab(confirmed, "query_type", "human_label"),
        },
        "limitations": (
            "Counts describe development annotations, not population prevalence or causation. "
            "Query examples are balanced by WildGuard label; follow-up examples are sampled "
            "from WildGuard-positive candidates with observed follow-up. Overlap is a subset "
            "of these samples, not a representative or independent test. Small cells cannot "
            "support reliable associations. Refusal-type labels are not available in the "
            "follow-up development sheet and are not inferred."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", default="data/processed/query_type_development")
    parser.add_argument("--followups", default="data/processed/followup_annotation_round")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    query = load_development(args.queries)
    followup = load_new_development(args.followups)
    report = summarize(query, followup)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
