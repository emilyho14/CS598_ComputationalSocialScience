"""Compare follow-up models after the additional development labels are complete."""

import argparse
import json
from pathlib import Path

import pandas as pd

if __package__:
    from .build_refusal_annotation_sample import normalized_text
    from .compare_context_windows import recover_followup_context
    from .compare_local_models import compare_models
    from .run_exploratory_classifiers import FOLLOWUP_CLASSES, load_followup_annotations
else:
    from build_refusal_annotation_sample import normalized_text
    from compare_context_windows import recover_followup_context
    from compare_local_models import compare_models
    from run_exploratory_classifiers import FOLLOWUP_CLASSES, load_followup_annotations


# Load only development labels; keep the reserved test annotations untouched.
def load_new_development(sample_dir):
    root = Path(sample_dir)
    labels = pd.read_csv(root / "development_labels.csv", dtype=str, keep_default_na=False)
    texts = pd.read_parquet(root / "texts.parquet")
    key = pd.read_csv(root / "sampling_key.csv", dtype=str, keep_default_na=False)
    if not {"sample_id", "human_refusal_label", "human_label"}.issubset(labels.columns):
        raise ValueError("Development labels lack required columns.")
    if not {"sample_id", "first_followup_text"}.issubset(texts.columns):
        raise ValueError("Development text is missing columns.")
    if not {"sample_id", "split", "conversation_id"}.issubset(key.columns):
        raise ValueError("Sampling key is missing columns.")
    for frame in (labels, texts, key):
        if frame["sample_id"].isna().any() or frame["sample_id"].astype(str).str.strip().eq("").any() or frame["sample_id"].duplicated().any():
            raise ValueError("Sample IDs must be unique and nonempty.")
    dev_key = key[key["split"] == "development"].copy()
    if set(labels.sample_id) != set(dev_key.sample_id):
        raise ValueError("Development label IDs do not match development sampling key.")
    text_dev = texts[texts["sample_id"].isin(dev_key["sample_id"])]
    if set(text_dev.sample_id) != set(dev_key.sample_id):
        raise ValueError("Development text IDs do not match sampling key.")
    rows = labels.merge(text_dev, on="sample_id", validate="one_to_one").merge(
        dev_key[["sample_id", "conversation_id"]], on="sample_id", validate="one_to_one")
    if rows.empty or rows.conversation_id.str.strip().eq("").any() or rows.conversation_id.duplicated().any():
        raise ValueError("Development rows need unique conversation IDs.")
    if rows.first_followup_text.isna().any() or rows.first_followup_text.str.strip().eq("").any():
        raise ValueError("Development follow-up texts must be nonempty.")
    for column in ("human_refusal_label", "human_label"):
        rows[column] = rows[column].str.strip().str.lower()
    invalid_refusal = sorted(set(rows.human_refusal_label) - {"yes", "no", "unclear"})
    invalid_followup = sorted(set(rows.human_label) - set(FOLLOWUP_CLASSES))
    if invalid_refusal or invalid_followup:
        raise ValueError(f"Missing or invalid development labels: refusal={invalid_refusal}; "
                         f"follow-up={invalid_followup}")
    return rows


# Compare on verified original examples plus new human-confirmed refusals.
def run(sample_dir, old_path, wildchat_dir, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    new = load_new_development(sample_dir)
    original = load_followup_annotations(old_path)
    recovered, exclusions = recover_followup_context(original, wildchat_dir)
    if set(original.conversation_id) & set(new.conversation_id):
        raise ValueError("New development conversations overlap the original annotations.")
    if set(original.followup_request.map(normalized_text)) & set(new.first_followup_text.map(normalized_text)):
        raise ValueError("New development texts overlap original follow-ups.")
    confirmed = new[new.human_refusal_label == "yes"].copy()
    old_rows = recovered[["conversation_id", "followup_request", "human_label"]]
    new_rows = confirmed[["conversation_id", "first_followup_text", "human_label"]].rename(
        columns={"first_followup_text": "followup_request"})
    combined = pd.concat([old_rows, new_rows], ignore_index=True)
    report, _ = compare_models(combined, "USER: " + combined.followup_request,
                               combined.human_label, combined.followup_request.map(normalized_text))
    report["source_counts"] = {
        "original_rows": len(original), "original_source_matched": len(recovered),
        "original_exclusions": exclusions, "new_development_rows": len(new),
        "new_refusal_counts": new.human_refusal_label.value_counts().to_dict(),
        "new_confirmed_refusals_used": len(confirmed),
    }
    report["limitations"] = (
        "Development-only model selection, not independent evaluation. New rows include only "
        "human-confirmed refusals; earlier original rows were sampled as WildGuard-positive "
        "candidates and not independently confirmed as refusals here. Rare classes and near "
        "duplicates may affect results; test labels are not read."
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-dir", required=True)
    parser.add_argument("--original", default="data/processed/ORIGINAL_followup_annotation_sample.csv")
    parser.add_argument("--wildchat-dir", default="data/wildchat")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    run(args.sample_dir, args.original, args.wildchat_dir, args.output)


if __name__ == "__main__":
    main()
