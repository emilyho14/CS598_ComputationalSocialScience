"""Compare local follow-up models with development-only cross-validation."""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

if __package__:
    from .build_refusal_annotation_sample import normalized_text
    from .run_exploratory_classifiers import (
        FOLLOWUP_CLASSES, followup_text, load_followup_annotations, make_followup_model,
    )
    from .train_refusal_models import score_model
else:
    from build_refusal_annotation_sample import normalized_text
    from run_exploratory_classifiers import (
        FOLLOWUP_CLASSES, followup_text, load_followup_annotations, make_followup_model,
    )
    from train_refusal_models import score_model


# Compare the same folds without fitting vocabulary on validation examples.
def compare_inputs(df):
    labels = df["human_label"]
    groups = df["followup_request"].map(normalized_text)
    if any((labels == label).sum() < 3 for label in FOLLOWUP_CLASSES):
        raise ValueError("Each follow-up class needs at least three examples.")
    inputs = {
        "followup_only": df["followup_request"],
        "request_and_followup": (
            "USER REQUEST: " + df["original_request"]
            + "\nUSER FOLLOWUP: " + df["followup_request"]
        ),
        "request_response_followup": followup_text(
            df["original_request"], df["refusal_response"], df["followup_request"]
        ),
    }
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    splits = list(splitter.split(df, labels, groups))
    for train, validation in splits:
        if set(labels.iloc[train]) != set(FOLLOWUP_CLASSES):
            raise ValueError("A training fold lacks a follow-up class.")
        if set(groups.iloc[train]) & set(groups.iloc[validation]):
            raise ValueError("Duplicate follow-up texts overlap across folds.")
    results = {}
    for name, texts in inputs.items():
        predictions = pd.Series(index=df.index, dtype="object")
        for train, validation in splits:
            model = make_followup_model()
            model.fit(texts.iloc[train], labels.iloc[train])
            predictions.iloc[validation] = model.predict(texts.iloc[validation])
        if predictions.isna().any():
            raise ValueError("Some rows did not receive a validation prediction.")
        results[name] = score_model(labels.tolist(), predictions.tolist(), FOLLOWUP_CLASSES)
    return {
        "method": "Three-fold stratified group cross-validation, with identical folds "
                  "and exact normalized follow-up texts grouped.",
        "class_counts": {label: int(labels.eq(label).sum()) for label in FOLLOWUP_CLASSES},
        "majority_baseline_accuracy": float(labels.value_counts().max() / len(labels)),
        "results": results,
        "limitations": "Development comparisons only; not an independent test. Small, "
                       "WildGuard-positive sample with observed follow-up. Near duplicates "
                       "and shared templates may remain. Do not treat predictions as facts.",
    }


# Write a new report without overwriting existing results.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", default="data/processed/ORIGINAL_followup_annotation_sample.csv")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    report = compare_inputs(load_followup_annotations(args.annotations))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
