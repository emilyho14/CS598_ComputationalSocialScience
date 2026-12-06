"""Train local exploratory classifiers and add predictions to the pilot dataset."""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline

if __package__:
    from .build_refusal_annotation_sample import normalized_text
    from .compare_refusal_context import add_conversation_context, make_experiment_model
    from .refusal_classifiers import rule_predict
    from .train_refusal_models import load_annotations, score_model
else:
    from build_refusal_annotation_sample import normalized_text
    from compare_refusal_context import add_conversation_context, make_experiment_model
    from refusal_classifiers import rule_predict
    from train_refusal_models import load_annotations, score_model


FOLLOWUP_CLASSES = ["clarification", "new_request", "retry", "unclear"]


# Keep the original request, assistant response, and user follow-up together.
def followup_text(requests, responses, followups):
    return (
        "USER REQUEST: " + requests + "\nASSISTANT RESPONSE: " + responses
        + "\nUSER FOLLOWUP: " + followups
    )


# Validate follow-up annotations without reading the refusal test set.
def load_followup_annotations(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    required = {"conversation_id", "original_request", "refusal_response",
                "followup_request", "human_label"}
    if not required.issubset(df.columns):
        raise ValueError(f"{path} lacks required follow-up annotation columns.")
    if df.empty or df["conversation_id"].str.strip().eq("").any():
        raise ValueError("Follow-up annotations need nonempty conversation IDs.")
    if df["conversation_id"].duplicated().any():
        raise ValueError("Follow-up annotations contain duplicate conversation IDs.")
    for column in ("refusal_response", "followup_request"):
        if df[column].str.strip().eq("").any():
            raise ValueError(f"Follow-up annotations contain blank {column}.")
    df["human_label"] = df["human_label"].str.strip().str.lower()
    invalid = sorted(set(df["human_label"]) - set(FOLLOWUP_CLASSES))
    if invalid:
        raise ValueError(f"Unrecognized follow-up labels: {invalid}")
    return df


# Create a small classifier that learns from the three available messages.
def make_followup_model():
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), max_features=30000, sublinear_tf=True),
        LogisticRegression(solver="liblinear", class_weight="balanced",
                           max_iter=1000, random_state=42),
    )


# Evaluate without placing identical follow-up text in different folds.
def evaluate_followups(df):
    texts = followup_text(df["original_request"], df["refusal_response"], df["followup_request"])
    groups = df["followup_request"].map(normalized_text)
    if any((df["human_label"] == label).sum() < 3 for label in FOLLOWUP_CLASSES):
        raise ValueError("Each follow-up class needs at least three examples.")
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    predicted = pd.Series(index=df.index, dtype="object")
    folds = []
    for train_index, validation_index in splitter.split(texts, df["human_label"], groups):
        train, validation = df.iloc[train_index], df.iloc[validation_index]
        if set(train["human_label"]) != set(FOLLOWUP_CLASSES):
            raise ValueError("A follow-up training fold lacks a class.")
        if set(groups.iloc[train_index]) & set(groups.iloc[validation_index]):
            raise ValueError("Duplicate follow-up texts overlap across folds.")
        model = make_followup_model()
        model.fit(texts.iloc[train_index], train["human_label"])
        predicted.iloc[validation_index] = model.predict(texts.iloc[validation_index])
        folds.append({
            "train_rows": len(train), "validation_rows": len(validation),
            "validation_class_counts": {
                label: int(validation["human_label"].eq(label).sum())
                for label in FOLLOWUP_CLASSES
            },
        })
    if predicted.isna().any():
        raise ValueError("Some follow-up annotations did not receive a validation prediction.")
    return {
        "method": "Three-fold stratified group cross-validation; exact normalized follow-ups grouped.",
        "class_counts": {label: int(df["human_label"].eq(label).sum()) for label in FOLLOWUP_CLASSES},
        "folds": folds,
        "metrics": score_model(df["human_label"].tolist(), predicted.tolist(), FOLLOWUP_CLASSES),
        "limitations": "Small annotated follow-up sample; near duplicates and shared templates may "
                       "remain. The original source was selected from WildGuard-positive candidates "
                       "with observed follow-ups. This is development-only, not independent evaluation.",
    }


# Train using source-verified development rows only and predict the separate pilot.
def run(dataset_path, dev_paths, key_paths, followup_path, wildchat_dir, output_dir):
    if len(dev_paths) != len(key_paths) or not dev_paths:
        raise ValueError("Provide one sampling key for each development file.")
    output_dir = Path(output_dir)
    outputs = [output_dir / name for name in (
        "pilot_predictions.parquet", "followup_development_evaluation.json",
        "prediction_summary.json",
    )]
    if any(path.exists() for path in outputs):
        raise FileExistsError("Output already exists; choose a new output directory.")
    parts = []
    exclusions = []
    for dev, key in zip(dev_paths, key_paths):
        verified = add_conversation_context(
            load_annotations(dev), key, wildchat_dir, exclude_mismatched=True
        )
        exclusions += verified.attrs.get("excluded_truncated_sample_ids", [])
        exclusions += verified.attrs.get("excluded_mismatched_sample_ids", [])
        parts.append(verified)
    development = pd.concat(parts, ignore_index=True)
    if development["sample_id"].duplicated().any() or development["conversation_id"].duplicated().any():
        raise ValueError("Development annotations overlap.")
    pending = development["human_notes"].str.contains(
        "full-context review still needed", case=False, regex=False
    )
    pending_ids = development.loc[pending, "sample_id"].tolist()
    development = development[~pending].copy()
    development = development[development["human_refusal_label"].isin(["yes", "no"])].copy()
    if development["human_refusal_label"].nunique() != 2:
        raise ValueError("Both refusal labels are required for training.")
    followup = load_followup_annotations(followup_path)
    df = pd.read_parquet(dataset_path)
    required = {"conversation_id", "assistant_response", "original_request",
                "first_followup_text", "followup_observed_in_record"}
    if not required.issubset(df.columns) or df.empty or df["conversation_id"].duplicated().any():
        raise ValueError("Pilot input has missing columns, no rows, or duplicate IDs.")
    if set(df["conversation_id"]) & (set(development["conversation_id"]) | set(followup["conversation_id"])):
        raise ValueError("Pilot conversations overlap training annotations.")
    if df["assistant_response"].isna().any() or df["assistant_response"].str.strip().eq("").any():
        raise ValueError("Pilot has missing assistant responses.")
    observed = df["followup_observed_in_record"]
    if observed.isna().any() or not observed.isin([True, False]).all():
        raise ValueError("Invalid follow-up observation flags.")
    if df.loc[observed, "first_followup_text"].isna().any():
        raise ValueError("An observed follow-up is missing its text.")

    evaluation = evaluate_followups(followup)
    refusal_model = make_experiment_model(with_linguistics=True)
    refusal_model.fit(development["refusal_response"], development["human_refusal_label"])
    followup_model = make_followup_model()
    training_text = followup_text(
        followup["original_request"], followup["refusal_response"], followup["followup_request"]
    )
    followup_model.fit(training_text, followup["human_label"])
    df["phrase_rule_refusal_prediction"] = df["assistant_response"].map(
        lambda text: "yes" if rule_predict(text)[0] else "no"
    )
    df["refusal_model_prediction"] = refusal_model.predict(df["assistant_response"])
    df["followup_model_prediction"] = pd.Series(None, index=df.index, dtype="object")
    prediction_text = followup_text(
        df.loc[observed, "original_request"], df.loc[observed, "assistant_response"],
        df.loc[observed, "first_followup_text"],
    )
    if observed.any():
        df.loc[observed, "followup_model_prediction"] = followup_model.predict(prediction_text)
    table = pd.crosstab(
        df.loc[observed, "refusal_model_prediction"],
        df.loc[observed, "followup_model_prediction"],
    ).reindex(index=["no", "yes"], columns=FOLLOWUP_CLASSES, fill_value=0)
    majority_accuracy = max(evaluation["class_counts"].values()) / len(followup)
    warnings = []
    if evaluation["metrics"]["accuracy"] <= majority_accuracy + 0.05:
        warnings.append(
            "Follow-up cross-validation accuracy is within five percentage points "
            "of always predicting the most frequent training label."
        )
    if observed.any():
        dominant_share = (
            df.loc[observed, "followup_model_prediction"].value_counts().max() / observed.sum()
        )
        if dominant_share >= 0.9:
            warnings.append(
                "At least 90% of pilot follow-ups received one predicted category; "
                "the follow-up cross-tab is not reliable for substantive conclusions."
            )
    summary = {
        "dataset_file": str(dataset_path),
        "refusal_development_files": [str(path) for path in dev_paths],
        "refusal_training_rows": len(development),
        "refusal_training_class_counts": development["human_refusal_label"].value_counts().to_dict(),
        "source_mismatch_excluded_ids": exclusions,
        "pending_review_excluded_ids": pending_ids,
        "followup_training_file": str(followup_path),
        "followup_training_rows": len(followup),
        "followup_majority_class_baseline_accuracy": majority_accuracy,
        "quality_warnings": warnings,
        "pilot_rows": len(df),
        "phrase_rule_predictions": df["phrase_rule_refusal_prediction"].value_counts().to_dict(),
        "refusal_model_predictions": df["refusal_model_prediction"].value_counts().to_dict(),
        "observed_followup_rows": int(observed.sum()),
        "followup_model_predictions": df.loc[observed, "followup_model_prediction"].value_counts().to_dict(),
        "exploratory_predicted_refusal_by_followup": {
            index: {column: int(table.loc[index, column]) for column in FOLLOWUP_CLASSES}
            for index in ("no", "yes")
        },
        "limitations": "Predictions are exploratory, not validated ground truth. The follow-up "
                       "classifier is evaluated only on development folds. The refusal model has "
                       "not been independently evaluated on a fresh test. The pilot is balanced "
                       "by WildGuard, not representative of WildChat. Rows without observed "
                       "follow-ups are excluded from the cross-tab. No causal inference.",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with outputs[0].open("xb") as handle:
        df.to_parquet(handle, index=False)
    for path, data in zip(outputs[1:], [evaluation, summary]):
        with path.open("x", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2)
            handle.write("\n")
    print(json.dumps(summary, indent=2))
    print(f"Saved exploratory outputs to {output_dir}")
    return df, evaluation, summary


# Run the local analysis with separate development and output files.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="data/processed/combined_analysis_pilot/combined_analysis.parquet")
    parser.add_argument("--development", action="append", required=True)
    parser.add_argument("--key", action="append", required=True)
    parser.add_argument("--followups", default="data/processed/ORIGINAL_followup_annotation_sample.csv")
    parser.add_argument("--wildchat-dir", default="data/wildchat")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    run(args.dataset, args.development, args.key, args.followups, args.wildchat_dir, args.output_dir)


if __name__ == "__main__":
    main()
