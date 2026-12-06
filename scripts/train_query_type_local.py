"""Train a local query-type pilot after development annotations are complete."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline

if __package__:
    from .build_refusal_annotation_sample import normalized_text
    from .query_type_labels import QUERY_TYPES
    from .train_refusal_models import score_model
else:
    from build_refusal_annotation_sample import normalized_text
    from query_type_labels import QUERY_TYPES
    from train_refusal_models import score_model


# Fit word features and a local classifier without external model calls.
def make_model():
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), max_features=30000, sublinear_tf=True),
        LogisticRegression(solver="liblinear", class_weight="balanced",
                           max_iter=1000, random_state=42),
    )


# Validate all labels and keep each request tied to its source conversation.
def load_development(sample_dir):
    sample_dir = Path(sample_dir)
    texts = pd.read_parquet(sample_dir / "query_texts.parquet")
    labels = pd.read_csv(sample_dir / "query_labels.csv", dtype=str, keep_default_na=False)
    key = pd.read_csv(sample_dir / "sampling_key.csv", dtype=str, keep_default_na=False)
    for frame, fields in [
        (texts, {"sample_id", "query_text"}),
        (labels, {"sample_id", "query_type"}),
        (key, {"sample_id", "conversation_id"}),
    ]:
        if not fields.issubset(frame.columns):
            raise ValueError("Query development files have missing columns.")
        ids = frame["sample_id"]
        if ids.isna().any() or ids.astype(str).str.strip().eq("").any() or ids.duplicated().any():
            raise ValueError("Query development sample IDs must be unique and nonempty.")
    if not (set(texts.sample_id) == set(labels.sample_id) == set(key.sample_id)):
        raise ValueError("Query development files have different sample IDs.")
    df = texts.merge(labels, on="sample_id", validate="one_to_one").merge(
        key[["sample_id", "conversation_id"]], on="sample_id", validate="one_to_one"
    )
    df["query_type"] = df["query_type"].str.strip().str.lower()
    if df.empty or df["query_text"].isna().any() or df["query_text"].str.strip().eq("").any():
        raise ValueError("Query development texts must be nonempty.")
    if df["conversation_id"].str.strip().eq("").any() or df["conversation_id"].duplicated().any():
        raise ValueError("Query development conversation IDs must be unique and nonempty.")
    invalid = sorted(set(df["query_type"]) - set(QUERY_TYPES))
    if invalid:
        raise ValueError(f"Missing or invalid query type labels: {invalid}")
    return df


# Report development-only grouped cross-validation, not a held-out test.
def evaluate_development(df):
    groups = df["query_text"].map(normalized_text)
    classes = sorted(df["query_type"].unique())
    if len(classes) < 2:
        raise ValueError("At least two annotated query types are required.")
    if groups.nunique() < 3:
        raise ValueError("At least three distinct request text groups are required.")
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    predictions = pd.Series(index=df.index, dtype="object")
    baseline_predictions = pd.Series(index=df.index, dtype="object")
    folds = []
    for fold_number, (train, validation) in enumerate(
        splitter.split(df, df["query_type"], groups), start=1
    ):
        train_labels = df["query_type"].iloc[train]
        if train_labels.nunique() < 2:
            raise ValueError(f"Query training fold {fold_number} needs at least two classes.")
        if set(groups.iloc[train]) & set(groups.iloc[validation]):
            raise ValueError("Query text groups overlap across folds.")
        model = make_model()
        model.fit(df["query_text"].iloc[train], train_labels)
        predictions.iloc[validation] = model.predict(df["query_text"].iloc[validation])
        baseline_label = sorted(train_labels.value_counts().items(), key=lambda item: (-item[1], item[0]))[0][0]
        baseline_predictions.iloc[validation] = baseline_label
        missing = sorted(set(classes) - set(train_labels))
        folds.append({
            "fold": fold_number,
            "training_rows": len(train),
            "validation_rows": len(validation),
            "classes_missing_from_training": missing,
            "validation_counts_for_missing_classes": {
                label: int(df["query_type"].iloc[validation].eq(label).sum())
                for label in missing
            },
            "majority_training_class": baseline_label,
        })
    if predictions.isna().any():
        raise ValueError("Some query rows lack validation predictions.")
    return {
        "method": "Three-fold grouped development cross-validation, request text only.",
        "class_counts": df["query_type"].value_counts().to_dict(),
        "distinct_text_groups_per_class": {
            label: int(groups[df["query_type"] == label].nunique()) for label in classes
        },
        "folds": folds,
        "overall_majority_class_accuracy": float(df["query_type"].value_counts().max() / len(df)),
        "cross_validated_majority_baseline": score_model(
            df["query_type"].tolist(), baseline_predictions.tolist(), classes
        ),
        "metrics": score_model(df["query_type"].tolist(), predictions.tolist(), classes),
        "limitations": "Not independent evaluation. A class missing from a training fold "
                       "cannot be predicted in that fold; rare-class metrics are highly "
                       "unstable. Classes absent from annotations cannot be predicted. "
                       "Near-duplicate text may still cross folds. Zero precision or recall "
                       "is reported as 0 when its denominator is zero.",
    }


# Predict only conversations not used as query training examples.
def run(sample_dir, dataset_path, output_dir):
    output_dir = Path(output_dir)
    outputs = [output_dir / "query_predictions.parquet", output_dir / "development_evaluation.json",
               output_dir / "query_type_model.joblib"]
    if any(path.exists() for path in outputs):
        raise FileExistsError("Output exists; choose a new directory.")
    development = load_development(sample_dir)
    evaluation = evaluate_development(development)
    pilot = pd.read_parquet(dataset_path)
    if not {"conversation_id", "original_request"}.issubset(pilot.columns):
        raise ValueError("Pilot input lacks conversation ID or request.")
    if (pilot["conversation_id"].isna().any()
            or pilot["conversation_id"].astype(str).str.strip().eq("").any()
            or pilot["conversation_id"].duplicated().any()):
        raise ValueError("Pilot conversation IDs must be unique and nonempty.")
    if pilot["original_request"].isna().any() or pilot["original_request"].str.strip().eq("").any():
        raise ValueError("Pilot requests must be nonempty.")
    train_ids = set(development["conversation_id"])
    train_texts = set(development["query_text"].map(normalized_text))
    eligible = pilot[
        ~pilot["conversation_id"].isin(train_ids)
        & ~pilot["original_request"].map(normalized_text).isin(train_texts)
    ].copy()
    if eligible.empty:
        raise ValueError("No eligible pilot requests remain after excluding development examples.")
    model = make_model()
    model.fit(development["query_text"], development["query_type"])
    predictions = eligible[["conversation_id"]].copy()
    predictions["query_type_prediction"] = model.predict(eligible["original_request"])
    evaluation["prediction_rows"] = len(predictions)
    evaluation["excluded_training_or_exact_duplicate_rows"] = len(pilot) - len(predictions)
    output_dir.mkdir(parents=True, exist_ok=True)
    with outputs[0].open("xb") as handle:
        predictions.to_parquet(handle, index=False)
    with outputs[1].open("x", encoding="utf-8") as handle:
        json.dump(evaluation, handle, indent=2)
        handle.write("\n")
    with outputs[2].open("xb") as handle:
        joblib.dump(model, handle)
    print(json.dumps(evaluation, indent=2))
    return predictions, evaluation


# Start only after human development labels are completed.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-dir", required=True)
    parser.add_argument("--dataset", default="data/processed/combined_analysis_pilot/combined_analysis.parquet")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    run(args.sample_dir, args.dataset, args.output_dir)


if __name__ == "__main__":
    main()
