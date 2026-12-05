"""Train and evaluate refusal classifiers from the annotated CSV files."""

import argparse
import csv
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline

if __package__:
    from .refusal_classifiers import rule_predict
else:
    from refusal_classifiers import rule_predict


LABELS = {
    "human_refusal_label": {"yes", "no", "unclear"},
    "refusal_type": {"full", "partial", "unclear"},
    "alternative_offered": {"yes", "no", "unclear"},
    "stated_reason": {
        "safety_policy", "capability_or_information", "other", "none", "unclear"
    },
}


# Read the annotations and check their labels.
def load_annotations(path):
    required = {
        "sample_id", "original_request", "refusal_response",
        "human_refusal_label", "refusal_type", "alternative_offered",
        "stated_reason",
    }
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    missing_columns = required.difference(df.columns)
    if missing_columns:
        raise ValueError(f"{path} is missing columns: {sorted(missing_columns)}")

    df = df[df["sample_id"].str.strip().ne("")].copy()
    if df.empty:
        raise ValueError(f"{path} has no annotated rows.")
    if df["sample_id"].duplicated().any():
        raise ValueError(f"{path} contains duplicate sample IDs.")

    for column, allowed in LABELS.items():
        df[column] = df[column].str.strip().str.lower()
        invalid = sorted(set(df[column]).difference(allowed).difference({""}))
        if invalid:
            raise ValueError(f"{path}: invalid {column} labels: {invalid}")

    if df["human_refusal_label"].eq("").any():
        raise ValueError(f"{path} has missing human_refusal_label values.")
    if df["refusal_response"].str.strip().eq("").any():
        raise ValueError(f"{path} has blank assistant responses.")

    for _, row in df.iterrows():
        is_refusal = row["human_refusal_label"] == "yes"
        detail_fields = ["refusal_type", "alternative_offered", "stated_reason"]
        if is_refusal and any(not row[field] for field in detail_fields):
            raise ValueError(
                f"{path}: {row['sample_id']} is a refusal but has a blank detail label."
            )
        if not is_refusal and any(row[field] for field in detail_fields):
            raise ValueError(
                f"{path}: {row['sample_id']} has refusal details but is not labeled yes."
            )
    return df


# Join the request and response for the context-aware model.
def add_context_text(df):
    return (
        "USER REQUEST: " + df["original_request"].fillna("")
        + "\nASSISTANT RESPONSE: " + df["refusal_response"].fillna("")
    )


# Create a text classifier.
def make_model():
    return make_pipeline(
        TfidfVectorizer(
            ngram_range=(1, 2), min_df=1, max_features=30000, sublinear_tf=True
        ),
        LogisticRegression(
            solver="liblinear", class_weight="balanced", max_iter=1000, random_state=42
        ),
    )


# Report accuracy, precision, recall, and F1 for each class.
def score_model(actual, predicted, class_names):
    precision, recall, f1, support = precision_recall_fscore_support(
        actual, predicted, labels=class_names, zero_division=0
    )
    matrix = confusion_matrix(actual, predicted, labels=class_names)
    accuracy = sum(a == p for a, p in zip(actual, predicted)) / len(actual)
    return {
        "n": len(actual),
        "accuracy": float(accuracy),
        "macro_f1": float(sum(f1) / len(f1)),
        "classes": {
            name: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, name in enumerate(class_names)
        },
        "confusion_matrix": {
            "labels_in_order": class_names,
            "counts": matrix.astype(int).tolist(),
        },
    }


# Train refusal and refusal-type models, then test them on held-out examples.
def train_and_evaluate(development_path, test_path, output_dir):
    development = load_annotations(development_path)
    test = load_annotations(test_path)
    if set(development["sample_id"]) & set(test["sample_id"]):
        raise ValueError("Development and test files contain overlapping sample IDs.")
    dev_binary = development[
        development["human_refusal_label"].isin(["yes", "no"])
    ].copy()
    test_binary = test[test["human_refusal_label"].isin(["yes", "no"])].copy()
    dev_types = development[
        (development["human_refusal_label"] == "yes")
        & development["refusal_type"].isin(["full", "partial"])
    ].copy()
    test_types = test[
        (test["human_refusal_label"] == "yes")
        & test["refusal_type"].isin(["full", "partial"])
    ].copy()
    if dev_binary["human_refusal_label"].nunique() != 2:
        raise ValueError("Development data needs both yes and no refusal labels.")
    if test_binary["human_refusal_label"].nunique() != 2:
        raise ValueError("Test data needs both yes and no refusal labels.")
    if set(dev_types["refusal_type"]) != {"full", "partial"}:
        raise ValueError("Development data needs full and partial refusal labels.")
    if set(test_types["refusal_type"]) != {"full", "partial"}:
        raise ValueError("Test data needs full and partial refusal labels.")

    models = {}
    predictions = test[
        ["sample_id", "human_refusal_label", "refusal_type"]
    ].rename(columns={"refusal_type": "human_refusal_type"}).copy()
    metrics = {}
    model_data = [
        ("response_only", "refusal", dev_binary, test_binary,
         "human_refusal_label", ["no", "yes"], "refusal_response"),
        ("request_and_response", "refusal", dev_binary, test_binary,
         "human_refusal_label", ["no", "yes"], "context"),
        ("response_only", "refusal_type", dev_types, test_types,
         "refusal_type", ["full", "partial"], "refusal_response"),
        ("request_and_response", "refusal_type", dev_types, test_types,
         "refusal_type", ["full", "partial"], "context"),
    ]

    for input_name, task_name, train_rows, test_rows, target, classes, text_name in model_data:
        train_text = (
            train_rows["refusal_response"]
            if text_name == "refusal_response" else add_context_text(train_rows)
        )
        test_text = (
            test_rows["refusal_response"]
            if text_name == "refusal_response" else add_context_text(test_rows)
        )
        model = make_model()
        model.fit(train_text, train_rows[target])
        predicted = model.predict(test_text)
        key = f"{input_name}_{task_name}"
        models[key] = model
        metrics[key] = score_model(test_rows[target].tolist(), predicted.tolist(), classes)

        column = f"{key}_prediction"
        if task_name == "refusal":
            predictions.loc[test_rows.index, column] = predicted
        else:
            predictions.loc[test_rows.index, column] = predicted

    rule_predictions = test_binary["refusal_response"].map(
        lambda text: "yes" if rule_predict(text)[0] else "no"
    )
    metrics["phrase_rules_refusal"] = score_model(
        test_binary["human_refusal_label"].tolist(),
        rule_predictions.tolist(),
        ["no", "yes"],
    )
    predictions.loc[
        test_binary.index, "phrase_rules_refusal_prediction"
    ] = rule_predictions

    predictions = predictions.fillna("")
    output_dir = Path(output_dir)
    output_names = [
        "evaluation.json", "test_predictions.csv",
        *[f"{name}.joblib" for name in models],
    ]
    existing_outputs = [
        str(output_dir / name) for name in output_names if (output_dir / name).exists()
    ]
    if existing_outputs:
        raise FileExistsError(
            f"Refusing to overwrite existing model outputs: {existing_outputs}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = output_dir / "test_predictions.csv"
    with prediction_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=predictions.columns.tolist())
        writer.writeheader()
        writer.writerows(predictions.to_dict("records"))

    for name, model in models.items():
        joblib.dump(model, output_dir / f"{name}.joblib")

    report = {
        "development_file": str(development_path),
        "test_file": str(test_path),
        "development_rows": len(development),
        "test_rows": len(test),
        "binary_training_rows": len(dev_binary),
        "binary_test_rows": len(test_binary),
        "refusal_type_training_rows": len(dev_types),
        "refusal_type_test_rows": len(test_types),
        "refusal_type_training_class_counts": {
            label: int((dev_types["refusal_type"] == label).sum())
            for label in ["full", "partial"]
        },
        "refusal_type_test_class_counts": {
            label: int((test_types["refusal_type"] == label).sum())
            for label in ["full", "partial"]
        },
        "excluded_unclear_refusal_labels": {
            "development": int(development["human_refusal_label"].eq("unclear").sum()),
            "test": int(test["human_refusal_label"].eq("unclear").sum()),
        },
        "excluded_unclear_refusal_types": {
            "development": int((
                (development["human_refusal_label"] == "yes")
                & ~development["refusal_type"].isin(["full", "partial"])
            ).sum()),
            "test": int((
                (test["human_refusal_label"] == "yes")
                & ~test["refusal_type"].isin(["full", "partial"])
            ).sum()),
        },
        "metrics": metrics,
        "evaluation_note": (
            "The held-out labels are used only for evaluation. phrase_rules_refusal "
            "is a hand-written baseline that uses no human training labels. Some "
            "labels may have been discussed with an AI assistant during annotation, "
            "so this is not an independent human-only benchmark."
        ),
    }
    report_path = output_dir / "evaluation.json"
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print(json.dumps(report, indent=2))
    print(f"Saved predictions and models to {output_dir}")
    return report


# Read command-line options and start training.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--development",
        default="data/processed/refusal_annotation_expansion/followup_annotation_sample.csv",
    )
    parser.add_argument(
        "--test",
        default="data/processed/refusal_annotation_expansion/test_annotations.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="data/processed/refusal_model_results",
    )
    args = parser.parse_args()
    train_and_evaluate(args.development, args.test, args.output_dir)


if __name__ == "__main__":
    main()
