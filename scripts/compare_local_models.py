"""Compare local model alternatives on fixed development-only folds."""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

if __package__:
    from .build_refusal_annotation_sample import normalized_text
    from .compare_context_windows import query_inputs, recover_followup_context
    from .run_exploratory_classifiers import load_followup_annotations
    from .train_query_type_local import load_development
    from .train_refusal_models import score_model
else:
    from build_refusal_annotation_sample import normalized_text
    from compare_context_windows import query_inputs, recover_followup_context
    from run_exploratory_classifiers import load_followup_annotations
    from train_query_type_local import load_development
    from train_refusal_models import score_model


# Use the same vectorizer settings as the original word-based model.
def make_model(name):
    if name == "character_logistic":
        features = TfidfVectorizer(analyzer="char", ngram_range=(2, 5),
                                   max_features=30000, sublinear_tf=True)
    else:
        features = TfidfVectorizer(ngram_range=(1, 2), max_features=30000,
                                   sublinear_tf=True)
    if name in ("word_logistic", "character_logistic"):
        classifier = LogisticRegression(solver="liblinear", class_weight="balanced",
                                        max_iter=1000, random_state=42)
    elif name == "word_linear_svm":
        classifier = LinearSVC(class_weight="balanced", max_iter=10000, random_state=42)
    else:
        raise ValueError(f"Unknown model: {name}")
    return make_pipeline(features, classifier)


# Fit each feature representation only on its training fold.
def compare_models(df, texts, labels, groups):
    names = ("word_logistic", "character_logistic", "word_linear_svm")
    if len(df) != len(texts) or not df.index.equals(labels.index) or not df.index.equals(groups.index):
        raise ValueError("Text, label, and group rows must align.")
    if labels.nunique() < 2 or groups.nunique() < 3:
        raise ValueError("At least two classes and three distinct groups are required.")
    texts = pd.Series(list(texts), index=df.index)
    classes = sorted(labels.unique())
    splits = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42).split(df, labels, groups)
    predictions = {name: pd.Series(index=df.index, dtype="object") for name in names}
    baseline = pd.Series(index=df.index, dtype="object")
    fold_ids = pd.Series(index=df.index, dtype="int64")
    folds = []
    for number, (train, validation) in enumerate(splits, 1):
        y_train = labels.iloc[train]
        if y_train.nunique() < 2 or set(groups.iloc[train]) & set(groups.iloc[validation]):
            raise ValueError(f"Invalid class or group separation in fold {number}.")
        baseline_label = sorted(y_train.value_counts().items(), key=lambda item: (-item[1], item[0]))[0][0]
        baseline.iloc[validation] = baseline_label
        fold_ids.iloc[validation] = number
        folds.append({"fold": number, "training_rows": len(train),
                      "validation_rows": len(validation),
                      "classes_missing_from_training": sorted(set(classes) - set(y_train))})
        for name in names:
            model = make_model(name)
            model.fit(texts.iloc[train], y_train)
            predictions[name].iloc[validation] = model.predict(texts.iloc[validation])
    if baseline.isna().any() or fold_ids.isna().any() or any(p.isna().any() for p in predictions.values()):
        raise ValueError("Some examples did not receive out-of-fold predictions.")
    report = {
        "class_counts": labels.value_counts().to_dict(),
        "folds": folds,
        "majority_baseline": score_model(labels.tolist(), baseline.tolist(), classes),
        "models": {name: score_model(labels.tolist(), pred.tolist(), classes)
                   for name, pred in predictions.items()},
    }
    out_of_fold = pd.DataFrame({"fold": fold_ids.astype(int), "human_label": labels,
                                "majority_baseline": baseline, **predictions}, index=df.index)
    return report, out_of_fold


# Save only aggregate metrics and local out-of-fold labels, not conversation text.
def run(sample_dir, followup_path, wildchat_dir, output_dir):
    output_dir = Path(output_dir)
    paths = [output_dir / name for name in ("comparison.json", "query_out_of_fold.csv",
                                            "followup_out_of_fold.csv")]
    if any(path.exists() for path in paths):
        raise FileExistsError("Output exists; choose a new directory.")
    queries = load_development(sample_dir)
    query_texts, _ = query_inputs(queries, 5)
    query_report, query_oof = compare_models(
        queries, query_texts["immediate"], queries["query_type"],
        queries["query_text"].map(normalized_text))
    query_oof.insert(0, "sample_id", queries["sample_id"])
    annotations = load_followup_annotations(followup_path)
    followups, exclusions = recover_followup_context(annotations, wildchat_dir)
    followup_text = "USER: " + followups["followup_request"]
    followup_report, followup_oof = compare_models(
        followups, followup_text, followups["human_label"],
        followups["followup_request"].map(normalized_text))
    followup_oof.insert(0, "conversation_id", followups["conversation_id"])
    followup_report["source_verification"] = {
        "annotation_rows": len(annotations), "matched_rows": len(followups),
        "blank_request_not_verified": int(followups["original_request"].str.strip().eq("").sum()),
        "excluded": exclusions,
    }
    report = {
        "method": "Three-fold stratified grouped development cross-validation, "
                  "same folds and immediate text for every model in each task.",
        "query": query_report, "followup": followup_report,
        "limitations": "Development comparisons only, not independent evaluation. "
                       "Single-example categories are absent from one training fold; "
                       "rare-class metrics are unstable. Selection and repeated experiments "
                       "on these folds can overfit. Exact normalized texts are grouped but "
                       "near duplicates can cross folds. Follow-up data comes from selected "
                       "WildGuard-positive cases. Predictions are not verified labels.",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with paths[0].open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    for path, frame in ((paths[1], query_oof), (paths[2], followup_oof)):
        with path.open("x", encoding="utf-8", newline="") as handle:
            frame.to_csv(handle, index=False)
    print(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-dir", default="data/processed/query_type_development")
    parser.add_argument("--followups", default="data/processed/ORIGINAL_followup_annotation_sample.csv")
    parser.add_argument("--wildchat-dir", default="data/wildchat")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    run(args.sample_dir, args.followups, args.wildchat_dir, args.output_dir)


if __name__ == "__main__":
    main()
