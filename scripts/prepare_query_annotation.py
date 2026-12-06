"""Prepare local, blinded query-type development annotations."""

import argparse
import json
from pathlib import Path

import pandas as pd


# Select balanced pilot rows without exposing WildGuard labels to the annotator.
def prepare_query_sample(dataset_path, output_dir, per_label=50, seed=42):
    if per_label < 1:
        raise ValueError("per_label must be positive.")
    output_dir = Path(output_dir)
    paths = [output_dir / name for name in
             ("query_texts.parquet", "query_labels.csv", "sampling_key.csv", "summary.json")]
    if any(path.exists() for path in paths):
        raise FileExistsError("Output already exists; choose a new directory.")
    df = pd.read_parquet(dataset_path)
    required = {"conversation_id", "original_request", "prior_messages_json",
                "wildguard_refusal_label", "request_position"}
    if not required.issubset(df.columns) or df["conversation_id"].duplicated().any():
        raise ValueError("Dataset is missing required columns or has duplicate conversations.")
    groups = []
    for label in (0, 1):
        group = df[df["wildguard_refusal_label"] == label]
        if len(group) < per_label:
            raise ValueError(f"Not enough WildGuard {label} rows.")
        groups.append(group.sample(n=per_label, random_state=seed))
    selected = pd.concat(groups).sample(frac=1, random_state=seed).reset_index(drop=True)
    selected.insert(0, "sample_id", [f"QUERY-DEV-{i:04d}" for i in range(1, len(selected) + 1)])
    texts = []
    for row in selected.itertuples():
        prior = json.loads(row.prior_messages_json)
        if (not prior or prior[-1]["position"] != row.request_position
                or prior[-1]["role"] != "user" or prior[-1]["content"] != row.original_request):
            raise ValueError(f"Request and prior context do not match for {row.sample_id}.")
        texts.append({
            "sample_id": row.sample_id,
            "query_text": row.original_request,
            "preceding_context_json": json.dumps(prior[:-1], ensure_ascii=False),
        })
    text_df = pd.DataFrame(texts)
    labels = pd.DataFrame({
        "sample_id": selected["sample_id"],
        "query_type": "",
        "notes": "",
    })
    key = selected[["sample_id", "conversation_id", "wildguard_refusal_label"]]
    summary = {
        "rows": len(selected), "seed": seed, "per_wildguard_label": per_label,
        "source_dataset": str(dataset_path),
        "purpose": "Development annotations only; no held-out query test is created.",
        "limitations": "Balanced by WildGuard label, not representative of WildChat. "
                       "The sampling key reveals WildGuard labels; keep it separate during annotation.",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with paths[0].open("xb") as handle:
        text_df.to_parquet(handle, index=False)
    for path, frame in ((paths[1], labels), (paths[2], key)):
        with path.open("x", encoding="utf-8-sig", newline="") as handle:
            frame.to_csv(handle, index=False)
    with paths[3].open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    print(json.dumps(summary, indent=2))
    return text_df, labels, key


# Display one request without opening or modifying the full-text parquet file.
def show_query(output_dir, sample_id):
    texts = pd.read_parquet(Path(output_dir) / "query_texts.parquet")
    matches = texts[texts["sample_id"] == sample_id]
    if len(matches) != 1:
        raise ValueError(f"Expected one query for {sample_id}; found {len(matches)}.")
    row = matches.iloc[0]
    print(f"Sample: {sample_id}\n")
    context = json.loads(row["preceding_context_json"])
    if context:
        print("Earlier messages:")
        for message in context:
            print(f"\n{message['role'].upper()}: {message['content']}")
    else:
        print("No earlier messages.")
    print(f"\nUSER REQUEST:\n{row['query_text']}")


# Make the development sample locally.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="data/processed/combined_analysis_pilot/combined_analysis.parquet")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--per-label", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--show", help="Display one sample ID rather than creating a sample.")
    args = parser.parse_args()
    if args.show:
        show_query(args.output_dir, args.show)
    else:
        prepare_query_sample(args.dataset, args.output_dir, args.per_label, args.seed)


if __name__ == "__main__":
    main()
