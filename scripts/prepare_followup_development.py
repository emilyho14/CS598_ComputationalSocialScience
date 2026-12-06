"""Prepare blinded follow-up development and separate evaluation examples."""

import argparse
import json
from pathlib import Path

import pandas as pd

if __package__:
    from .build_refusal_annotation_sample import normalized_text
    from .run_exploratory_classifiers import load_followup_annotations
else:
    from build_refusal_annotation_sample import normalized_text
    from run_exploratory_classifiers import load_followup_annotations


# Sample exact-text groups once, reserving evaluation examples before development.
def prepare(dataset, original_annotations, output_dir, dev_size=40, test_size=20, seed=42):
    if dev_size < 1 or test_size < 1:
        raise ValueError("Both sample sizes must be positive.")
    output = Path(output_dir)
    paths = [output / name for name in (
        "texts.parquet", "development_labels.csv", "test_labels.csv",
        "sampling_key.csv", "summary.json")]
    if any(path.exists() for path in paths):
        raise FileExistsError("Output exists; choose a new directory.")
    pilot = pd.read_parquet(dataset)
    original = load_followup_annotations(original_annotations)
    required = {"conversation_id", "original_request", "assistant_response",
                "first_followup_text", "followup_observed_in_record",
                "wildguard_refusal_label", "prior_messages_json", "following_messages_json"}
    if not required.issubset(pilot.columns) or pilot["conversation_id"].duplicated().any():
        raise ValueError("Pilot is missing columns or has duplicate conversation IDs.")
    eligible = pilot[(pilot["wildguard_refusal_label"] == 1)
                     & (pilot["followup_observed_in_record"] == True)].copy()
    if eligible[["original_request", "assistant_response", "first_followup_text"]].isna().any().any():
        raise ValueError("An eligible row has missing text.")
    if any(eligible[column].str.strip().eq("").any()
           for column in ("original_request", "assistant_response", "first_followup_text")):
        raise ValueError("An eligible row has blank text.")
    initial_count = len(eligible)
    original_ids = set(original["conversation_id"])
    original_texts = set(original["followup_request"].map(normalized_text))
    eligible = eligible[~eligible["conversation_id"].isin(original_ids)].copy()
    eligible["text_group"] = eligible["first_followup_text"].map(normalized_text)
    eligible = eligible[~eligible["text_group"].isin(original_texts)]
    eligible = eligible.sample(frac=1, random_state=seed).drop_duplicates("text_group")
    if len(eligible) < dev_size + test_size:
        raise ValueError(f"Only {len(eligible)} eligible unique follow-ups remain; "
                         f"{dev_size + test_size} requested.")
    test = eligible.iloc[:test_size].copy()
    development = eligible.iloc[test_size:test_size + dev_size].copy()
    development.insert(0, "sample_id", [f"FOLLOWUP-DEV-{i:04d}" for i in range(1, dev_size + 1)])
    test.insert(0, "sample_id", [f"FOLLOWUP-TEST-{i:04d}" for i in range(1, test_size + 1)])
    development["split"] = "development"
    test["split"] = "test"
    selected = pd.concat([development, test], ignore_index=True)
    texts = selected[["sample_id", "original_request", "assistant_response", "first_followup_text",
                      "prior_messages_json", "following_messages_json"]].copy()
    key = selected[["sample_id", "split", "conversation_id", "wildguard_refusal_label"]].copy()
    summary = {
        "source_dataset": str(dataset), "seed": seed, "development_rows": dev_size,
        "test_rows": test_size, "wildguard_positive_observed_followup_rows": initial_count,
        "eligible_unique_followup_groups": len(eligible),
        "sampling": "Randomly shuffle eligible unique follow-up groups, then reserve test before development.",
        "limitations": "WildGuard-positive candidates are not confirmed refusals. "
                       "This balanced pilot is not representative of WildChat. Test labels "
                       "must not be used for training or model selection. Exact normalized "
                       "follow-ups are separated; near duplicates may remain.",
    }
    output.mkdir(parents=True, exist_ok=True)
    with paths[0].open("xb") as handle:
        texts.to_parquet(handle, index=False)
    for path, frame in ((paths[1], development), (paths[2], test)):
        labels = pd.DataFrame({"sample_id": frame["sample_id"], "human_refusal_label": "",
                               "human_label": "", "notes": ""})
        with path.open("x", encoding="utf-8-sig", newline="") as handle:
            labels.to_csv(handle, index=False)
    with paths[3].open("x", encoding="utf-8-sig", newline="") as handle:
        key.to_csv(handle, index=False)
    with paths[4].open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    print(json.dumps(summary, indent=2))
    return summary


# Display preceding context and the first follow-up without later-message leakage.
def show(output_dir, sample_id):
    texts = pd.read_parquet(Path(output_dir) / "texts.parquet")
    matches = texts[texts["sample_id"] == sample_id]
    if len(matches) != 1:
        raise ValueError(f"Expected one sample for {sample_id}; found {len(matches)}.")
    row = matches.iloc[0]
    prior = json.loads(row["prior_messages_json"])
    if not isinstance(prior, list):
        raise ValueError("Earlier context must be a list.")
    if prior and (not isinstance(prior[-1], dict) or prior[-1].get("role") != "user"
                  or normalized_text(prior[-1].get("content", "")) != normalized_text(row["original_request"])):
        raise ValueError("Earlier context does not end with the annotated request.")
    print(f"Sample: {sample_id}")
    for message in prior[:-1]:
        if not isinstance(message, dict) or not isinstance(message.get("role"), str) or not isinstance(message.get("content"), str):
            raise ValueError("Earlier context has a missing role or text.")
        print(f"\nEARLIER {message['role'].upper()}:\n{message['content']}")
    print(f"\nUSER REQUEST:\n{row['original_request']}\n"
          f"\nASSISTANT RESPONSE:\n{row['assistant_response']}\n"
          f"\nFIRST USER FOLLOW-UP:\n{row['first_followup_text']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="data/processed/combined_analysis_pilot/combined_analysis.parquet")
    parser.add_argument("--annotations", default="data/processed/ORIGINAL_followup_annotation_sample.csv")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dev-size", type=int, default=40)
    parser.add_argument("--test-size", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--show")
    args = parser.parse_args()
    if args.show:
        show(args.output_dir, args.show)
    else:
        prepare(args.dataset, args.annotations, args.output_dir, args.dev_size, args.test_size, args.seed)


if __name__ == "__main__":
    main()
