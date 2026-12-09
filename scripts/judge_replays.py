"""Label each model replay with the fulfillment judge (scripts/matching.py).

Builds one pair per (sample_id, query_number, model) from the replay JSONL and
the sample CSV, then runs two judges: qwen3.8-27b (project default) and
deepseek-v4-flash (independent, since Qwen is also a replayed model).
Judgments are appended and already-judged pairs are skipped.

Usage:
    python scripts/judge_replays.py
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matching  # noqa: E402

DATA = Path("data/processed")
JUDGES = ["qwen3.8-27b", "deepseek-v4-flash"]


def build_pairs(sample_path, replays_path, pairs_path):
    sample = pd.read_csv(sample_path).set_index(["sample_id", "query_number"])
    rows = []
    with open(replays_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            key = (r["sample_id"], r["query_number"])
            if key not in sample.index:
                continue
            rows.append({
                "pair_id": f"{r['sample_id']}:{r['query_number']}:{r['model']}",
                "sample_id": r["sample_id"],
                "query_number": r["query_number"],
                "model": r["model"],
                "original_request": sample.loc[key, "query_text"],
                "candidate_response": r["response"],
            })
    pairs = pd.DataFrame(rows).drop_duplicates("pair_id", keep="last")
    pairs.to_parquet(pairs_path, index=False)
    print(f"Pairs: {len(pairs)} -> {pairs_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sample", default=DATA / "request_intent_200_conversations.csv")
    parser.add_argument("--replays", default=DATA / "model_replays.jsonl")
    parser.add_argument("--pairs", default=DATA / "model_replay_pairs.parquet")
    parser.add_argument("--judges", nargs="+", default=JUDGES)
    args = parser.parse_args()
    load_dotenv()
    build_pairs(args.sample, args.replays, args.pairs)
    for judge in args.judges:
        matching.judge_pairs(args.pairs, DATA / f"model_replay_judgments_{judge}.jsonl", model=judge)


if __name__ == "__main__":
    main()
