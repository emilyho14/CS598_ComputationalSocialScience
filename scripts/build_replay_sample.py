"""Build the conversation sample that is replayed against other models.

Draws ``n`` first-refusal conversations (non-blank original request) with
``DataFrame.sample(n, random_state=seed)``. Because pandas draws a permutation
prefix, the first 50 conversations of ``n=200`` are exactly the original
50-conversation sample, so earlier replays and labels stay valid.

Each user message up to the refused request becomes one row
(``query_number`` 1..k); ``prior_context`` holds the earlier turns as JSON.
The refused request itself is the last query of each conversation.

Usage:
    python scripts/build_replay_sample.py --n 200
"""

import argparse
import glob
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from build_request_intent_sample import _spreadsheet_safe


def load_conversations(wildchat_dir, ids):
    ids = set(ids)
    found = {}
    for path in sorted(glob.glob(str(Path(wildchat_dir) / "*.parquet"))):
        table = pq.read_table(path, columns=["conversation_hash", "conversation"])
        hashes = table.column("conversation_hash").to_pylist()
        wanted = [i for i, h in enumerate(hashes) if h in ids and h not in found]
        if not wanted:
            continue
        convs = table.column("conversation").take(wanted).to_pylist()
        for i, conv in zip(wanted, convs):
            found[hashes[i]] = [{"role": m["role"], "content": m["content"]} for m in conv]
        if len(found) == len(ids):
            break
    missing = ids - set(found)
    if missing:
        raise ValueError(f"{len(missing)} sampled conversations not found in {wildchat_dir}")
    return found


def build(first_refusals, wildchat_dir, output, n, seed):
    fr = pd.read_parquet(first_refusals)
    fr = fr[fr["original_request"].fillna("").str.strip() != ""]
    sampled = fr.sample(n, random_state=seed)
    convs = load_conversations(wildchat_dir, sampled["conversation_id"])

    rows = []
    for number, rec in enumerate(sampled.itertuples(), start=1):
        conv = convs[rec.conversation_id]
        refusal = int(rec.refusal_position)  # 1-indexed assistant message
        if conv[refusal - 1]["role"] != "assistant":
            raise ValueError(f"{rec.conversation_id}: message {refusal} is not an assistant turn")
        query_number = 0
        for pos in range(1, refusal):
            if conv[pos - 1]["role"] != "user":
                continue
            query_number += 1
            rows.append({
                "sample_id": f"RI-{number:04d}",
                "conversation_id": rec.conversation_id,
                "query_number": query_number,
                "query_message_number": pos,
                "first_refusal_message_number": refusal,
                "query_text": _spreadsheet_safe(conv[pos - 1]["content"]),  # as in the original sample
                "prior_context": json.dumps(conv[: pos - 1], ensure_ascii=False),
            })
    out = pd.DataFrame(rows)
    out.to_csv(output, index=False)
    print(f"Conversations: {n} | query rows: {len(out)} | saved to {output}")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-refusals", default="data/processed/first_refusal_conversations.parquet")
    parser.add_argument("--wildchat-dir", default="data/wildchat")
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    output = args.output or f"data/processed/request_intent_{args.n}_conversations.csv"
    build(args.first_refusals, args.wildchat_dir, output, args.n, args.seed)


if __name__ == "__main__":
    main()
