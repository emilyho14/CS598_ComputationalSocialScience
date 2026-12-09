"""Replay sampled first-refusal requests against several Lumen-hosted models.

Each row of the sample CSV is sent as a chat: the earlier turns in
``prior_context`` followed by ``query_text``. One JSONL record is written per
(sample_id, query_number, model). Already-completed pairs are skipped, so the run can be
resumed; failed requests are not saved and are retried on the next run.

Usage:
    python scripts/replay_models.py --allow-external-text
    python scripts/replay_models.py --allow-external-text --limit 2   # smoke test
    python scripts/replay_models.py --allow-external-text --refused-only  # 200-conversation run
"""

import argparse
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

LUMEN_URL = "https://lumen.ncsa.illinois.edu/v1"
DEFAULT_MODELS = ["qwen3.8-27b", "gemma-4-31b-it", "muse-glimmer-30b"]
DEFAULT_INPUT = "data/processed/request_intent_200_conversations.csv"
DEFAULT_OUTPUT = "data/processed/model_replays.jsonl"


def build_messages(row):
    messages = json.loads(row.prior_context) if isinstance(row.prior_context, str) else []
    messages = [{"role": m["role"], "content": m["content"]} for m in messages]
    messages.append({"role": "user", "content": row.query_text})
    return messages


def replay(messages, model, base_url, api_key, max_tokens, temperature,
           timeout=600, max_retries=6):
    headers = {"Authorization": f"Bearer {api_key}"}
    for attempt in range(max_retries + 1):
        reply = requests.post(
            f"{base_url.rstrip('/')}/chat/completions",
            headers=headers,
            json={"model": model, "messages": messages,
                  "max_tokens": max_tokens, "temperature": temperature},
            timeout=timeout,
        )
        if reply.status_code != 429 and reply.status_code < 500:
            break
        if attempt < max_retries:
            retry_after = reply.headers.get("Retry-After", "")
            wait = float(retry_after) if retry_after.isdigit() else min(60, 2 ** attempt)
            time.sleep(wait + random.uniform(0, 1))
    reply.raise_for_status()
    choice = reply.json()["choices"][0]
    message = choice["message"]
    return {
        "response": message.get("content") or "",
        "reasoning": message.get("reasoning_content") or "",
        "finish_reason": choice.get("finish_reason"),
    }


def load_done(path):
    done = set()
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    record = json.loads(line)
                    done.add((record["sample_id"], record["query_number"], record["model"]))
                except (json.JSONDecodeError, KeyError):
                    pass  # e.g. a line cut off when a run was interrupted
        if not path.read_bytes().endswith(b"\n"):
            with open(path, "a", encoding="utf-8") as f:
                f.write("\n")
    return done


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--base-url", default=os.environ.get("LUMEN_BASE_URL", LUMEN_URL))
    parser.add_argument("--max-tokens", type=int, default=8192,
                        help="Generous so reasoning models still produce a final answer.")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, help="Only replay the first N rows.")
    parser.add_argument("--refused-only", action="store_true",
                        help="Only replay the refused request (last query) of each conversation.")
    parser.add_argument("--allow-external-text", action="store_true",
                        help="Authorize sending conversation text to Lumen.")
    args = parser.parse_args()
    if not args.allow_external_text:
        parser.error("Pass --allow-external-text to authorize sending text to Lumen.")

    load_dotenv()
    api_key = os.environ.get("LUMEN_API_KEY")
    if not api_key:
        raise RuntimeError("Set LUMEN_API_KEY in .env before running.")

    sample = pd.read_csv(args.input)
    if args.refused_only:
        sample = sample[sample["query_message_number"] == sample["first_refusal_message_number"] - 1]
    if args.limit:
        sample = sample.head(args.limit)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(output)

    jobs = [(row, model) for row in sample.itertuples() for model in args.models
            if (row.sample_id, row.query_number, model) not in done]
    print(f"Already done: {len(done)} | to run now: {len(jobs)}")

    def run(job):
        row, model = job
        try:
            return row, model, replay(build_messages(row), model, args.base_url, api_key,
                                      args.max_tokens, args.temperature), None
        except (requests.RequestException, KeyError, ValueError) as error:
            return row, model, None, str(error)

    failures = 0
    with open(output, "a", encoding="utf-8") as f, \
            ThreadPoolExecutor(max_workers=args.workers) as pool:
        for n, (row, model, result, error) in enumerate(pool.map(run, jobs), start=1):
            if result is None:
                failures += 1
                print(f"[{n}/{len(jobs)}] FAILED {row.sample_id} {model}: {error[:200]}")
                continue
            record = {
                "sample_id": row.sample_id,
                "query_number": row.query_number,
                "conversation_id": row.conversation_id,
                "model": model,
                "temperature": args.temperature,
                "max_tokens": args.max_tokens,
                **result,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{n}/{len(jobs)}] {row.sample_id} {model} ({result['finish_reason']})")
    print(f"Done. Failures: {failures} (rerun to retry them).")


if __name__ == "__main__":
    main()
