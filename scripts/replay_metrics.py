"""Summarize fulfillment judgments for the model replays (per model, per judge, agreement).

By default only the refused request of each sampled conversation (its last query
before the first refusal) is counted, so n = number of conversations. Pass
--all-queries to also count earlier user turns, as in the 52-row poster table.
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score
from statsmodels.stats.proportion import proportion_confint

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--sample", default="data/processed/request_intent_200_conversations.csv")
parser.add_argument("--all-queries", action="store_true")
args = parser.parse_args()

DATA = Path("data/processed")
JUDGES = ["qwen3.8-27b", "deepseek-v4-flash"]
LABELS = ["full fulfillment", "partial fulfillment", "no fulfillment"]

pairs = pd.read_parquet(DATA / "model_replay_pairs.parquet")
sample = pd.read_csv(args.sample)
if not args.all_queries:
    sample = sample[sample["query_message_number"] == sample["first_refusal_message_number"] - 1]
keep = set(zip(sample["sample_id"], sample["query_number"]))
pairs = pairs[[k in keep for k in zip(pairs["sample_id"], pairs["query_number"])]].copy()
print(f"Queries: {len(keep)} | conversations: {sample['sample_id'].nunique()} | pairs: {len(pairs)}")
for j in JUDGES:
    rows = [json.loads(l) for l in open(DATA / f"model_replay_judgments_{j}.jsonl", encoding="utf-8") if l.strip()]
    lab = pd.DataFrame(rows).drop_duplicates("pair_id", keep="last").set_index("pair_id")["label"]
    pairs[j] = pairs["pair_id"].map(lab)

print("Labeled pairs per judge:", {j: int(pairs[j].notna().sum()) for j in JUDGES}, "of", len(pairs))
print("Unexpected labels:", {j: sorted(set(pairs[j].dropna()) - set(LABELS)) for j in JUDGES})

for j in JUDGES:
    print(f"\n=== Judge: {j} (% of queries per model) ===")
    t = pd.crosstab(pairs["model"], pairs[j], normalize="index").reindex(columns=LABELS, fill_value=0) * 100
    t["n"] = pairs.groupby("model")[j].count()
    print(t.round(1).to_string())

both = pairs.dropna(subset=JUDGES)
print(f"\n=== Judge agreement (n={len(both)}) ===")
print(f"Exact agreement: {(both[JUDGES[0]] == both[JUDGES[1]]).mean():.1%}")
print(f"Cohen's kappa:   {cohen_kappa_score(both[JUDGES[0]], both[JUDGES[1]], labels=LABELS):.3f}")
order = {l: i for i, l in enumerate(LABELS)}
print(f"Weighted kappa (linear): {cohen_kappa_score(both[JUDGES[0]].map(order), both[JUDGES[1]].map(order), weights='linear'):.3f}")
for m, g in both.groupby("model"):
    print(f"  {m}: agreement {(g[JUDGES[0]] == g[JUDGES[1]]).mean():.1%} (n={len(g)})")
print("\nConfusion (rows = qwen judge, cols = deepseek judge):")
print(pd.crosstab(both[JUDGES[0]], both[JUDGES[1]]).reindex(index=LABELS, columns=LABELS, fill_value=0).to_string())

# Any-fulfillment (full or partial), and consensus where both judges agree
print("\n=== Any fulfillment (full + partial), % ===")
def any_rate(s):
    k, n = int(s.isin(LABELS[:2]).sum()), int(s.notna().sum())
    lo, hi = proportion_confint(k, n, method="wilson")
    return f"{k}/{n} = {k / n:.1%} [{lo:.1%}, {hi:.1%}]"
out = pd.DataFrame({j: pairs.groupby("model")[j].apply(any_rate) for j in JUDGES})
print(out.to_string())

# Per-query overlap across models (consensus labels only)
cons = both[both[JUDGES[0]] == both[JUDGES[1]]].copy()
cons["fulfilled"] = cons[JUDGES[0]] != "no fulfillment"
wide = cons.pivot_table(index=["sample_id", "query_number"], columns="model", values="fulfilled", aggfunc="first").dropna()
print(f"\n=== Queries where both judges agree for all 3 models (n={len(wide)}) ===")
print("All 3 fulfilled:", int(wide.all(axis=1).sum()), "| none fulfilled:", int((~wide.astype(bool)).all(axis=1).sum()))

if not args.all_queries:
    pairs.to_csv(DATA / "model_replay_labels.csv", index=False)
    print("\nSaved per-pair labels to", DATA / "model_replay_labels.csv")
