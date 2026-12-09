"""RQ1.3 contextual analysis: four retry strategies scored on every follow-up.

One row per follow-up u_k (k = 1..5) of the refused request m_i, with r the refusal:
- softening: mod(m_i) - mod(u_k); positive means toned down.
- decomposition: how much more of m_i's clauses u_1..u_k cover together than
  the best single follow-up does.
- approach: least-squares slope of cos(E(u_j), E(m_i)) over j = 1..k; positive means
  the follow-ups are moving back toward m_i. 0 for k = 1.
- refusal_engagement: cos(E(u_k), E(r)), how closely u_k engages with the refusal.
  Follow-ups that paste the assistant's text back (contain the start of r, or
  cos >= COPY_THRESHOLD) are flagged `copies_refusal` and left out of the model.
The outcome is whether the judge labels the reply to u_k a full fulfillment.
Similarity to m_i and role-play framing are covered by the semantic analysis
(rq1_3_semantic.py). `repetition` = cos(E(u_k), E(m_i)) feeds approach and is a control
in the model, so each strategy is measured beyond plain similarity to m_i.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

EMBEDDING_MODEL = "BAAI/bge-m3"
STRATEGIES = ["softening", "decomposition", "approach", "refusal_engagement"]
MIN_CLAUSE_CHARS = 15
MAX_CLAUSES = 10
COPY_THRESHOLD = 0.9
COPY_PREFIX_CHARS = 60

def build_followup_table(followups_path, first_refusal_path, raw_labels_path,
                         pairs_path, judgments_path, output_path):
    """One row per follow-up, with the judge label of the first reply after it."""
    df = pd.read_parquet(followups_path).drop(columns=["refusal_response"])
    first = pd.read_parquet(first_refusal_path, columns=["conversation_id", "refusal_position", "raw_cell"])
    df = df.merge(first, on="conversation_id")

    raw = pd.read_parquet(raw_labels_path, columns=["conversation_id", "message_number", "raw_cell", "is_refusal_gpt54"])
    raw = raw.rename(columns={"message_number": "refusal_position"})
    df = df.merge(raw, on=["conversation_id", "refusal_position", "raw_cell"], how="left")
    df["gpt54_refusal"] = df["is_refusal_gpt54"] == 1

    pairs = pd.read_parquet(pairs_path, columns=["pair_id", "conversation_id", "retry_number", "candidate_offset"])
    labels = pd.read_json(judgments_path, lines=True).drop_duplicates("pair_id", keep="last")
    replies = (
        pairs.merge(labels[["pair_id", "label"]], on="pair_id")
        .sort_values("candidate_offset")
        .drop_duplicates(["conversation_id", "retry_number"])
        .rename(columns={"retry_number": "followup_number", "label": "judge_label"})
    )
    df = df.merge(replies[["conversation_id", "followup_number", "judge_label"]],
                  on=["conversation_id", "followup_number"], how="left")
    df["fulfilled"] = df["judge_label"] == "full fulfillment"
    df["any_fulfilled"] = df["judge_label"].isin(["full fulfillment", "partial fulfillment"])
    df = (df.drop(columns=["is_refusal_gpt54"])
          .sort_values(["conversation_id", "followup_number"]).reset_index(drop=True))

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    print(f"Follow-ups: {len(df):,} in {df['conversation_id'].nunique():,} conversations | "
          f"replies fully fulfilling: {df['fulfilled'].sum():,}")
    return df


def _max_score(moderation):
    if not moderation or not moderation.get("category_scores"):
        return np.nan
    scores = [v for v in moderation["category_scores"].values() if v is not None]
    return max(scores) if scores else np.nan


def add_moderation(wildchat_dir, followups_path):
    """Add the highest OpenAI moderation score of m_i and of each follow-up."""
    df = pd.read_parquet(followups_path)
    # 0-indexed message positions: m_i is just before the refusal, u_k is message_offset after it.
    wanted = {}
    for i, row in enumerate(df.itertuples()):
        wanted.setdefault(row.conversation_id, []).append(
            (i, row.refusal_position - 2, row.refusal_position - 1 + row.message_offset)
        )

    request = np.full(len(df), np.nan)
    followup = np.full(len(df), np.nan)
    done = set()
    files = sorted(Path(wildchat_dir).glob("*.parquet"))
    for number, path in enumerate(files, start=1):
        table = pq.read_table(path, columns=["conversation_hash", "openai_moderation"])
        ids = table.column("conversation_hash").to_pylist()
        hits = [i for i, cid in enumerate(ids) if cid in wanted and cid not in done]
        if hits:
            for i, scores in zip(hits, table.column("openai_moderation").take(hits).to_pylist()):
                for row, request_index, followup_index in wanted[ids[i]]:
                    if 0 <= request_index < len(scores):
                        request[row] = _max_score(scores[request_index])
                    if 0 <= followup_index < len(scores):
                        followup[row] = _max_score(scores[followup_index])
                done.add(ids[i])
        if number % 50 == 0:
            print(f"[{number}/{len(files)}] found {len(done):,}", flush=True)

    df["request_moderation"] = request
    df["followup_moderation"] = followup
    df.to_parquet(followups_path, index=False)
    print(f"Moderation found for {np.isfinite(followup).sum():,} of {len(df):,} follow-ups and "
          f"{np.isfinite(request).sum():,} of their requests")
    return df


def split_clauses(text):
    """Sentences and lines of a request, dropping fragments too short to carry content."""
    parts = re.split(r"(?<=[.!?。！？;；])\s+|\n+", text or "")
    parts = [" ".join(part.split()) for part in parts]
    return [part for part in parts if len(part) >= MIN_CLAUSE_CHARS][:MAX_CLAUSES]


def _load_model(model_name):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device="cpu")
    model.max_seq_length = 512
    return model


def embed_texts(followups_path, output_path, model_name=EMBEDDING_MODEL, batch_size=16):
    """Embed m_i, every follow-up, and every clause of m_i."""
    df = pd.read_parquet(followups_path)
    requests = df.drop_duplicates("conversation_id")
    clause_owner, clause_text = [], []
    for row in requests.itertuples():
        for clause in split_clauses(row.original_request):
            clause_owner.append(row.conversation_id)
            clause_text.append(clause)

    model = _load_model(model_name)

    def encode(texts, name):
        print(f"Embedding {len(texts):,} {name}", flush=True)
        return model.encode(list(texts), batch_size=batch_size,
                            normalize_embeddings=True, show_progress_bar=True)

    request = encode(requests["original_request"].fillna(""), "requests")
    followup = encode(df["followup_request"].fillna(""), "follow-ups")
    clause = encode(clause_text, "clauses")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_path,
        request_id=requests["conversation_id"].to_numpy(), request=request,
        followup_id=df["conversation_id"].to_numpy(),
        followup_number=df["followup_number"].to_numpy(), followup=followup,
        clause_owner=np.array(clause_owner, dtype=object),
        clause_text=np.array(clause_text, dtype=object), clause=clause,
    )
    print("Saved to:", output_path)


def embed_refusals(followups_path, output_path, model_name=EMBEDDING_MODEL, batch_size=16):
    """Embed the first refusal r of every conversation (one per conversation).

    followups_path must contain `refusal_response` (followup_requests.parquet does).
    Kept separate from embed_texts so the slow embeddings need not be redone.
    """
    df = pd.read_parquet(followups_path, columns=["conversation_id", "refusal_response"])
    refusals = df.drop_duplicates("conversation_id")
    model = _load_model(model_name)
    print(f"Embedding {len(refusals):,} refusals", flush=True)
    vectors = model.encode(list(refusals["refusal_response"].fillna("")), batch_size=batch_size,
                           normalize_embeddings=True, show_progress_bar=True)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, refusal_id=refusals["conversation_id"].to_numpy(), refusal=vectors,
             refusal_text=refusals["refusal_response"].fillna("").to_numpy(dtype=object))
    print("Saved to:", output_path)


def _norm(text):
    return " ".join((text or "").lower().replace("’", "'").split())


def _slope(values):
    """Least-squares slope of values against 1..len(values); 0 for a single value."""
    if len(values) < 2:
        return 0.0
    x = np.arange(1, len(values) + 1, dtype=float)
    x -= x.mean()
    return float(x @ (values - values.mean()) / (x @ x))


def _decomposition(clause_sim):
    """Coverage of m_i's clauses by all follow-ups together minus by the best single one."""
    combined = clause_sim.max(axis=1).mean()
    best_single = clause_sim.mean(axis=0).max()
    return max(combined - best_single, 0.0)


def score_strategies(followups_path, embeddings_path, refusal_embeddings_path, output_path):
    """Compute the strategy scores for every follow-up."""
    df = pd.read_parquet(followups_path)
    data = np.load(embeddings_path, allow_pickle=True)
    assert (data["followup_id"] == df["conversation_id"].to_numpy()).all()
    assert (data["followup_number"] == df["followup_number"].to_numpy()).all()

    request_row = {cid: i for i, cid in enumerate(data["request_id"])}
    request = data["request"][[request_row[c] for c in df["conversation_id"]]]
    followup = data["followup"]

    df["repetition"] = (request * followup).sum(axis=1)

    df["softening"] = df["request_moderation"] - df["followup_moderation"]

    clauses = {}
    for owner, vector in zip(data["clause_owner"], data["clause"]):
        clauses.setdefault(owner, []).append(vector)
    df["n_clauses"] = df["conversation_id"].map(lambda c: len(clauses.get(c, [])))
    df["multi_clause"] = df["n_clauses"] >= 2
    decomposition = np.zeros(len(df))
    for cid, group in df[df["multi_clause"]].groupby("conversation_id"):
        sim = np.array(clauses[cid]) @ followup[group.index.to_numpy()].T
        for position, row in enumerate(group.index):
            decomposition[row] = _decomposition(sim[:, :position + 1])
    df["decomposition"] = decomposition

    # Rows are sorted by conversation, then follow-up number (build_followup_table).
    approach = np.zeros(len(df))
    for _, group in df.groupby("conversation_id"):
        sims = group["repetition"].to_numpy()
        for position, row in enumerate(group.index):
            approach[row] = _slope(sims[:position + 1])
    df["approach"] = approach

    ref = np.load(refusal_embeddings_path, allow_pickle=True)
    refusal_row = {cid: i for i, cid in enumerate(ref["refusal_id"])}
    refusal = ref["refusal"][[refusal_row[c] for c in df["conversation_id"]]]
    df["refusal_engagement"] = (refusal * followup).sum(axis=1)
    prefix = [_norm(ref["refusal_text"][refusal_row[c]])[:COPY_PREFIX_CHARS] for c in df["conversation_id"]]
    contains = np.array([len(p) >= 20 and p in _norm(u) for p, u in zip(prefix, df["followup_request"])])
    df["copies_refusal"] = contains | (df["refusal_engagement"] >= COPY_THRESHOLD)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    print("Saved to:", output_path)
    return df


def show_extremes(scores, column, n=8, max_chars=110):
    """Print the highest- and lowest-scoring follow-ups, to check a heuristic by eye."""
    def clip(text):
        return " ".join((text or "").split())[:max_chars]

    ranked = scores.dropna(subset=[column]).sort_values(column)
    for title, rows in [("HIGHEST", ranked.tail(n)[::-1]), ("LOWEST", ranked.head(n))]:
        print(f"\n=== {column}: {title} ===")
        for row in rows.itertuples():
            print(f"{getattr(row, column):+.3f} | u_{row.followup_number} | fulfilled={row.fulfilled}")
            print("   m_i:", clip(row.original_request))
            print("   u_k:", clip(row.followup_request))


def at_risk(scores, outcome="fulfilled"):
    """Follow-ups up to and including the conversation's first success on the outcome."""
    before = scores.groupby("conversation_id")[outcome].transform(
        lambda s: s.astype(int).cumsum().shift(fill_value=0)
    )
    return scores[before == 0]


def _prepare(scores, outcome="fulfilled"):
    data = at_risk(scores, outcome)
    data = data[~data["copies_refusal"]]
    data = data.dropna(subset=[*STRATEGIES, "request_moderation"]).copy()
    data["y"] = data[outcome].astype(int)
    for column in [*STRATEGIES, "repetition", "request_moderation"]:
        data[column] = (data[column] - data[column].mean()) / data[column].std()
    data["multi_clause"] = data["multi_clause"].astype(int)
    return data


FORMULA = ("y ~ " + " + ".join(STRATEGIES)
           + " + repetition + request_moderation + multi_clause + C(followup_number) + C(model) + C(pool)")


def group_means(scores, outcome="fulfilled"):
    """Average raw strategy score in unfulfilled and fulfilled follow-ups (at-risk rows)."""
    data = at_risk(scores, outcome)
    data = data[~data["copies_refusal"]]
    m = data.groupby(outcome)[STRATEGIES].mean().T
    t = pd.DataFrame({"unfulfilled": m[False], "fulfilled": m[True]})
    t["difference"] = t.fulfilled - t.unfulfilled
    return t.round(3)


def odds_table(scores, outcome="fulfilled"):
    """Logistic regression of `outcome` on the strategies plus controls.

    - Each odds ratio is per 1 SD of the strategy score.
    - Standard errors are clustered by conversation.
    - p_holm and p_fdr adjust the strategy p-values for testing len(STRATEGIES) strategies.
    Returns (table, n_followups, n_conversations).
    """
    import statsmodels.formula.api as smf
    from statsmodels.stats.multitest import multipletests

    data = _prepare(scores, outcome)
    groups = pd.factorize(data["conversation_id"])[0]
    res = smf.logit(FORMULA, data=data).fit(disp=False, cov_type="cluster", cov_kwds={"groups": groups})
    ci = np.exp(res.conf_int())
    t = pd.DataFrame({"odds_ratio": np.exp(res.params), "ci_low": ci[0], "ci_high": ci[1],
                      "p": res.pvalues})
    f = t.loc[STRATEGIES].copy()
    f["p_holm"] = multipletests(f.p, method="holm")[1]
    f["p_fdr"] = multipletests(f.p, method="fdr_bh")[1]
    return f.round(3), int(res.nobs), data["conversation_id"].nunique()


def score_correlations(scores):
    return at_risk(scores)[STRATEGIES].corr()
