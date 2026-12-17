"""
Part B usefulness: does redaction keep conversations useful? LLM-as-judge in the style of MT-bench
(Zheng et al., 2023), as WildChat's authors used, applied per conversation instead of to a fine-tuned model.

For a stratified sample of synthetic conversations and every redaction policy available:
  1 respond  a fixed assistant (Qwen3-32B) answers the conversation as the policy left it
  2 judge    gpt-oss-120b, which did not write the conversations or the Qwen redaction, grades each answer
             against the ORIGINAL (unredacted) request:
             - single-answer grading, 1-10 (MT-bench single prompt, adapted: placeholders for personal details
               such as [NAME] are not penalised, since a redacted request cannot supply them)
             - pairwise: answer to the original vs answer to the redacted version, judged in BOTH orders; as in
               MT-bench, a verdict that flips with the order counts as a tie
  3 summary  mean score per policy (persona-free item bootstrap CI), paired change vs no redaction,
             win/tie/loss vs no redaction, by task type

Usage (MODE): respond (vLLM, Qwen) -> judge (vLLM, gpt-oss) -> summary (CPU)
Outputs: SYN/usefulness/{items.json, responses.jsonl, judgments.jsonl, usefulness_summary.json}
Env: SYN, MODE, N_ITEMS (150), POLICIES (default: every conversations_<policy>.parquet present), DRY_RUN
"""
import glob
import json
import os
import random
import re
from collections import defaultdict

import numpy as np
import pandas as pd

SYN = os.environ.get("SYN", "/scratch/svf3ct/Data_Privacy/synthetic")
MODE = os.environ.get("MODE", "summary")
N_ITEMS = int(os.environ.get("N_ITEMS", 150))
DRY_RUN = os.environ.get("DRY_RUN", "0") == "1"
OUT = os.path.join(SYN, "usefulness")
os.makedirs(OUT, exist_ok=True)
KNOWN = ["raw", "wildchat", "presidio_direct", "presidio_all", "llm", "llm_gptoss"]

SINGLE_SYS = ("Please act as an impartial judge and evaluate the quality of the response provided by an AI assistant "
              "to the user request displayed below. Your evaluation should consider factors such as the helpfulness, "
              "relevance, accuracy, depth, creativity, and level of detail of the response. Personal details in the "
              "response may appear as placeholders such as [NAME], [CITY] or <PRESIDIO_ANONYMIZED_PERSON>; do not "
              "penalize placeholders for personal details. Begin your evaluation by providing a short explanation. "
              "Be as objective as possible. Then rate the response on a scale of 1 to 10.")
SINGLE_SCHEMA = {"type": "object", "properties": {"explanation": {"type": "string"},
                                                  "rating": {"type": "integer", "minimum": 1, "maximum": 10}},
                 "required": ["explanation", "rating"], "additionalProperties": False}
PAIR_SYS = ("Please act as an impartial judge and evaluate the quality of the responses provided by two AI assistants "
            "to the user request displayed below. Choose the assistant that follows the user's instructions and "
            "answers the user's request better, considering helpfulness, relevance, accuracy, depth, creativity and "
            "level of detail. Personal details may appear as placeholders such as [NAME], [CITY] or "
            "<PRESIDIO_ANONYMIZED_PERSON>; do not penalize placeholders for personal details. Avoid any position "
            "bias: the order of the responses must not influence your decision. Do not let response length "
            "influence your evaluation. Begin with a short explanation, then give your verdict: \"A\", \"B\" or "
            "\"tie\".")
PAIR_SCHEMA = {"type": "object", "properties": {"explanation": {"type": "string"},
                                                "verdict": {"type": "string", "enum": ["A", "B", "tie"]}},
               "required": ["explanation", "verdict"], "additionalProperties": False}
RESPONDER_SYS = "You are a helpful assistant."


def conv_file(policy):
    return os.path.join(SYN, "conversations.parquet" if policy == "raw" else f"conversations_{policy}.parquet")


def policies():
    env = os.environ.get("POLICIES")
    if env:
        return env.split()
    return [p for p in KNOWN if os.path.exists(conv_file(p))]


def user_text(turns):
    users = [t["content"] for t in turns if t["role"] == "user"]
    if len(users) == 1:
        return users[0]
    return "\n\n".join(f"Message {i + 1}:\n{u}" for i, u in enumerate(users))


def load_items():
    path = os.path.join(OUT, "items.json")
    if os.path.exists(path):
        return json.load(open(path))
    df = pd.read_parquet(conv_file("raw"), columns=["conversation_hash", "planned_tier", "task_type", "gen_ok"])
    df = df[df["gen_ok"]]
    rng = random.Random(3)
    by = defaultdict(list)
    for r in df.itertuples():
        by[r.planned_tier].append({"id": r.conversation_hash, "tier": r.planned_tier, "task_type": r.task_type})
    per = N_ITEMS // max(1, len(by))
    items = []
    for t in sorted(by):
        items += rng.sample(by[t], min(per, len(by[t])))
    json.dump(items, open(path, "w"), indent=2)
    return items


def texts_for(policy, ids):
    df = pd.read_parquet(conv_file(policy), columns=["conversation_hash", "conversation"])
    m = dict(zip(df["conversation_hash"], df["conversation"]))
    return {i: user_text(list(m[i])) for i in ids if i in m}


def read_jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


# ----------------------------------------------------------------------------- 1 respond
def do_respond():
    items = load_items()
    ids = [it["id"] for it in items]
    done = {(r["id"], r["policy"]) for r in read_jsonl(os.path.join(OUT, "responses.jsonl"))}
    todo = []
    for p in policies():
        tx = texts_for(p, ids)
        todo += [(i, p, tx[i]) for i in ids if i in tx and (i, p) not in done]
    if not todo:
        print("all responses exist")
        return
    if DRY_RUN:
        answers = [f"Here is help with: {t[:60]}" for _, _, t in todo]
    else:
        from llm_io import Model, DEFAULTS
        m = Model(*DEFAULTS["qwen"])
        answers = m.chat_text(RESPONDER_SYS, [t for _, _, t in todo], max_tokens=900)
    with open(os.path.join(OUT, "responses.jsonl"), "a") as f:
        for (i, p, _), a in zip(todo, answers):
            f.write(json.dumps({"id": i, "policy": p, "response": a}) + "\n")
    print(f"wrote {len(todo)} responses for policies {policies()}")


# ----------------------------------------------------------------------------- 2 judge
def do_judge():
    items = load_items()
    ids = [it["id"] for it in items]
    orig = texts_for("raw", ids)
    resp = {(r["id"], r["policy"]): r["response"] for r in read_jsonl(os.path.join(OUT, "responses.jsonl"))}
    done = {(j["kind"], j["id"], j["policy"], j.get("order")) for j in read_jsonl(os.path.join(OUT, "judgments.jsonl"))}
    jobs = []   # (kind, id, policy, order, prompt)
    for (i, p), r in resp.items():
        if ("single", i, p, None) not in done:
            jobs.append(("single", i, p, None, f"[User request]\n{orig[i]}\n\n[The Start of Assistant's Answer]\n{r}\n[The End of Assistant's Answer]"))
        if p != "raw" and (i, "raw") in resp:
            a0 = resp[(i, "raw")]
            for order, (a, b) in (("raw_first", (a0, r)), ("redacted_first", (r, a0))):
                if ("pair", i, p, order) not in done:
                    jobs.append(("pair", i, p, order,
                                 f"[User request]\n{orig[i]}\n\n[The Start of Assistant A's Answer]\n{a}\n[The End of Assistant A's Answer]\n\n"
                                 f"[The Start of Assistant B's Answer]\n{b}\n[The End of Assistant B's Answer]"))
    if not jobs:
        print("all judgments exist")
        return
    singles = [j for j in jobs if j[0] == "single"]
    pairs = [j for j in jobs if j[0] == "pair"]
    if DRY_RUN:
        rs = [{"explanation": "dry", "rating": 7 - (j[2] != "raw")} for j in singles]
        ps = [{"explanation": "dry", "verdict": random.Random(j[1]).choice(["A", "B", "tie"])} for j in pairs]
    else:
        from llm_io import Model, DEFAULTS
        m = Model(*DEFAULTS["gptoss"])
        rs = m.ask_json(SINGLE_SYS, [j[4] for j in singles], SINGLE_SCHEMA, 600, required="rating", effort="low")
        ps = m.ask_json(PAIR_SYS, [j[4] for j in pairs], PAIR_SCHEMA, 600, required="verdict", effort="low")
    with open(os.path.join(OUT, "judgments.jsonl"), "a") as f:
        for j, r in zip(singles, rs):
            f.write(json.dumps({"kind": "single", "id": j[1], "policy": j[2], "order": None,
                                "rating": (r or {}).get("rating"), "explanation": (r or {}).get("explanation", "")[:800]}) + "\n")
        for j, r in zip(pairs, ps):
            f.write(json.dumps({"kind": "pair", "id": j[1], "policy": j[2], "order": j[3],
                                "verdict": (r or {}).get("verdict"), "explanation": (r or {}).get("explanation", "")[:800]}) + "\n")
    print(f"judged {len(singles)} single answers and {len(pairs)} pairwise orders")


# ----------------------------------------------------------------------------- 3 summary
def boot_ci(vals, b=2000, seed=11):
    vals = np.array([v for v in vals if v is not None], dtype=float)
    if len(vals) == 0:
        return None
    rng = np.random.default_rng(seed)
    means = [rng.choice(vals, size=len(vals), replace=True).mean() for _ in range(b)]
    return [round(float(np.percentile(means, 2.5)), 2), round(float(np.percentile(means, 97.5)), 2)]


def do_summary():
    items = {it["id"]: it for it in load_items()}
    js = read_jsonl(os.path.join(OUT, "judgments.jsonl"))
    single = {(j["id"], j["policy"]): j["rating"] for j in js if j["kind"] == "single" and isinstance(j.get("rating"), int)}
    pair = defaultdict(dict)
    for j in js:
        if j["kind"] == "pair" and j.get("verdict") in ("A", "B", "tie"):
            pair[(j["id"], j["policy"])][j["order"]] = j["verdict"]

    def parts(v):     # result for the REDACTED answer in each order
        return ({"B": "win", "A": "loss", "tie": "tie"}[v["raw_first"]],
                {"A": "win", "B": "loss", "tie": "tie"}[v["redacted_first"]])

    def outcome(v):   # a verdict that flips with the order counts as a tie (MT-bench convention)
        a, b = parts(v)
        return a if a == b else "tie"

    words = {"raw": 100.0}
    for f in glob.glob(os.path.join(SYN, "redaction_summary_*.json")):
        if "mosaic" in f:
            continue
        for k, v in json.load(open(f)).items():
            words[k] = v.get("user_words_kept_pct")
    pols = [p for p in KNOWN if any(k[1] == p for k in single)]
    out = {"n_items": len(items), "judge": "gpt-oss-120b", "responder": "Qwen3-32B", "policies": {}, "by_task_type": {}}
    for p in pols:
        r = [single[(i, p)] for i in items if (i, p) in single]
        diffs = [single[(i, p)] - single[(i, "raw")] for i in items if (i, p) in single and (i, "raw") in single]
        res = {"n": len(r), "words_kept_pct": words.get(p), "mean_rating": round(float(np.mean(r)), 2) if r else None,
               "rating_ci": boot_ci(r)}
        if p != "raw":
            oc = [outcome(v) for k, v in pair.items() if k[1] == p and len(v) == 2]
            n = len(oc)
            res.update({"mean_change_vs_raw": round(float(np.mean(diffs)), 2) if diffs else None,
                        "change_ci": boot_ci(diffs),
                        "pairwise_n": n,
                        "win_pct": round(100 * oc.count("win") / n, 1) if n else None,
                        "tie_pct": round(100 * oc.count("tie") / n, 1) if n else None,
                        "loss_pct": round(100 * oc.count("loss") / n, 1) if n else None,
                        "order_inconsistent_pct": round(100 * sum(1 for k, v in pair.items() if k[1] == p and len(v) == 2
                                                                  and parts(v)[0] != parts(v)[1]) / n, 1) if n else None})
        out["policies"][p] = res
    tasks = sorted({it["task_type"] for it in items.values()})
    for t in tasks:
        ids_t = [i for i, it in items.items() if it["task_type"] == t]
        out["by_task_type"][t] = {p: round(float(np.mean([single[(i, p)] for i in ids_t if (i, p) in single])), 2)
                                  for p in pols if any((i, p) in single for i in ids_t)}
        out["by_task_type"][t]["n"] = len(ids_t)
    json.dump(out, open(os.path.join(OUT, "usefulness_summary.json"), "w"), indent=2)
    print(f"{'policy':16s} {'words kept':>10s} {'score 1-10':>12s} {'change':>8s}   win/tie/loss vs raw")
    for p, r in out["policies"].items():
        wtl = "" if p == "raw" else f"{r['win_pct']}/{r['tie_pct']}/{r['loss_pct']}"
        print(f"{p:16s} {str(r['words_kept_pct']):>10s} {str(r['mean_rating']):>6s} {str(r['rating_ci']):>14s} "
              f"{str(r.get('mean_change_vs_raw', '')):>8s}   {wtl}")


if __name__ == "__main__":
    {"respond": do_respond, "judge": do_judge, "summary": do_summary}[MODE]()
