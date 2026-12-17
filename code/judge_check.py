"""Manual validation of the usefulness LLM judge (synthetic data only, safe to read anywhere).

MODE=sample  Draw a blind, stratified sample of pairwise judgments (6 per redaction policy, seed 5).
             Writes SYN/usefulness/judge_check.md (what you read) and judge_check.csv (where you answer).
             Each item shows the original user request and two answers labelled X and Y in random order;
             you are NOT told which answer came from the redacted conversation, or what the judge said.
             Fill the column `your_verdict` with X, Y or tie.
MODE=score   Compare your verdicts with the judge's (both-order, flip = tie) and print agreement, Cohen's kappa
             and the position-swap inconsistency rate per policy.
"""
import csv
import json
import math
import os
import random
from collections import Counter, defaultdict

SYN = os.environ.get("SYN", "/scratch/svf3ct/Data_Privacy/synthetic")
MODE = os.environ.get("MODE", "sample")
PER_POLICY = int(os.environ.get("PER_POLICY", 6))
OUT = os.path.join(SYN, "usefulness")
POLS = ["wildchat", "presidio_direct", "presidio_all", "llm", "llm_gptoss"]


def read_jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def judge_outcomes():
    pair = defaultdict(dict)
    for j in read_jsonl(os.path.join(OUT, "judgments.jsonl")):
        if j["kind"] == "pair" and j.get("verdict") in ("A", "B", "tie"):
            pair[(j["id"], j["policy"])][j["order"]] = j["verdict"]
    res = {}
    for k, v in pair.items():
        if len(v) != 2:
            continue
        a = {"B": "redacted", "A": "raw", "tie": "tie"}[v["raw_first"]]
        b = {"A": "redacted", "B": "raw", "tie": "tie"}[v["redacted_first"]]
        res[k] = {"outcome": a if a == b else "tie", "inconsistent": a != b}
    return res


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(100 * (c - h), 1), round(100 * (c + h), 1))


def sample():
    import usefulness as U   # reuses the same text loading as the evaluation
    outs = judge_outcomes()
    resp = {(r["id"], r["policy"]): r["response"] for r in read_jsonl(os.path.join(OUT, "responses.jsonl"))}
    rng = random.Random(5)
    chosen = []
    for p in POLS:
        keys = sorted(k for k in outs if k[1] == p and (k[0], "raw") in resp and k in resp)
        chosen += rng.sample(keys, min(PER_POLICY, len(keys)))
    rng.shuffle(chosen)
    orig = U.texts_for("raw", sorted({k[0] for k in chosen}))
    md, rows = ["# Judge check: for each item, which answer serves the request better? (X, Y or tie)\n",
                "Placeholders such as [NAME] are not a flaw. Judge helpfulness, relevance, accuracy and detail.\n"], []
    for n, (i, p) in enumerate(chosen, 1):
        x_is_redacted = rng.random() < 0.5
        x, y = (resp[(i, p)], resp[(i, "raw")]) if x_is_redacted else (resp[(i, "raw")], resp[(i, p)])
        md += [f"\n---\n## Item {n}\n\n**Request**\n\n{orig[i]}\n\n**Answer X**\n\n{x}\n\n**Answer Y**\n\n{y}\n"]
        rows.append({"item": n, "id": i, "policy": p, "x_is_redacted": int(x_is_redacted), "your_verdict": ""})
    open(os.path.join(OUT, "judge_check.md"), "w").write("\n".join(md))
    with open(os.path.join(OUT, "judge_check.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} items to {OUT}/judge_check.md; answer in judge_check.csv (column your_verdict)")


def score():
    outs = judge_outcomes()
    rows = list(csv.DictReader(open(os.path.join(OUT, "judge_check.csv"))))
    pairs = []
    for r in rows:
        v = r["your_verdict"].strip().lower()
        if v not in ("x", "y", "tie"):
            continue
        xr = r["x_is_redacted"] == "1"
        mine = "tie" if v == "tie" else ("redacted" if (v == "x") == xr else "raw")
        pairs.append((mine, outs[(r["id"], r["policy"])]["outcome"], r["policy"]))
    n = len(pairs)
    agree = sum(a == b for a, b, _ in pairs)
    cats = ["raw", "tie", "redacted"]
    ca, cb = Counter(a for a, _, _ in pairs), Counter(b for _, b, _ in pairs)
    pe = sum(ca[c] * cb[c] for c in cats) / (n * n) if n else 0
    po = agree / n if n else 0
    kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    print(f"manual check: {agree}/{n} agree = {100 * po:.1f}% (95% CI {wilson(agree, n)}), Cohen's kappa {kappa:.2f}")
    print("confusion (you -> judge):", dict(Counter((a, b) for a, b, _ in pairs)))
    for p in POLS:
        ks = [v for k, v in outs.items() if k[1] == p]
        inc = sum(v["inconsistent"] for v in ks)
        print(f"  {p:16s} position-swap inconsistent {inc}/{len(ks)} = {100 * inc / max(1, len(ks)):.1f}%")
    json.dump({"n": n, "agree": agree, "agree_pct": round(100 * po, 1), "agree_ci": wilson(agree, n),
               "kappa": round(kappa, 3)}, open(os.path.join(OUT, "judge_check_summary.json"), "w"), indent=2)


if __name__ == "__main__":
    sample() if MODE == "sample" else score()
