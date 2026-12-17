"""
Part B statistics on existing attack results (CPU only, no reruns).

1. Bootstrap CIs for the headline numbers (cluster bootstrap over personas, because one persona's conversations
   are not independent): per-tier top-1 accuracy and recall at 90% precision, single and grouped.
2. RQ4 population estimate with a 95% interval: Part A tier shares (multinomial resampling) x Part B per-tier
   rates (persona bootstrap); threshold for "confident" re-chosen inside every resample. Also with Part A
   as-labeled shares as an upper-bound sensitivity.
3. Paired grouping test, per persona with >= 2 conversations:
   (a) grouped correct vs ANY single conversation correct (generous to single) -> exact McNemar
   (b) grouped correct vs the persona's mean single accuracy -> sign test
   (c) same for confident links (confidence >= CONF)
4. Tier trend: Cochran-Armitage test of correct ~ tier (weak < moderate < strong), single setting.
5. Attacker comparison on the same items: exact McNemar for top-1, bootstrap difference in recall at 90% precision.

Output: SYN/stats.json        Env: SYN, AGG (Part A aggregates), B (2000), CONF (80)
"""
import json
import math
import os
import random
from collections import defaultdict

import numpy as np

SYN = os.environ.get("SYN", "/scratch/svf3ct/Data_Privacy/synthetic")
AGG = os.environ.get("AGG", "/scratch/svf3ct/Data_Privacy/aggregates")
B = int(os.environ.get("B", 2000))
CONF = int(os.environ.get("CONF", 80))
ATTACKERS = [a for a in ["bm25", "qwen", "gptoss"] if os.path.exists(os.path.join(SYN, "attacks", f"{a}.jsonl"))]
TIERS = ["strong", "moderate", "weak"]
US_EN = 497300
rng = np.random.default_rng(2026)

# Part A tier counts (corrected and as-labeled)
PART_A = {"corrected": {"n": 9264, "strong": 125, "moderate": 60, "weak": 215},
          "as_labeled": {"n": 9997, "strong": 261, "moderate": 49, "weak": 231}}
try:
    adj = json.load(open(os.path.join(AGG, "A4", "a4_adjusted.json")))
    c = adj["corrected"]["tiers"]
    PART_A["corrected"] = {"n": adj["corrected"]["n"], **{t: c[t]["k"] for t in TIERS}}
    r = adj["reported"]["tiers"]
    PART_A["as_labeled"] = {"n": adj["n"], **{t: r[t]["k"] for t in TIERS}}
except Exception:  # noqa: BLE001
    pass


# ----------------------------------------------------------------------------- load
def load(path):
    return [json.loads(l) for l in open(path) if l.strip()]


ckey = {k["doc_id"]: k["entity_id"] for k in load(os.path.join(SYN, "corpus_key.jsonl"))}
ikey = {k["item_id"]: k for k in load(os.path.join(SYN, "attack_items_key.jsonl"))}
rows = {}          # attacker -> list of item dicts
for a in ATTACKERS:
    out = []
    for r in load(os.path.join(SYN, "attacks", f"{a}.jsonl")):
        k = ikey[r["item_id"]]
        first = r["pred_doc_ids"][0] if r["pred_doc_ids"] else None
        out.append({"item_id": r["item_id"], "persona": k["persona_id"], "setting": k["setting"], "tier": k["tier"],
                    "pred": first is not None, "correct": int(first is not None and ckey.get(first) == k["persona_id"]),
                    "conf": int(r.get("confidence", 0))})
    rows[a] = out


# ----------------------------------------------------------------------------- helpers
def recall_at_p(items, target=0.9):
    n = len(items)
    if n == 0:
        return float("nan")
    preds = sorted([r for r in items if r["pred"]], key=lambda r: -r["conf"])
    best, k = 0.0, 0
    for i, r in enumerate(preds, 1):
        k += r["correct"]
        if k / i >= target:
            best = max(best, k / n)
    return best


def acc(items):
    return float(np.mean([r["correct"] for r in items])) if items else float("nan")


def ci(vals):
    v = np.array([x for x in vals if not math.isnan(x)])
    if len(v) == 0:
        return None
    return [round(100 * float(np.percentile(v, 2.5)), 1), round(100 * float(np.percentile(v, 97.5)), 1)]


def cluster_resample(items):
    """Resample personas with replacement; return the items of the drawn personas."""
    by = defaultdict(list)
    for r in items:
        by[r["persona"]].append(r)
    keys = list(by)
    draw = rng.choice(len(keys), size=len(keys), replace=True)
    out = []
    for i in draw:
        out.extend(by[keys[i]])
    return out


def mcnemar_exact(b, c):
    b, c = int(b), int(c)          # numpy ints overflow in 2 ** n for n > 62
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def sign_test(diffs):
    pos = sum(d > 0 for d in diffs)
    neg = sum(d < 0 for d in diffs)
    return pos, neg, mcnemar_exact(pos, neg)


def cochran_armitage(items):
    """Trend in proportion correct across ordered tiers (weak=0, moderate=1, strong=2)."""
    score = {"weak": 0, "moderate": 1, "strong": 2}
    x = np.array([score[r["tier"]] for r in items if r["tier"] in score], dtype=float)
    y = np.array([r["correct"] for r in items if r["tier"] in score], dtype=float)
    n, p = len(y), y.mean()
    t = np.sum(x * (y - p))
    var = p * (1 - p) * (np.sum(x ** 2) - np.sum(x) ** 2 / n)
    z = t / math.sqrt(var) if var > 0 else float("nan")
    return {"z": round(float(z), 2), "p_two_sided": float(f"{math.erfc(abs(z) / math.sqrt(2)):.2e}")}


# ----------------------------------------------------------------------------- 1. headline CIs
out = {"B": B, "conf_threshold": CONF, "part_a": PART_A, "headline": {}, "rq4": {}, "grouping": {}, "trend": {},
       "attacker_comparison": {}}
for a in ATTACKERS:
    res = {}
    for setting in ["single", "grouped"]:
        S = [r for r in rows[a] if r["setting"] == setting]
        if not S:
            continue
        boots = defaultdict(list)
        for _ in range(B):
            R = cluster_resample(S)
            for t in TIERS + ["all"]:
                sub = R if t == "all" else [r for r in R if r["tier"] == t]
                boots[f"acc_{t}"].append(acc(sub))
                boots[f"r90_{t}"].append(recall_at_p(sub))
        blk = {}
        for t in TIERS + ["all"]:
            sub = S if t == "all" else [r for r in S if r["tier"] == t]
            if not sub:
                continue
            blk[t] = {"n": len(sub),
                      "top1_pct": round(100 * acc(sub), 1), "top1_ci": ci(boots[f"acc_{t}"]),
                      "recall90_pct": round(100 * recall_at_p(sub), 1), "recall90_ci": ci(boots[f"r90_{t}"])}
        res[setting] = blk
    out["headline"][a] = res


# ----------------------------------------------------------------------------- 2. RQ4 with intervals
def rq4_point(single, shares, metric):
    tot = 0.0
    for t in TIERS:
        sub = [r for r in single if r["tier"] == t]
        rate = acc(sub) if metric == "top1" else recall_at_p(sub)
        if not math.isnan(rate):
            tot += shares[t] * rate
    return tot


for a in ATTACKERS:
    single = [r for r in rows[a] if r["setting"] == "single"]
    res = {}
    for label, cnt in PART_A.items():
        n = cnt["n"]
        probs = [cnt[t] / n for t in TIERS]
        shares = dict(zip(TIERS, probs))
        blk = {}
        for metric in ["top1", "confident90"]:
            point = rq4_point(single, shares, metric)
            draws = []
            for _ in range(B):
                m = rng.multinomial(n, probs + [1 - sum(probs)])[:3] / n
                draws.append(rq4_point(cluster_resample(single), dict(zip(TIERS, m)), metric))
            lo, hi = np.percentile(draws, [2.5, 97.5])
            blk[metric] = {"pct": round(100 * point, 2), "ci_pct": [round(100 * lo, 2), round(100 * hi, 2)],
                           "us_english_count": round(US_EN * point), "count_ci": [round(US_EN * lo), round(US_EN * hi)]}
        res[label] = blk
    out["rq4"][a] = res


# ----------------------------------------------------------------------------- 3. paired grouping test
for a in ATTACKERS:
    by = defaultdict(lambda: {"single": [], "grouped": None})
    for r in rows[a]:
        if r["setting"] == "single":
            by[r["persona"]]["single"].append(r)
        else:
            by[r["persona"]]["grouped"] = r
    pairs = [(v["grouped"], v["single"]) for v in by.values() if v["grouped"] and v["single"]]

    def compare(is_hit):
        b = sum(1 for g, s in pairs if not is_hit(g) and any(is_hit(x) for x in s))   # single only
        c = sum(1 for g, s in pairs if is_hit(g) and not any(is_hit(x) for x in s))   # grouped only
        both = sum(1 for g, s in pairs if is_hit(g) and any(is_hit(x) for x in s))
        diffs = [is_hit(g) - np.mean([is_hit(x) for x in s]) for g, s in pairs]
        pos, neg, p_sign = sign_test(diffs)
        return {"personas": len(pairs), "grouped_hit_pct": round(100 * np.mean([is_hit(g) for g, _ in pairs]), 1),
                "any_single_hit_pct": round(100 * np.mean([any(is_hit(x) for x in s) for _, s in pairs]), 1),
                "mean_single_hit_pct": round(100 * np.mean([np.mean([is_hit(x) for x in s]) for _, s in pairs]), 1),
                "both": both, "only_any_single": b, "only_grouped": c,
                "mcnemar_vs_any_single_p": float(f"{mcnemar_exact(b, c):.3g}"),
                "sign_test_vs_mean_single": {"grouped_better": pos, "single_better": neg, "p": float(f"{p_sign:.3g}")}}

    # "union" personas: grouped tier is strong but no single conversation was strong
    union = [(g, s) for g, s in pairs if g["tier"] == "strong" and all(x["tier"] != "strong" for x in s)]
    out["grouping"][a] = {
        "top1": compare(lambda r: r["correct"]),
        f"confident_ge{CONF}": compare(lambda r: int(r["correct"] and r["conf"] >= CONF)),
        "union_strong_only_from_combining": {"personas": len(union),
                                             "grouped_correct": sum(g["correct"] for g, _ in union)},
    }


# ----------------------------------------------------------------------------- 4. tier trend
for a in ATTACKERS:
    out["trend"][a] = cochran_armitage([r for r in rows[a] if r["setting"] == "single"])


# ----------------------------------------------------------------------------- 5. attacker comparison
for i, a1 in enumerate(ATTACKERS):
    for a2 in ATTACKERS[i + 1:]:
        for setting in ["single", "grouped"]:
            m1 = {r["item_id"]: r for r in rows[a1] if r["setting"] == setting}
            m2 = {r["item_id"]: r for r in rows[a2] if r["setting"] == setting}
            ids = sorted(set(m1) & set(m2))
            blk = {}
            for t in ["all", "strong"]:
                sel = [x for x in ids if t == "all" or m1[x]["tier"] == t]
                b = sum(1 for x in sel if m1[x]["correct"] and not m2[x]["correct"])
                c = sum(1 for x in sel if m2[x]["correct"] and not m1[x]["correct"])
                personas = sorted({m1[x]["persona"] for x in sel})
                diffs = []
                by1 = defaultdict(list)
                for x in sel:
                    by1[m1[x]["persona"]].append(x)
                for _ in range(B):
                    draw = rng.choice(len(personas), size=len(personas), replace=True)
                    xs = [x for j in draw for x in by1[personas[j]]]
                    diffs.append(recall_at_p([m2[x] for x in xs]) - recall_at_p([m1[x] for x in xs]))
                blk[t] = {"n": len(sel), f"{a1}_only_correct": b, f"{a2}_only_correct": c,
                          "mcnemar_top1_p": float(f"{mcnemar_exact(b, c):.3g}"),
                          f"recall90_diff_{a2}_minus_{a1}_pct": round(100 * (recall_at_p([m2[x] for x in sel]) - recall_at_p([m1[x] for x in sel])), 1),
                          "recall90_diff_ci": ci(diffs)}
            out["attacker_comparison"][f"{a1}_vs_{a2}_{setting}"] = blk

def _py(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    raise TypeError(type(o))


json.dump(out, open(os.path.join(SYN, "stats.json"), "w"), indent=2, default=_py)
print(json.dumps(out, indent=2, default=_py))
