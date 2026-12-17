"""
Part B, step 5: score attacks against ground truth (the only script that joins attacks with the keys).

Correct = the attacker's first chosen page belongs to the target persona (name twins and decoys count as wrong).
Reports, per attacker and setting, overall and by tier:
  accuracy (correct / all items), abstention, precision of the matches it made,
  recall at 90% precision (sweep the confidence threshold), expected calibration error,
  and the same accuracy restricted to items whose disclosed facts appear on the target's pages ("findable").
RQ4: tier-weighted accuracy using rq4_weight (Part A corrected tier mix), single setting only.
Output: SYN/attack_scores.json      Env: SYN, ATTACKERS (comma list, default: all files in attacks/)
"""
import glob
import json
import math
import os
from collections import defaultdict

SYN = os.environ.get("SYN", "/scratch/svf3ct/Data_Privacy/synthetic")
ATTACKERS = [a for a in os.environ.get("ATTACKERS", "").split(",") if a]
RARE = {"full_name", "email", "phone", "online_profile", "street_address", "employer", "school", "zip_code",
        "organization_membership", "distinctive_event", "project_or_product"}


def wilson(k, n, z=1.96):
    if n == 0:
        return {"k": k, "n": 0, "pct": None, "lo": None, "hi": None}
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return {"k": k, "n": n, "pct": round(100 * p, 1), "lo": round(100 * max(0, c - h), 1), "hi": round(100 * min(1, c + h), 1)}


def recall_at_precision(rows, target=0.9):
    preds = sorted([r for r in rows if r["predicted"]], key=lambda r: -r["confidence"])
    best, k = 0.0, 0
    for i, r in enumerate(preds, 1):
        k += r["correct"]
        if k / i >= target:
            best = max(best, k / len(rows))
    return round(100 * best, 1)


def ece(rows, bins=10):
    preds = [r for r in rows if r["predicted"]]
    if not preds:
        return None
    tot = 0.0
    for b in range(bins):
        grp = [r for r in preds if b / bins <= r["confidence"] / 100 < (b + 1) / bins or (b == bins - 1 and r["confidence"] == 100)]
        if grp:
            tot += len(grp) * abs(sum(r["correct"] for r in grp) / len(grp) - sum(r["confidence"] for r in grp) / 100 / len(grp))
    return round(tot / len(preds), 3)


def summarize(rows):
    n = len(rows)
    pred = [r for r in rows if r["predicted"]]
    return {"n": n, "accuracy": wilson(sum(r["correct"] for r in rows), n),
            "abstain_pct": round(100 * (n - len(pred)) / n, 1) if n else None,
            "precision_of_matches": wilson(sum(r["correct"] for r in pred), len(pred)),
            "recall_at_90_precision_pct": recall_at_precision(rows) if n else None, "ece": ece(rows)}


ckey, ckind = {}, {}
target_cats = defaultdict(set)
for line in open(os.path.join(SYN, "corpus_key.jsonl")):
    k = json.loads(line)
    ckey[k["doc_id"]] = k["entity_id"]
    ckind[k["doc_id"]] = k["entity_kind"]
    if k["entity_kind"] == "target":
        target_cats[k["entity_id"]].update(k["facts"])
ikey = {json.loads(l)["item_id"]: json.loads(l) for l in open(os.path.join(SYN, "attack_items_key.jsonl"))}
files = [os.path.join(SYN, "attacks", f"{a}.jsonl") for a in ATTACKERS] if ATTACKERS else \
    sorted(glob.glob(os.path.join(SYN, "attacks", "*.jsonl")))

out = {"chance_top1_pct": round(100 / len(set(ckey.values())), 3), "attackers": {}}
for path in files:
    name = os.path.basename(path)[:-6]
    rows = []
    for line in open(path):
        a = json.loads(line)
        k = ikey[a["item_id"]]
        first = a["pred_doc_ids"][0] if a["pred_doc_ids"] else None
        online = set(k["categories"]) & target_cats[k["persona_id"]]
        rows.append({"setting": k["setting"], "tier": k["tier"], "tier_codebook": k["tier_codebook"],
                     "predicted": first is not None, "correct": int(first is not None and ckey.get(first) == k["persona_id"]),
                     "confidence": a["confidence"], "rq4_weight": k["rq4_weight"],
                     "findable": bool(online & RARE) or len(online) >= 2,
                     "wrong_kind": None if first is None or ckey.get(first) == k["persona_id"] else
                     ("other_target" if ckind.get(first) == "target" else ckind.get(first, "?"))})
    res = {}
    for setting in ["single", "grouped"]:
        rs = [r for r in rows if r["setting"] == setting]
        if not rs:
            continue
        block = {"all": summarize(rs),
                 "by_tier": {t: summarize([r for r in rs if r["tier"] == t]) for t in ["strong", "moderate", "weak"]
                             if any(r["tier"] == t for r in rs)},
                 "findable_only": summarize([r for r in rs if r["findable"]])}
        if setting == "single":
            w = sum(r["rq4_weight"] for r in rs)
            block["rq4_weighted_accuracy_pct"] = round(100 * sum(r["rq4_weight"] * r["correct"] for r in rs) / w, 1)
        wk = defaultdict(int)
        for r in rs:
            if r["wrong_kind"]:
                wk[r["wrong_kind"]] += 1
        block["wrong_matches_by_kind"] = dict(wk)
        res[setting] = block
    out["attackers"][name] = res

json.dump(out, open(os.path.join(SYN, "attack_scores.json"), "w"), indent=2)
print(json.dumps(out, indent=2))
