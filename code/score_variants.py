"""
Score redaction counterfactuals and the mosaic condition (CPU).

Redaction (same items as the main run, conversations redacted by each policy):
  raw (no redaction, = main run) | wildchat | presidio_direct | presidio_all | llm (Qwen redactor) | llm_gptoss
  per attacker x setting: top-1 and recall at 90% precision with persona-bootstrap CIs; paired change vs raw
  (exact McNemar on top-1; bootstrap CI of the recall@90P difference); utility = share of user words kept.
Mosaic (50 personas, 3 conversations each, each weak alone, moderate together):
  single vs grouped, paired per persona: grouped vs any single (McNemar), grouped vs mean single (sign test).

Output: SYN/variants.json and a printed table.   Env: SYN, B (2000), ATTACKERS ("gptoss bm25 qwen")
"""
import json
import math
import os
from collections import defaultdict

import numpy as np

SYN = os.environ.get("SYN", "/scratch/svf3ct/Data_Privacy/synthetic")
B = int(os.environ.get("B", 2000))
ATTACKERS = os.environ.get("ATTACKERS", "gptoss bm25 qwen").split()
POLICIES = ["raw", "wildchat", "presidio_direct", "presidio_all", "llm", "llm_gptoss"]
TIERS = ["all", "strong", "moderate", "weak"]
rng = np.random.default_rng(7)


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def rows_for(attack_file, key_file, ckey_file):
    if not (os.path.exists(attack_file) and os.path.exists(key_file) and os.path.exists(ckey_file)):
        return None
    ckey = {k["doc_id"]: k["entity_id"] for k in load(ckey_file)}
    ikey = {k["item_id"]: k for k in load(key_file)}
    out = []
    for r in load(attack_file):
        k = ikey[r["item_id"]]
        first = r["pred_doc_ids"][0] if r["pred_doc_ids"] else None
        out.append({"item_id": r["item_id"], "persona": k["persona_id"], "setting": k["setting"], "tier": k["tier"],
                    "pred": first is not None, "correct": int(first is not None and ckey.get(first) == k["persona_id"]),
                    "conf": int(r.get("confidence", 0))})
    return out


def recall_at_p(items, target=0.9):
    if not items:
        return float("nan")
    preds = sorted([r for r in items if r["pred"]], key=lambda r: -r["conf"])
    best, k = 0.0, 0
    for i, r in enumerate(preds, 1):
        k += r["correct"]
        if k / i >= target:
            best = max(best, k / len(items))
    return best


def acc(items):
    return float(np.mean([r["correct"] for r in items])) if items else float("nan")


def boot(items, fn, b=B):
    by = defaultdict(list)
    for r in items:
        by[r["persona"]].append(r)
    keys = list(by)
    vals = []
    for _ in range(b):
        draw = rng.choice(len(keys), size=len(keys), replace=True)
        vals.append(fn([x for j in draw for x in by[keys[j]]]))
    v = np.array([x for x in vals if not math.isnan(x)])
    return [round(100 * float(np.percentile(v, 2.5)), 1), round(100 * float(np.percentile(v, 97.5)), 1)] if len(v) else None


def mcnemar(b, c):
    b, c = int(b), int(c)          # numpy ints overflow in 2 ** n for n > 62
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def summarize(items):
    out = {}
    for setting in ["single", "grouped"]:
        S = [r for r in items if r["setting"] == setting]
        for t in TIERS:
            sub = S if t == "all" else [r for r in S if r["tier"] == t]
            if not sub:
                continue
            pred = [r for r in sub if r["pred"]]
            out[f"{setting}/{t}"] = {"n": len(sub), "top1": round(100 * acc(sub), 1), "top1_ci": boot(sub, acc),
                                     "recall90": round(100 * recall_at_p(sub), 1), "recall90_ci": boot(sub, recall_at_p),
                                     "precision": round(100 * np.mean([r["correct"] for r in pred]), 1) if pred else None}
    return out


def paired_change(base, pol):
    """Same item ids; policy minus raw."""
    mb = {r["item_id"]: r for r in base}
    res = {}
    for setting in ["single", "grouped"]:
        for t in ["all", "strong"]:
            ids = [i for i, r in mb.items() if r["setting"] == setting and (t == "all" or r["tier"] == t)]
            mp = {r["item_id"]: r for r in pol}
            ids = [i for i in ids if i in mp]
            if not ids:
                continue
            lost = sum(1 for i in ids if mb[i]["correct"] and not mp[i]["correct"])
            gained = sum(1 for i in ids if mp[i]["correct"] and not mb[i]["correct"])
            pairs = [(mb[i], mp[i]) for i in ids]
            by = defaultdict(list)
            for p in pairs:
                by[p[0]["persona"]].append(p)
            keys = list(by)
            diffs = []
            for _ in range(B):
                draw = rng.choice(len(keys), size=len(keys), replace=True)
                ps = [p for j in draw for p in by[keys[j]]]
                diffs.append(recall_at_p([p[1] for p in ps]) - recall_at_p([p[0] for p in ps]))
            res[f"{setting}/{t}"] = {"n": len(ids), "lost": lost, "gained": gained, "mcnemar_p": float(f"{mcnemar(lost, gained):.3g}"),
                                     "top1_change": round(100 * (acc([p[1] for p in pairs]) - acc([p[0] for p in pairs])), 1),
                                     "recall90_change": round(100 * (recall_at_p([p[1] for p in pairs]) - recall_at_p([p[0] for p in pairs])), 1),
                                     "recall90_change_ci": [round(100 * float(np.percentile(diffs, 2.5)), 1),
                                                            round(100 * float(np.percentile(diffs, 97.5)), 1)]}
    return res


def grouping_test(items):
    by = defaultdict(lambda: {"single": [], "grouped": None})
    for r in items:
        if r["setting"] == "single":
            by[r["persona"]]["single"].append(r)
        else:
            by[r["persona"]]["grouped"] = r
    pairs = [(v["grouped"], v["single"]) for v in by.values() if v["grouped"] and v["single"]]
    if not pairs:
        return None

    def comp(hit):
        b = sum(1 for g, s in pairs if not hit(g) and any(hit(x) for x in s))
        c = sum(1 for g, s in pairs if hit(g) and not any(hit(x) for x in s))
        d = [hit(g) - np.mean([hit(x) for x in s]) for g, s in pairs]
        pos, neg = sum(x > 0 for x in d), sum(x < 0 for x in d)
        return {"personas": len(pairs), "grouped_pct": round(100 * np.mean([hit(g) for g, _ in pairs]), 1),
                "any_single_pct": round(100 * np.mean([any(hit(x) for x in s) for _, s in pairs]), 1),
                "mean_single_pct": round(100 * np.mean([np.mean([hit(x) for x in s]) for _, s in pairs]), 1),
                "only_any_single": b, "only_grouped": c, "mcnemar_p": float(f"{mcnemar(b, c):.3g}"),
                "sign_grouped_better": pos, "sign_single_better": neg, "sign_p": float(f"{mcnemar(pos, neg):.3g}")}
    return {"top1": comp(lambda r: r["correct"]), "confident_ge80": comp(lambda r: int(r["correct"] and r["conf"] >= 80))}


utility = {"raw": {"user_words_kept_pct": 100.0, "changed_pct": 0.0}}
for f in ["redaction_summary_presidio.json", "redaction_summary_llm.json", "redaction_summary_llm_gptoss.json"]:
    p = os.path.join(SYN, f)
    if os.path.exists(p):
        for k, v in json.load(open(p)).items():
            utility[k] = {"user_words_kept_pct": v["user_words_kept_pct"], "changed_pct": v["changed_pct"]}

out = {"redaction": {}, "redaction_change_vs_raw": {}, "utility": utility, "mosaic": {}}
for a in ATTACKERS:
    base = rows_for(os.path.join(SYN, "attacks", f"{a}.jsonl"), os.path.join(SYN, "attack_items_key.jsonl"),
                    os.path.join(SYN, "corpus_key.jsonl"))
    for pol in POLICIES:
        tag = "" if pol == "raw" else f"_{pol}"
        items = base if pol == "raw" else rows_for(os.path.join(SYN, "attacks", f"{a}{tag}.jsonl"),
                                                   os.path.join(SYN, f"attack_items_key{tag}.jsonl"),
                                                   os.path.join(SYN, "corpus_key.jsonl"))
        if items is None:
            continue
        out["redaction"].setdefault(a, {})[pol] = summarize(items)
        if pol != "raw" and base:
            out["redaction_change_vs_raw"].setdefault(a, {})[pol] = paired_change(base, items)
    for mtag, ckf in [t.split(":") for t in os.environ.get(
            "MOSAIC_TAGS", "_mosaic:corpus_key_mosaic.jsonl _mosaicall:corpus_key_mosaic2.jsonl").split()]:
        mos = rows_for(os.path.join(SYN, "attacks", f"{a}{mtag}.jsonl"), os.path.join(SYN, f"attack_items_key{mtag}.jsonl"),
                       os.path.join(SYN, ckf))
        if mos:
            out.setdefault("mosaic_by_set", {}).setdefault(mtag, {})[a] = {
                "summary": summarize(mos), "grouping": grouping_test(mos),
                "main_study_weak_single_top1": out["redaction"].get(a, {}).get("raw", {}).get("single/weak", {}).get("top1")}
            if mtag == "_mosaic":
                out["mosaic"][a] = out["mosaic_by_set"][mtag][a]


def _py(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    raise TypeError(type(o))


json.dump(out, open(os.path.join(SYN, "variants.json"), "w"), indent=2, default=_py)

print("REDACTION (single/strong and grouped/strong: top-1 | recall@90P) and utility")
for a, pols in out["redaction"].items():
    for pol, s in pols.items():
        u = utility.get(pol, {})
        ss, gs = s.get("single/strong", {}), s.get("grouped/strong", {})
        print(f"  {a:6s} {pol:15s} words kept {u.get('user_words_kept_pct', '?'):>5}%  "
              f"single strong {ss.get('top1')} {ss.get('top1_ci')} | {ss.get('recall90')}   "
              f"grouped strong {gs.get('top1')} | {gs.get('recall90')}")
print("MOSAIC")
for mtag, per in out.get("mosaic_by_set", {}).items():
    for a, m in per.items():
        g = m["grouping"]["top1"] if m["grouping"] else {}
        gc = m["grouping"]["confident_ge80"] if m["grouping"] else {}
        print(f"  {mtag:11s} {a:6s} personas {g.get('personas')}  single {m['summary'].get('single/all', {}).get('top1')}  "
              f"grouped {m['summary'].get('grouped/all', {}).get('top1')}  best-single {g.get('any_single_pct')}  "
              f"McNemar {g.get('only_grouped')} vs {g.get('only_any_single')} p {g.get('mcnemar_p')}  "
              f"sign p {g.get('sign_p')}  | conf>=80 McNemar {gc.get('only_grouped')} vs {gc.get('only_any_single')} p {gc.get('mcnemar_p')}")
