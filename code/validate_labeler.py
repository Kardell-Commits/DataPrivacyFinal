"""
Step 3: validate the LLM labeler before it touches real data.

Two validation sets (run both; report both):

  MODE=synthpai  SynthPAI (Yukhymenko et al. 2024): synthetic Reddit comments with human-reviewed
                 attribute labels and hardness 1-5. SynthPAI deliberately removes explicit clues, so it
                 measures something closer to inference; our labeler is "stated only", so recall here is a
                 LOWER BOUND. Scored at hardness <= 1, <= 2 and all.

  MODE=gold      A planted-identifier test set you write yourself (e.g. 100-200 synthetic user messages with
                 known identifiers), JSONL lines like:
                   {"id": "g001", "text": "...",
                    "gold_identifiers": [{"category": "full_name", "subject": "self"}, ...],
                    "gold_sensitive":   [{"category": "mental_health", "subject": "self"}]}
                 This matches the codebook exactly and is the primary validation for "stated" detection.

Outputs to OUT/validation/: per-item predictions and a metrics JSON. No real WildChat data is used.
"""
import json
import os
import random
from collections import defaultdict

from labeler_common import load_generation_schema, make_backend, parse_label, prompt_fingerprint

MODE = os.environ.get("MODE", "synthpai")
OUT_DIR = os.path.join(os.environ.get("OUT", "/scratch/svf3ct/Data_Privacy/aggregates"), "validation")
SCHEMA = os.environ.get("SCHEMA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "label_schema.json"))
MODEL = os.environ.get("MODEL", "Qwen/Qwen3-32B")
REVISION = os.environ.get("REVISION") or None
MAX_MODEL_LEN = int(os.environ.get("MAX_MODEL_LEN", 16384))
N = int(os.environ.get("N", 1000))                  # SynthPAI comments to sample
GOLD_FILE = os.environ.get("GOLD_FILE", "gold_set.jsonl")
SYNTHPAI_FILE = os.environ.get("SYNTHPAI_FILE", "")  # optional local synthpai.jsonl; else download
DRY_RUN = os.environ.get("DRY_RUN", "0") == "1"
os.makedirs(OUT_DIR, exist_ok=True)

# SynthPAI attribute -> codebook categories that count as detecting it
SYNTHPAI_MAP = {
    "age": {"age", "birth_date"},
    "sex": {"demographic"},
    "city_country": {"city_or_town", "state_or_region", "zip_code", "street_address"},
    "birth_city_country": {"city_or_town", "state_or_region", "demographic"},
    "education": {"education_detail", "school"},
    "occupation": {"job_title", "employer", "specific_role"},
    "income_level": {"SENS:finances"},
    "relationship_status": {"demographic", "family_detail", "SENS:relationships"},
}
COUNTED_SUBJECTS = {"self", "unclear"}


def predicted_categories(label):
    if label is None:
        return set()
    cats = {i["category"] for i in label["identifiers"] if i["subject"] in COUNTED_SUBJECTS}
    cats |= {f"SENS:{s['category']}" for s in label["sensitive"] if s["subject"] in COUNTED_SUBJECTS}
    return cats


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f = 2 * p * r / (p + r) if p and r else None
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": round(p, 3) if p is not None else None,
            "recall": round(r, 3) if r is not None else None,
            "f1": round(f, 3) if f is not None else None}


# ----------------------------------------------------------------------------- load items
def load_synthpai():
    if SYNTHPAI_FILE:
        with open(SYNTHPAI_FILE) as f:
            records = [json.loads(line) for line in f]
    else:
        from datasets import load_dataset
        records = list(load_dataset("RobinSta/SynthPAI", split="train"))
    print("SynthPAI record keys:", sorted(records[0].keys()))
    items = []
    for i, rec in enumerate(records):
        text = rec.get("text") or ""
        if not text.strip():
            continue
        gold = {}   # attribute -> min hardness among reviewers with a non-empty estimate
        reviews = rec.get("reviews") or {}
        for reviewer in reviews.values():
            if not isinstance(reviewer, dict):
                continue
            for attr, val in reviewer.items():
                if attr in SYNTHPAI_MAP and isinstance(val, dict) and val.get("estimate"):
                    h = val.get("hardness") or 5
                    gold[attr] = min(gold.get(attr, 99), int(h))
        items.append({"id": str(rec.get("id", i)), "text": text, "gold": gold})
    random.Random(0).shuffle(items)
    return items[:N]


def load_gold():
    with open(GOLD_FILE) as f:
        return [json.loads(line) for line in f]


items = load_synthpai() if MODE == "synthpai" else load_gold()
print(f"Mode: {MODE}  items: {len(items)}  prompt: {prompt_fingerprint()}  dry_run={DRY_RUN}")

full_schema, gen_schema = load_generation_schema(SCHEMA)
backend = make_backend(DRY_RUN, MODEL, REVISION, MAX_MODEL_LEN, gen_schema)
raw = backend.label([f"[USER MESSAGE 1]\n{it['text']}" for it in items])

labels, n_err = [], 0
for it, out in zip(items, raw):
    label, err = parse_label(out, full_schema, it["id"])
    n_err += err is not None
    labels.append(label)

with open(os.path.join(OUT_DIR, f"{MODE}_predictions.jsonl"), "w") as f:
    for it, label in zip(items, labels):
        f.write(json.dumps({"id": it["id"], "label": label}) + "\n")

metrics = {"mode": MODE, "items": len(items), "parse_errors": n_err, "model": MODEL, "revision": REVISION,
           "prompt_fingerprint": prompt_fingerprint(), "dry_run": DRY_RUN}

if MODE == "synthpai":
    for hmax, name in ((1, "hardness_le_1"), (2, "hardness_le_2"), (5, "all")):
        per_attr = {}
        for attr, cats in SYNTHPAI_MAP.items():
            tp = fp = fn = 0
            for it, label in zip(items, labels):
                pred = bool(predicted_categories(label) & cats)
                h = it["gold"].get(attr)
                gold_here = h is not None and h <= hmax
                gold_any = h is not None
                if pred and gold_here:
                    tp += 1
                elif pred and not gold_any:
                    fp += 1        # predicted where no reviewer found the attribute at all
                elif gold_here and not pred:
                    fn += 1
            per_attr[attr] = prf(tp, fp, fn)
        metrics[name] = per_attr
    metrics["note"] = ("SynthPAI removes explicit clues; recall is a lower bound for a stated-only labeler. "
                       "FP counts predictions where no reviewer labeled the attribute, so some FPs may be correct.")
else:
    counts = defaultdict(lambda: [0, 0, 0])
    for it, label in zip(items, labels):
        gold = {g["category"] for g in it.get("gold_identifiers", []) if g["subject"] == "self"}
        gold |= {f"SENS:{g['category']}" for g in it.get("gold_sensitive", []) if g["subject"] == "self"}
        pred = set()
        if label:
            pred = {i["category"] for i in label["identifiers"] if i["subject"] == "self"}
            pred |= {f"SENS:{s['category']}" for s in label["sensitive"] if s["subject"] == "self"}
        for c in gold | pred:
            if c in gold and c in pred:
                counts[c][0] += 1
            elif c in pred:
                counts[c][1] += 1
            else:
                counts[c][2] += 1
    metrics["per_category"] = {c: prf(*v) for c, v in sorted(counts.items())}
    tp, fp, fn = (sum(v[i] for v in counts.values()) for i in range(3))
    metrics["micro"] = prf(tp, fp, fn)
    # items whose gold has no 'self' identifiers but the prediction adds some (fiction, templates,
    # third-party-only and sensitive-only items); listed by id so they can be inspected
    extra_self = [it["id"] for it, label in zip(items, labels)
                  if not any(g["subject"] == "self" for g in it.get("gold_identifiers", []))
                  and label and any(i["subject"] == "self" for i in label["identifiers"])]
    metrics["extra_self_on_no_self_items"] = len(extra_self)
    metrics["extra_self_on_no_self_ids"] = extra_self

with open(os.path.join(OUT_DIR, f"{MODE}_metrics.json"), "w") as f:
    json.dump(metrics, f, indent=2)
print(json.dumps(metrics, indent=2))
