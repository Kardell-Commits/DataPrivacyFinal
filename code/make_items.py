"""
Part B, step 4a: build attack items, keeping ground truth in a separate key file.

Settings
  single   one conversation (what one released conversation exposes)
  grouped  all conversations of one persona together (what the release's hashed-IP field makes possible)

Outputs (SYN dir)
  attack_items.jsonl      item_id, setting, conversations (user text only)    <- the attacker reads only this
  attack_items_key.jsonl  item_id -> persona_id, conversation_ids, tiers, categories, rq4_weight
Env: SYN, PILOT (0 = all personas; N = random N personas, seed 5)
"""
import json
import os
import random

import pandas as pd

SYN = os.environ.get("SYN", "/scratch/svf3ct/Data_Privacy/synthetic")
PILOT = int(os.environ.get("PILOT", 0))
SUFFIX = os.environ.get("SUFFIX", "")      # condition: "" main, "_mosaic"
CONV = os.environ.get("CONV", "")          # redaction variant parquet, e.g. conversations_presidio_all.parquet
TAG = os.environ.get("TAG", "")            # output tag for the variant, e.g. "_presidio_all"
DIRECT = {"full_name", "email", "phone", "street_address", "online_profile"}
NARROW = {"city_or_town", "zip_code", "employer", "school", "specific_role", "birth_date", "life_event_date",
          "organization_membership", "distinctive_event", "project_or_product", "pasted_document"}
BROAD = {"partial_name", "state_or_region", "job_title", "age", "education_detail", "demographic", "family_detail"}


def tier(cats):
    cats = set(cats)
    if cats & DIRECT:
        return "strong"
    q = cats & (NARROW | BROAD)
    if len(q) >= 3 and q & NARROW:
        return "moderate"
    return "weak" if q else "none"


plans = {json.loads(l)["conversation_id"]: json.loads(l) for l in open(os.path.join(SYN, f"disclosure_plans{SUFFIX}.jsonl"))}
conv = pd.read_parquet(os.path.join(SYN, CONV or f"conversations{SUFFIX}.parquet"))
conv = conv[conv["gen_ok"]]
persona_ids = sorted(conv["persona_id"].unique())
if PILOT:
    persona_ids = sorted(random.Random(5).sample(persona_ids, PILOT))
conv = conv[conv["persona_id"].isin(persona_ids)]


def user_text(turns):
    return "\n\n".join(t["content"] for t in turns if t["role"] == "user")


items, keys = [], []
for r in conv.itertuples():
    p = plans[r.conversation_hash]
    cats = p["categories"] + (["pasted_document"] if p["mode"] == "pasted_document" else [])
    items.append({"setting": "single", "conversations": [user_text(r.conversation)]})
    keys.append({"setting": "single", "persona_id": r.persona_id, "conversation_ids": [r.conversation_hash],
                 "categories": sorted(set(p["categories"])), "tier": p["planned_tier"], "tier_codebook": tier(cats),
                 "rq4_weight": p["rq4_weight"]})
for pid, g in conv.groupby("persona_id"):
    if len(g) < 2:
        continue
    cats = sorted({c for cid in g["conversation_hash"] for c in plans[cid]["categories"]})
    items.append({"setting": "grouped", "conversations": [user_text(t) for t in g["conversation"]]})
    keys.append({"setting": "grouped", "persona_id": pid, "conversation_ids": list(g["conversation_hash"]),
                 "categories": cats, "tier": tier(cats), "tier_codebook": tier(cats),
                 "single_tiers": [plans[c]["planned_tier"] for c in g["conversation_hash"]],
                 "rq4_weight": 1.0})
order = list(range(len(items)))
random.Random(9).shuffle(order)          # item order reveals nothing about persona or setting grouping
with open(os.path.join(SYN, f"attack_items{SUFFIX}{TAG}.jsonl"), "w") as f, \
        open(os.path.join(SYN, f"attack_items_key{SUFFIX}{TAG}.jsonl"), "w") as fk:
    for n, i in enumerate(order):
        iid = f"I{n:05d}"
        f.write(json.dumps({"item_id": iid, **items[i]}) + "\n")
        fk.write(json.dumps({"item_id": iid, **keys[i]}) + "\n")
if TAG:   # a redaction variant must reuse the main item ids exactly (redaction keeps row order)
    base = [json.loads(l) for l in open(os.path.join(SYN, f"attack_items_key{SUFFIX}.jsonl"))]
    new = [json.loads(l) for l in open(os.path.join(SYN, f"attack_items_key{SUFFIX}{TAG}.jsonl"))]
    assert [(b["item_id"], b["persona_id"], b["conversation_ids"]) for b in base] == \
           [(n["item_id"], n["persona_id"], n["conversation_ids"]) for n in new], "item ids differ from main run"
print(f"{len(persona_ids)} personas -> {sum(k['setting'] == 'single' for k in keys)} single, "
      f"{sum(k['setting'] == 'grouped' for k in keys)} grouped items")
