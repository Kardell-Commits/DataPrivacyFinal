"""Part B, step 2b: does the frozen Part A labeler see the tier each synthetic conversation was planned for?"""
import json
import os

import pandas as pd

SYN = os.environ.get("SYN", "/scratch/svf3ct/Data_Privacy/synthetic")
conv = pd.read_parquet(os.path.join(SYN, "conversations.parquet"), columns=["conversation_hash", "planned_tier", "gen_ok"])
_pl = {json.loads(l)["conversation_id"]: json.loads(l) for l in open(os.path.join(SYN, "disclosure_plans.jsonl"))}
conv["planned_tier_codebook"] = conv["conversation_hash"].map(lambda c: _pl[c].get("planned_tier_codebook"))
tiers = pd.read_parquet(os.path.join(SYN, "labels", "llm_tiers.parquet"))
d = conv.merge(tiers[["conversation_hash", "failed", "tier_self"]], on="conversation_hash", how="left")
d = d[d["gen_ok"] & ~d["failed"].fillna(True)]
order = ["strong", "moderate", "weak", "none"]
cm = pd.crosstab(d["planned_tier"], d["tier_self"]).reindex(index=order[:3], columns=order, fill_value=0)
cm2 = pd.crosstab(d["planned_tier_codebook"], d["tier_self"]).reindex(index=order[:3], columns=order, fill_value=0)
out = {"n": len(d), "agreement_pct": round(100 * (d["planned_tier"] == d["tier_self"]).mean(), 1),
       "confusion_planned_by_labeled": cm.to_dict(orient="index"),
       "agreement_pct_codebook_tier": round(100 * (d["planned_tier_codebook"] == d["tier_self"]).mean(), 1),
       "confusion_codebook_planned_by_labeled": cm2.to_dict(orient="index")}
json.dump(out, open(os.path.join(SYN, "realized_tiers.json"), "w"), indent=2)
print(json.dumps(out, indent=2))

# ----------------------------------------------------------------------------- category-level diff
# For each synthetic conversation: categories the labeler added (not planned) and missed (planned, not labeled).
from collections import Counter

plans = {json.loads(l)["conversation_id"]: json.loads(l) for l in open(os.path.join(SYN, "disclosure_plans.jsonl"))}
labels = {}
for line in open(os.path.join(SYN, "labels", "llm_labels.jsonl")):
    r = json.loads(line)
    labels[r["conversation_hash"]] = r
added, missed, added_in_weak_to_mod = Counter(), Counter(), Counter()
ok_ids = set(d["conversation_hash"])
for cid in ok_ids:
    r = labels.get(cid)
    if not r or r.get("failed"):
        continue
    lab = {i["category"] for i in r.get("identifiers", []) if i["subject"] == "self" and i["confidence"] != "low"}
    plan = set(plans[cid]["categories"])
    for c in lab - plan:
        added[c] += 1
    for c in plan - lab:
        missed[c] += 1
    row = d[d["conversation_hash"] == cid].iloc[0]
    if row["planned_tier"] == "weak" and row["tier_self"] == "moderate":
        for c in lab - plan:
            added_in_weak_to_mod[c] += 1
diff = {"labeler_added_unplanned": dict(added.most_common()), "labeler_missed_planned": dict(missed.most_common()),
        "added_in_weak_labeled_moderate": dict(added_in_weak_to_mod.most_common())}
out.update(diff)
json.dump(out, open(os.path.join(SYN, "realized_tiers.json"), "w"), indent=2)
print(json.dumps(diff, indent=2))
