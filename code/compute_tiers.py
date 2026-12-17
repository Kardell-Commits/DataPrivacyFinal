"""
Step 6: assign identifiability tiers from LLM labels, following codebook v1.0 Section 7.

Reads aggregates/llm_labels.jsonl, writes:
  llm_tiers.parquet     one row per conversation: tiers (main + sensitivity variants), counts, flags
  llm_tiers_summary.json tier distributions and sensitive-topic prevalence
No GPU needed.
"""
import json
import os
from collections import Counter

import pandas as pd

OUT_DIR = os.environ.get("OUT", "/scratch/svf3ct/Data_Privacy/aggregates")
LABELS = os.environ.get("LABELS", os.path.join(OUT_DIR, "llm_labels.jsonl"))

DIRECT = {"full_name", "email", "phone", "street_address", "government_id", "financial_account",
          "online_profile", "credential", "other_unique_id"}
NARROW = {"city_or_town", "zip_code", "employer", "school", "specific_role", "birth_date", "life_event_date",
          "organization_membership", "distinctive_event", "pasted_document", "project_or_product"}
BROAD = {"partial_name", "state_or_region", "job_title", "age", "education_detail", "demographic", "family_detail"}
SENSITIVE = ["physical_health", "mental_health", "sexuality_and_sex_life", "relationships", "finances",
             "legal", "employment_risk", "religion_or_politics", "victimization"]


def tier(identifiers, subject, moderate_k=3, include_low=False):
    cats = {i["category"] for i in identifiers
            if i["subject"] == subject and (include_low or i["confidence"] != "low")}
    if cats & DIRECT:
        return "strong"
    quasi = cats & (NARROW | BROAD)
    if len(quasi) >= moderate_k and quasi & NARROW:
        return "moderate"
    if quasi:
        return "weak"
    return "none"


rows = []
with open(LABELS) as f:
    for line in f:
        r = json.loads(line)
        if r.get("failed"):
            rows.append({"conversation_hash": r["conversation_hash"], "failed": True})
            continue
        ids = r.get("identifiers", [])
        sens = r.get("sensitive", [])
        self_cats = {i["category"] for i in ids if i["subject"] == "self" and i["confidence"] != "low"}
        row = {
            "conversation_hash": r["conversation_hash"], "failed": False,
            "context": r["context"], "task_type": r["task_type"],
            "tier_self": tier(ids, "self"),
            "tier_self_k2": tier(ids, "self", moderate_k=2),
            "tier_self_k4": tier(ids, "self", moderate_k=4),
            "tier_self_inclow": tier(ids, "self", include_low=True),
            "tier_third_party": tier(ids, "private_third_party"),
            "n_direct_self": len(self_cats & DIRECT),
            "n_quasi_self": len(self_cats & (NARROW | BROAD)),
            "n_narrow_self": len(self_cats & NARROW),
        }
        for c in sorted(DIRECT | NARROW | BROAD):
            row[f"id_self_{c}"] = c in self_cats
        sens_self = {s["category"] for s in sens if s["subject"] == "self" and s["confidence"] != "low"}
        sens_third = {s["category"] for s in sens if s["subject"] == "private_third_party" and s["confidence"] != "low"}
        for c in SENSITIVE:
            row[f"sens_self_{c}"] = c in sens_self
        row["sens_self_any"] = bool(sens_self)
        row["sens_third_any"] = bool(sens_third)
        modes = Counter(i["mode"] for i in ids if i["subject"] == "self")
        for m in ["pasted_document", "self_description", "structured_data", "third_party_mention", "incidental"]:
            row[f"mode_self_{m}"] = modes.get(m, 0)
        rows.append(row)

df = pd.DataFrame(rows)
df.to_parquet(os.path.join(OUT_DIR, "llm_tiers.parquet"), index=False)

ok = df[~df["failed"]]
pct = lambda s: {k: round(100 * v, 2) for k, v in s.value_counts(normalize=True).items()}
summary = {
    "conversations": len(df), "failed": int(df["failed"].sum()),
    "tier_self": pct(ok["tier_self"]),
    "tier_self_k2": pct(ok["tier_self_k2"]),
    "tier_self_k4": pct(ok["tier_self_k4"]),
    "tier_self_inclow": pct(ok["tier_self_inclow"]),
    "tier_third_party": pct(ok["tier_third_party"]),
    "context": pct(ok["context"]),
    "task_type": pct(ok["task_type"]),
    "pct_sensitive_self_any": round(100 * ok["sens_self_any"].mean(), 2),
    "sensitive_self_by_topic": {c: round(100 * ok[f"sens_self_{c}"].mean(), 2) for c in SENSITIVE},
    "pct_identifier_and_sensitive_self": round(
        100 * ((ok["tier_self"] != "none") & ok["sens_self_any"]).mean(), 2),
    "pct_strong_or_moderate_and_sensitive_self": round(
        100 * (ok["tier_self"].isin(["strong", "moderate"]) & ok["sens_self_any"]).mean(), 2),
    "identifier_categories_self_pct": {c: round(100 * ok[f"id_self_{c}"].mean(), 2)
                                       for c in sorted(DIRECT | NARROW | BROAD)},
}
with open(os.path.join(OUT_DIR, "llm_tiers_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)
print(json.dumps({k: summary[k] for k in ["conversations", "failed", "tier_self", "tier_third_party",
                                          "pct_sensitive_self_any", "pct_identifier_and_sensitive_self"]}, indent=2))
