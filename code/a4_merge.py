"""
A4: merge the three detectors and produce the final RQ1 / RQ2 tables (aggregate only).

Inputs (all counts or labels, no text):
  A2i_placeholders/placeholder_counts.parquet   release redaction tags per conversation
  A2ii_presidio/presidio_counts.parquet         plain-Presidio detections per conversation
  A2iii_llm/llm_labels.jsonl                    LLM labels per conversation (frozen v1.4)
  A2iii_llm/llm_tiers.parquet                   tiers and flags from compute_tiers.py

Outputs in aggregates/A4/:
  rq1_detectors.csv     category x detector prevalence with 95% Wilson CIs
  rq1_overlap.json      conversation-level overlap between detectors (names, emails, phones)
  tiers.csv             tier shares (user, third party, sensitivity variants) with CIs
  rq2.json              co-occurrence and conditional rates with CIs
  rq2_by_group.csv      the RQ2 relationship within task types and contexts
  a4_summary.json       headline numbers for the report and poster
Run on a CPU node: python a4_merge.py
"""
import json
import math
import os

import pandas as pd

AGG = os.environ.get("AGG", "/scratch/svf3ct/Data_Privacy/aggregates")
OUT = os.path.join(AGG, "A4")
os.makedirs(OUT, exist_ok=True)

DIRECT = {"full_name", "email", "phone", "street_address", "government_id", "financial_account",
          "online_profile", "credential", "other_unique_id"}
NARROW = {"city_or_town", "zip_code", "employer", "school", "specific_role", "birth_date", "life_event_date",
          "organization_membership", "distinctive_event", "pasted_document", "project_or_product"}
BROAD = {"partial_name", "state_or_region", "job_title", "age", "education_detail", "demographic", "family_detail"}
SENSITIVE = ["physical_health", "mental_health", "sexuality_and_sex_life", "relationships", "finances",
             "legal", "employment_risk", "religion_or_politics", "victimization"]
LOW_PRECISION = {"organization_membership", "pasted_document"}   # over-labeled on the held-out set


def wilson(k, n, z=1.96):
    """Proportion with a 95% Wilson interval, as percentages."""
    if n == 0:
        return {"k": int(k), "n": 0, "pct": None, "lo": None, "hi": None}
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return {"k": int(k), "n": int(n), "pct": round(100 * p, 2),
            "lo": round(100 * max(0, c - h), 2), "hi": round(100 * min(1, c + h), 2)}


def tier(cats, moderate_k=3, exclude=frozenset()):
    cats = set(cats) - set(exclude)
    if cats & DIRECT:
        return "strong"
    quasi = cats & (NARROW | BROAD)
    if len(quasi) >= moderate_k and quasi & NARROW:
        return "moderate"
    return "weak" if quasi else "none"


# ----------------------------------------------------------------------------- load
labels = {}
with open(os.path.join(AGG, "A2iii_llm", "llm_labels.jsonl")) as f:
    for line in f:
        r = json.loads(line)
        labels[r["conversation_hash"]] = r
ok_ids = [h for h, r in labels.items() if not r.get("failed")]
n_failed = len(labels) - len(ok_ids)

def load_counts(path):
    d = pd.read_parquet(path)
    if "conversation_hash" in d.columns:
        d = d.set_index("conversation_hash")
    return d


ph = load_counts(os.path.join(AGG, "A2i_placeholders", "placeholder_counts.parquet"))
pr = load_counts(os.path.join(AGG, "A2ii_presidio", "presidio_counts.parquet"))
ph = ph.reindex(ok_ids).fillna(0)
pr = pr.reindex(ok_ids).fillna(0)
N = len(ok_ids)


MISSING = []


def col(df, name):
    """Column by exact name; otherwise a unique user-turn column ending in the entity name."""
    if name in df.columns:
        return df[name]
    ent = name.split(":")[-1].split("|")[-1]
    cands = [c for c in df.columns if str(c).endswith(ent) and not str(c).startswith("assistant")]
    if len(cands) == 1:
        print(f"note: using column {cands[0]!r} for {name!r}")
        return df[cands[0]]
    MISSING.append(name)
    print(f"WARNING: column {name!r} not found (candidates: {cands}); treated as 0")
    return pd.Series(0, index=df.index)


def self_cats(r, include_low=False):
    return {i["category"] for i in r.get("identifiers", [])
            if i["subject"] == "self" and (include_low or i["confidence"] != "low")}


def subj_cats(r, subject):
    return {i["category"] for i in r.get("identifiers", []) if i["subject"] == subject and i["confidence"] != "low"}


def self_sens(r):
    return {s["category"] for s in r.get("sensitive", []) if s["subject"] == "self" and s["confidence"] != "low"}


rows = []
for h in ok_ids:
    r = labels[h]
    sc = self_cats(r)
    rows.append({
        "conversation_hash": h,
        "context": r.get("context"), "task_type": r.get("task_type"),
        "self_cats": sc, "self_sens": self_sens(r),
        "tier_self": tier(sc),
        "tier_self_k2": tier(sc, 2), "tier_self_k4": tier(sc, 4),
        "tier_self_inclow": tier(self_cats(r, include_low=True)),
        "tier_self_excl_lowprec": tier(sc, exclude=LOW_PRECISION),
        "tier_third": tier(subj_cats(r, "private_third_party")),
    })
df = pd.DataFrame(rows).set_index("conversation_hash")
df["any_id"] = df["tier_self"] != "none"
df["any_sens"] = df["self_sens"].map(bool)

# ----------------------------------------------------------------------------- RQ1: detector comparison
llm_has = lambda c: df["self_cats"].map(lambda s, c=c: c in s)
cmp_rows = [
    ("Names", col(ph, "user|PRESIDIO:PERSON") > 0, col(pr, "n_PERSON") > 0, llm_has("full_name")),
    ("Emails", col(ph, "user|PRESIDIO:EMAIL_ADDRESS") > 0, col(pr, "n_EMAIL_ADDRESS") > 0, llm_has("email")),
    ("Phones (Presidio score >= 0.5)", col(ph, "user|PRESIDIO:PHONE_NUMBER") > 0, col(pr, "n50_PHONE_NUMBER") > 0, llm_has("phone")),
    ("Locations: city/town", None, col(pr, "n_LOCATION") > 0, llm_has("city_or_town")),
    ("Dates: life event / birth", None, col(pr, "n_DATE_TIME") > 0, llm_has("life_event_date") | llm_has("birth_date")),
]
det_rows = []
for name, rel, pres, llm in cmp_rows:
    for det, s in (("release_redacted", rel), ("presidio_detected", pres), ("llm_self", llm)):
        if s is None:
            det_rows.append({"category": name, "detector": det, "k": 0, "n": N, "pct": 0.0, "lo": None, "hi": None,
                             "note": "never redacted by release"})
        else:
            det_rows.append({"category": name, "detector": det, **wilson(int(s.sum()), N), "note": ""})
for c in sorted(DIRECT | NARROW | BROAD):
    det_rows.append({"category": f"llm_self:{c}", "detector": "llm_self", **wilson(int(llm_has(c).sum()), N), "note": ""})
pd.DataFrame(det_rows).to_csv(os.path.join(OUT, "rq1_detectors.csv"), index=False)

overlap = {}
for name, rel, pres, llm in cmp_rows[:3]:
    overlap[name] = {
        "llm_self_and_presidio": int((llm & pres).sum()),
        "llm_self_not_presidio": int((llm & ~pres).sum()),
        "presidio_not_llm_self": int((pres & ~llm).sum()),
        "llm_self_and_release_redacted": int((llm & rel).sum()),
        "release_redacted_total": int(rel.sum()),
        "llm_self_total": int(llm.sum()),
        "presidio_total": int(pres.sum()),
    }
json.dump(overlap, open(os.path.join(OUT, "rq1_overlap.json"), "w"), indent=2)

# ----------------------------------------------------------------------------- tiers
tier_rows = []
for variant in ["tier_self", "tier_self_k2", "tier_self_k4", "tier_self_inclow", "tier_self_excl_lowprec", "tier_third"]:
    for t in ["strong", "moderate", "weak", "none"]:
        tier_rows.append({"variant": variant, "tier": t, **wilson(int((df[variant] == t).sum()), N)})
pd.DataFrame(tier_rows).to_csv(os.path.join(OUT, "tiers.csv"), index=False)

# ----------------------------------------------------------------------------- RQ2
ids, noids = df[df["any_id"]], df[~df["any_id"]]
strong_mod = df["tier_self"].isin(["strong", "moderate"])
p_id = wilson(int(ids["any_sens"].sum()), len(ids))
p_no = wilson(int(noids["any_sens"].sum()), len(noids))
rq2 = {
    "any_sensitive_self": wilson(int(df["any_sens"].sum()), N),
    "identifier_and_sensitive": wilson(int((df["any_id"] & df["any_sens"]).sum()), N),
    "strong_or_moderate_and_sensitive": wilson(int((strong_mod & df["any_sens"]).sum()), N),
    "P_sensitive_given_identifier": p_id,
    "P_sensitive_given_no_identifier": p_no,
    "ratio": round(p_id["pct"] / p_no["pct"], 1) if p_no["pct"] else None,
    "by_topic": {t: wilson(int(df["self_sens"].map(lambda s, t=t: t in s).sum()), N) for t in SENSITIVE},
    "by_topic_given_identifier": {t: wilson(int(ids["self_sens"].map(lambda s, t=t: t in s).sum()), len(ids)) for t in SENSITIVE},
}
json.dump(rq2, open(os.path.join(OUT, "rq2.json"), "w"), indent=2)

grp_rows = []
for gcol in ["task_type", "context"]:
    for g, sub in df.groupby(gcol):
        a, b = sub[sub["any_id"]], sub[~sub["any_id"]]
        pa = wilson(int(a["any_sens"].sum()), len(a))
        pb = wilson(int(b["any_sens"].sum()), len(b))
        grp_rows.append({"grouping": gcol, "group": g, "n": len(sub), "n_identifiable": len(a),
                         "pct_identifiable": round(100 * len(a) / len(sub), 2),
                         "P_sens_given_id": pa["pct"], "P_sens_given_id_lo": pa["lo"], "P_sens_given_id_hi": pa["hi"],
                         "P_sens_given_noid": pb["pct"], "P_sens_given_noid_lo": pb["lo"], "P_sens_given_noid_hi": pb["hi"]})
pd.DataFrame(grp_rows).sort_values(["grouping", "n"], ascending=[True, False]).to_csv(
    os.path.join(OUT, "rq2_by_group.csv"), index=False)

# ----------------------------------------------------------------------------- summary
t = lambda v, name: next(r for r in tier_rows if r["variant"] == v and r["tier"] == name)
summary = {
    "n_labeled": N, "n_failed_excluded": n_failed,
    "any_user_identifier": wilson(int(df["any_id"].sum()), N),
    "tier_self": {k: t("tier_self", k) for k in ["strong", "moderate", "weak", "none"]},
    "moderate_range_pct": [min(t(v, "moderate")["pct"] for v in ["tier_self_k2", "tier_self_k4", "tier_self_inclow", "tier_self_excl_lowprec", "tier_self"]),
                           max(t(v, "moderate")["pct"] for v in ["tier_self_k2", "tier_self_k4", "tier_self_inclow", "tier_self_excl_lowprec", "tier_self"])],
    "moderate_excluding_low_precision_categories": t("tier_self_excl_lowprec", "moderate"),
    "third_party_strong": t("tier_third", "strong"),
    "names": {d["detector"]: d["pct"] for d in det_rows if d["category"] == "Names"},
    "missing_columns": MISSING,
    "rq2_P_sens_given_id": p_id, "rq2_P_sens_given_noid": p_no, "rq2_ratio": rq2["ratio"],
}
json.dump(summary, open(os.path.join(OUT, "a4_summary.json"), "w"), indent=2)
print(json.dumps(summary, indent=2))
