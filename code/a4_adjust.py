"""
A4b: adjust the A4 results for the A5 spot-check (aggregate only).

The spot-check found low precision for government_id, financial_account, credential, and for
emails/phones that plain Presidio did not detect. This script recomputes the main numbers under a
conservative definition and reports both, so the report can give a range:

  reported      tiers exactly as labeled (A4)
  conservative  government_id, financial_account, credential dropped; email/phone kept only when
                plain Presidio also detected one in the conversation

It also adds:
  - Mantel-Haenszel risk ratios (by context, by task type) with 95% CIs, under both definitions
  - a template check: how many strong-tier conversations share the same opening (first 300 chars of
    the first user turn, hashed in memory; only group counts are written)

Output: aggregates/A4/a4_adjusted.json      Run: python a4_adjust.py
"""
import hashlib
import json
import math
import os
from collections import Counter

import pandas as pd

ROOT = os.environ.get("ROOT", "/scratch/svf3ct/Data_Privacy")
AGG = os.environ.get("AGG", f"{ROOT}/aggregates")
SAMPLE = os.environ.get("SAMPLE_FILE", f"{ROOT}/real_sample/us_english_sample_seed42.parquet")
OUT = os.path.join(AGG, "A4")
os.makedirs(OUT, exist_ok=True)

DIRECT = {"full_name", "email", "phone", "street_address", "government_id", "financial_account",
          "online_profile", "credential", "other_unique_id"}
NARROW = {"city_or_town", "zip_code", "employer", "school", "specific_role", "birth_date", "life_event_date",
          "organization_membership", "distinctive_event", "pasted_document", "project_or_product"}
BROAD = {"partial_name", "state_or_region", "job_title", "age", "education_detail", "demographic", "family_detail"}
LOW_PREC_DIRECT = {"government_id", "financial_account", "credential"}


def wilson(k, n, z=1.96):
    if n == 0:
        return {"k": int(k), "n": 0, "pct": None, "lo": None, "hi": None}
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return {"k": int(k), "n": int(n), "pct": round(100 * p, 2),
            "lo": round(100 * max(0, c - h), 2), "hi": round(100 * min(1, c + h), 2)}


def tier(cats):
    if cats & DIRECT:
        return "strong"
    quasi = cats & (NARROW | BROAD)
    if len(quasi) >= 3 and quasi & NARROW:
        return "moderate"
    return "weak" if quasi else "none"


def mantel_haenszel(df, group_col, exp_col="any_id", out_col="any_sens"):
    """MH risk ratio with Greenland-Robins 95% CI."""
    R = S = P = Q = 0.0
    var_num = 0.0
    for _, g in df.groupby(group_col):
        n = len(g)
        a = int((g[exp_col] & g[out_col]).sum()); n1 = int(g[exp_col].sum())
        c = int((~g[exp_col] & g[out_col]).sum()); n0 = n - n1
        if n1 == 0 or n0 == 0:
            continue
        R += a * n0 / n
        S += c * n1 / n
        var_num += (n1 * n0 * (a + c) - a * c * n) / (n * n)
    if R == 0 or S == 0:
        return {"rr": None, "lo": None, "hi": None}
    rr = R / S
    se = math.sqrt(var_num / (R * S))
    return {"rr": round(rr, 1), "lo": round(rr * math.exp(-1.96 * se), 1), "hi": round(rr * math.exp(1.96 * se), 1)}


# ----------------------------------------------------------------------------- load
labels = []
with open(os.path.join(AGG, "A2iii_llm", "llm_labels.jsonl")) as f:
    for line in f:
        r = json.loads(line)
        if not r.get("failed"):
            labels.append(r)
pr = pd.read_parquet(os.path.join(AGG, "A2ii_presidio", "presidio_counts.parquet"))
if "conversation_hash" in pr.columns:
    pr = pr.set_index("conversation_hash")
p_email = pr["n_EMAIL_ADDRESS"].to_dict() if "n_EMAIL_ADDRESS" in pr.columns else {}
p_phone = pr["n50_PHONE_NUMBER"].to_dict() if "n50_PHONE_NUMBER" in pr.columns else {}

rows = []
for r in labels:
    h = r["conversation_hash"]
    cats = {i["category"] for i in r.get("identifiers", []) if i["subject"] == "self" and i["confidence"] != "low"}
    cons = cats - LOW_PREC_DIRECT
    if p_email.get(h, 0) == 0:
        cons.discard("email")
    if p_phone.get(h, 0) == 0:
        cons.discard("phone")
    sens = any(s["subject"] == "self" and s["confidence"] != "low" for s in r.get("sensitive", []))
    rows.append({"conversation_hash": h, "context": r.get("context"), "task_type": r.get("task_type"),
                 "tier": tier(cats), "tier_cons": tier(cons), "any_sens": sens,
                 "has_name": "full_name" in cats})
df = pd.DataFrame(rows)
N = len(df)

out = {"n": N, "definitions": __doc__.split("Output:")[0].strip().splitlines()[6:9]}
for key, col in (("reported", "tier"), ("conservative", "tier_cons")):
    d = df.assign(any_id=df[col] != "none")
    ids, no = d[d["any_id"]], d[~d["any_id"]]
    p1 = wilson(int(ids["any_sens"].sum()), len(ids))
    p0 = wilson(int(no["any_sens"].sum()), len(no))
    out[key] = {
        "tiers": {t: wilson(int((d[col] == t).sum()), N) for t in ["strong", "moderate", "weak", "none"]},
        "any_user_identifier": wilson(int(d["any_id"].sum()), N),
        "P_sens_given_id": p1, "P_sens_given_noid": p0,
        "crude_ratio": round(p1["pct"] / p0["pct"], 1) if p0["pct"] else None,
        "mh_by_context": mantel_haenszel(d, "context"),
        "mh_by_task_type": mantel_haenszel(d, "task_type"),
    }
moved = df[(df["tier"] == "strong") & (df["tier_cons"] != "strong")]
out["strong_moved_by_adjustment"] = {"n": len(moved), "to": dict(Counter(moved["tier_cons"]))}
out["strong_with_full_name"] = int(((df["tier"] == "strong") & df["has_name"]).sum())

# ----------------------------------------------------------------------------- template check
if os.path.exists(SAMPLE):
    strong_ids = set(df.loc[df["tier"] == "strong", "conversation_hash"])
    s = pd.read_parquet(SAMPLE, columns=["conversation_hash", "conversation"])
    s = s[s["conversation_hash"].isin(strong_ids)]
    keys = []
    for turns in s["conversation"]:
        first = next((t.get("content") or "" for t in turns if t.get("role") == "user"), "")
        norm = " ".join(first.lower().split())[:300]
        keys.append(hashlib.sha256(norm.encode()).hexdigest())
    del s
    groups = Counter(keys)
    dup = {k: v for k, v in groups.items() if v > 1}
    out["template_check_strong"] = {
        "strong_conversations": len(keys),
        "distinct_openings": len(groups),
        "groups_with_repeats": len(dup),
        "conversations_in_repeated_groups": sum(dup.values()),
        "largest_group": max(groups.values()) if groups else 0,
    }

# ----------------------------------------------------------------------------- corrected
# The A5b template review found the largest repeated template (a pasted multi-user chat log) carries
# no identifiers or sensitive details of the submitting user, so all its conversations are excluded.
if os.path.exists(SAMPLE):
    s = pd.read_parquet(SAMPLE, columns=["conversation_hash", "conversation"])
    key_of = {}
    for h, turns in zip(s["conversation_hash"], s["conversation"]):
        first = next((t.get("content") or "" for t in turns if t.get("role") == "user"), "")
        key_of[h] = hashlib.sha256(" ".join(first.lower().split())[:300].encode()).hexdigest()
    del s
    df["key"] = df["conversation_hash"].map(key_of)
    top_key = Counter(df.loc[df["tier"] == "strong", "key"]).most_common(1)[0][0]
    d = df[df["key"] != top_key].copy()
    out["corrected_excluded_template_conversations"] = int((df["key"] == top_key).sum())
    for key, col in (("corrected_reported_labels", "tier"), ("corrected", "tier_cons")):
        d["any_id"] = d[col] != "none"
        ids, no = d[d["any_id"]], d[~d["any_id"]]
        p1 = wilson(int(ids["any_sens"].sum()), len(ids))
        p0 = wilson(int(no["any_sens"].sum()), len(no))
        out[key] = {
            "n": len(d),
            "tiers": {t: wilson(int((d[col] == t).sum()), len(d)) for t in ["strong", "moderate", "weak", "none"]},
            "any_user_identifier": wilson(int(d["any_id"].sum()), len(d)),
            "P_sens_given_id": p1, "P_sens_given_noid": p0,
            "crude_ratio": round(p1["pct"] / p0["pct"], 1) if p0["pct"] else None,
            "mh_by_context": mantel_haenszel(d, "context"),
            "mh_by_task_type": mantel_haenszel(d, "task_type"),
        }

json.dump(out, open(os.path.join(OUT, "a4_adjusted.json"), "w"), indent=2)
print(json.dumps(out, indent=2))
