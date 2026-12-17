"""
A4c: repeated templates and heavy users (aggregate only).

a4_adjust.py found that many strong-tier conversations share one opening. This script asks:
  1. What do the largest repeated groups look like?  (size, which self categories, context/task; counts only)
  2. Do the headline numbers hold if every repeated opening counts once?  (whole sample deduplicated)
  3. How many distinct users (release's hashed_ip) are behind the strong tier, and how concentrated?

Openings: first 300 chars of the first user turn, lowercased, whitespace collapsed, hashed in memory.
Output: aggregates/A4/a4_dedupe.json      Run: python a4_dedupe.py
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

DIRECT = {"full_name", "email", "phone", "street_address", "government_id", "financial_account",
          "online_profile", "credential", "other_unique_id"}
NARROW = {"city_or_town", "zip_code", "employer", "school", "specific_role", "birth_date", "life_event_date",
          "organization_membership", "distinctive_event", "pasted_document", "project_or_product"}
BROAD = {"partial_name", "state_or_region", "job_title", "age", "education_detail", "demographic", "family_detail"}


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


labels = {}
with open(os.path.join(AGG, "A2iii_llm", "llm_labels.jsonl")) as f:
    for line in f:
        r = json.loads(line)
        if not r.get("failed"):
            labels[r["conversation_hash"]] = r

cols = ["conversation_hash", "conversation"]
import pyarrow.parquet as pq
has_ip = "hashed_ip" in pq.read_schema(SAMPLE).names
if has_ip:
    cols.append("hashed_ip")
s = pd.read_parquet(SAMPLE, columns=cols)
s = s[s["conversation_hash"].isin(labels)]

rows = []
for rec in s.itertuples(index=False):
    turns = list(rec.conversation)
    first = next((t.get("content") or "" for t in turns if t.get("role") == "user"), "")
    key = hashlib.sha256(" ".join(first.lower().split())[:300].encode()).hexdigest()
    r = labels[rec.conversation_hash]
    cats = {i["category"] for i in r.get("identifiers", []) if i["subject"] == "self" and i["confidence"] != "low"}
    sens = any(x["subject"] == "self" and x["confidence"] != "low" for x in r.get("sensitive", []))
    rows.append({"key": key, "ip": getattr(rec, "hashed_ip", None) if has_ip else None,
                 "tier": tier(cats), "cats": cats, "sens": sens,
                 "context": r.get("context"), "task_type": r.get("task_type")})
del s
df = pd.DataFrame(rows)
N = len(df)
df["any_id"] = df["tier"] != "none"
out = {"n": N}

# 1. largest repeated groups among strong conversations
strong = df[df["tier"] == "strong"]
sizes = strong["key"].value_counts()
groups = []
for rank, (key, size) in enumerate(sizes[sizes > 1].head(5).items(), 1):
    g = df[df["key"] == key]
    groups.append({
        "rank": rank, "strong_in_group": int(size), "group_size_all_tiers": len(g),
        "self_categories": dict(Counter(c for cs in g["cats"] for c in cs).most_common(6)),
        "context": dict(Counter(g["context"])), "task_type": dict(Counter(g["task_type"])),
        "with_sensitive": int(g["sens"].sum()),
        "distinct_users": int(g["ip"].nunique()) if has_ip else None,
    })
out["largest_strong_groups"] = groups
out["sample_repeated_openings"] = {
    "distinct_openings": int(df["key"].nunique()),
    "conversations_in_repeated_groups": int(df["key"].map(df["key"].value_counts()).gt(1).sum()),
}

# 2. deduplicated: one conversation per opening (the most identifiable one kept, to stay conservative
#    about undercounting; ties broken by order)
order = {"strong": 0, "moderate": 1, "weak": 2, "none": 3}
dd = df.assign(o=df["tier"].map(order)).sort_values("o").drop_duplicates("key")
ids, no = dd[dd["any_id"]], dd[~dd["any_id"]]
p1, p0 = wilson(int(ids["sens"].sum()), len(ids)), wilson(int(no["sens"].sum()), len(no))
out["deduplicated"] = {
    "n": len(dd),
    "tiers": {t: wilson(int((dd["tier"] == t).sum()), len(dd)) for t in ["strong", "moderate", "weak", "none"]},
    "P_sens_given_id": p1, "P_sens_given_noid": p0,
    "crude_ratio": round(p1["pct"] / p0["pct"], 1) if p0["pct"] else None,
}

# 3. users behind the strong tier
if has_ip:
    ip_counts = strong["ip"].value_counts()
    out["strong_by_user"] = {
        "strong_conversations": len(strong),
        "distinct_users": int(ip_counts.size),
        "top_user_share_pct": round(100 * ip_counts.iloc[0] / len(strong), 1) if len(ip_counts) else None,
        "top5_users_share_pct": round(100 * ip_counts.head(5).sum() / len(strong), 1) if len(ip_counts) else None,
        "users_with_any_strong_pct_of_sample_users": round(100 * ip_counts.size / df["ip"].nunique(), 2),
        "sample_distinct_users": int(df["ip"].nunique()),
    }
    # per-user view: share of users with at least one strong conversation is above;
    # per-user RQ2: is a user with any identifiable conversation more likely to have a sensitive one?
    u = df.groupby("ip").agg(any_id=("any_id", "any"), sens=("sens", "any"))
    a, b = u[u["any_id"]], u[~u["any_id"]]
    q1, q0 = wilson(int(a["sens"].sum()), len(a)), wilson(int(b["sens"].sum()), len(b))
    out["per_user_rq2"] = {"P_sens_given_id": q1, "P_sens_given_noid": q0,
                           "ratio": round(q1["pct"] / q0["pct"], 1) if q0["pct"] else None}
else:
    out["strong_by_user"] = "hashed_ip column not in the sample file"

json.dump(out, open(os.path.join(OUT, "a4_dedupe.json"), "w"), indent=2)
print(json.dumps(out, indent=2))
