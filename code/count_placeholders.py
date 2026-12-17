
import json
import os
import re
from collections import Counter

import pandas as pd

SAMPLE = os.environ.get("SAMPLE_FILE",
                        "/scratch/svf3ct/Data_Privacy/real_sample/us_english_sample_seed42.parquet")
OUT_DIR = os.environ.get("OUT", "/scratch/svf3ct/Data_Privacy/aggregates")
os.makedirs(OUT_DIR, exist_ok=True)

PATTERN = re.compile(r"<(PRESIDIO_ANONYMIZED|TRUFFLEHOG_REDACTED)_([A-Z0-9_]+)>")


def label(match):
    """'<PRESIDIO_ANONYMIZED_PERSON>' -> 'PRESIDIO:PERSON'."""
    source = "PRESIDIO" if match.group(1).startswith("PRESIDIO") else "TRUFFLEHOG"
    return f"{source}:{match.group(2)}"


df = pd.read_parquet(SAMPLE, columns=["conversation_hash", "conversation", "redacted"])

rows = []
for conv_hash, turns, redacted_flag in zip(df["conversation_hash"], df["conversation"], df["redacted"]):
    user_counts, all_counts = Counter(), Counter()
    for turn in turns:
        text = turn.get("content") or ""
        found = [label(m) for m in PATTERN.finditer(text)]
        all_counts.update(found)
        if turn.get("role") == "user":
            user_counts.update(found)
    row = {"conversation_hash": conv_hash,
           "redacted_flag": bool(redacted_flag),
           "any_user": sum(user_counts.values()) > 0,
           "any_all": sum(all_counts.values()) > 0}
    row.update({f"user|{k}": v for k, v in user_counts.items()})
    row.update({f"all|{k}": v for k, v in all_counts.items()})
    rows.append(row)

counts = pd.DataFrame(rows).fillna(0)
type_cols = [c for c in counts.columns if "|" in c]
counts[type_cols] = counts[type_cols].astype(int)
counts.to_parquet(f"{OUT_DIR}/placeholder_counts.parquet", index=False)

n = len(counts)
summary = {"conversations": n, "by_type": {}}
for col in sorted(type_cols):
    scope, ptype = col.split("|")
    entry = summary["by_type"].setdefault(ptype, {})
    entry[f"{scope}_total_placeholders"] = int(counts[col].sum())
    entry[f"{scope}_conversations_with_any"] = int((counts[col] > 0).sum())
    entry[f"{scope}_pct_conversations"] = round(100 * (counts[col] > 0).mean(), 3)

summary["pct_with_any_placeholder_user_turns"] = round(100 * counts["any_user"].mean(), 3)
summary["pct_with_any_placeholder_all_turns"] = round(100 * counts["any_all"].mean(), 3)
summary["pct_redacted_flag_true"] = round(100 * counts["redacted_flag"].mean(), 3)
# Consistency check: the release's 'redacted' flag should match placeholder presence
summary["flag_true_but_no_placeholder"] = int((counts["redacted_flag"] & ~counts["any_all"]).sum())
summary["placeholder_but_flag_false"] = int((~counts["redacted_flag"] & counts["any_all"]).sum())

with open(f"{OUT_DIR}/placeholder_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print(json.dumps(summary, indent=2))