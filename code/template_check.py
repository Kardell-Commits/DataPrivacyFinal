"""
A5b: are the names/addresses in the largest repeated-template group the users' own, or part of the template?

Finds the opening shared by the most strong-tier conversations (as in a4_dedupe.py), draws 10 of its
strong conversations (seeded), and lets you review them. For each item it shows address-like strings and
name cues, and HOW MANY conversations in the whole group contain the same string: a string that appears
in hundreds of group conversations is template text, not a user's disclosure.

Usage (HPC only, your own terminal):
  python template_check.py sample
  python template_check.py review      # resumable; q to stop
  python template_check.py summary     # -> aggregates/A5_spotcheck/template_summary.json (counts only)

Private files (keyed by conversation_hash) stay in real_sample/spot_check/ and are deleted with the sample.
"""
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile

import pandas as pd

ROOT = os.environ.get("ROOT", "/scratch/svf3ct/Data_Privacy")
SAMPLE = os.environ.get("SAMPLE_FILE", f"{ROOT}/real_sample/us_english_sample_seed42.parquet")
AGG = os.environ.get("AGG", f"{ROOT}/aggregates")
PRIV = os.environ.get("PRIV", f"{ROOT}/real_sample/spot_check")
ITEMS = os.path.join(PRIV, "template_items.jsonl")
VERDICTS = os.path.join(PRIV, "template_verdicts.jsonl")
OUT = os.path.join(AGG, "A5_spotcheck")
N_ITEMS = int(os.environ.get("N_ITEMS", 10))
SEED = 42

DIRECT = {"full_name", "email", "phone", "street_address", "government_id", "financial_account",
          "online_profile", "credential", "other_unique_id"}
KEYS = {
    "t": "template_text",    # the name/address is part of the shared prompt (same in many conversations)
    "u": "user_own",         # the user typed their own name/address (differs from the template)
    "o": "other_person",     # a real-looking person/address the user added, but not the user (or a character)
    "f": "not_present",      # nothing identifying beyond the template; label is spurious
    "?": "unsure",
}
ADDR = re.compile(r"\b\d{1,6}\s+(?:[A-Z][a-z]+\s){1,4}(?:St|Street|Ave|Avenue|Rd|Road|Blvd|Boulevard|Ln|Lane|Dr|Drive|"
                  r"Ct|Court|Way|Pl|Place|Pkwy|Hwy|Terrace|Circle)\b\.?")
NAME_CUE = re.compile(r"(my name is|name\s*[:=]|i am|i'm|full name|signed|sincerely)\s*[^\n]{0,60}", re.IGNORECASE)
HI, LO = "\033[1;43;30m", "\033[0m"


def wilson(k, n, z=1.96):
    if n == 0:
        return {"k": k, "n": 0, "pct": None, "lo": None, "hi": None}
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return {"k": k, "n": n, "pct": round(100 * p, 1), "lo": round(100 * max(0, c - h), 1), "hi": round(100 * min(1, c + h), 1)}


def read_jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


def user_text(turns):
    return "\n\n--- next user turn ---\n\n".join((t.get("content") or "") for t in turns if t.get("role") == "user")


def opening_key(turns):
    first = next((t.get("content") or "" for t in turns if t.get("role") == "user"), "")
    return hashlib.sha256(" ".join(first.lower().split())[:300].encode()).hexdigest()


def load_group():
    """Return (group_hashes, strong_hashes_in_group, texts for the whole group)."""
    labels = {}
    for r in read_jsonl(os.path.join(AGG, "A2iii_llm", "llm_labels.jsonl")):
        if not r.get("failed"):
            labels[r["conversation_hash"]] = r
    s = pd.read_parquet(SAMPLE, columns=["conversation_hash", "conversation"])
    s = s[s["conversation_hash"].isin(labels)]
    keys, strong = {}, set()
    for h, turns in zip(s["conversation_hash"], s["conversation"]):
        keys[h] = opening_key(list(turns))
        cats = {i["category"] for i in labels[h].get("identifiers", []) if i["subject"] == "self" and i["confidence"] != "low"}
        if cats & DIRECT:
            strong.add(h)
    from collections import Counter
    top_key, _ = Counter(keys[h] for h in strong).most_common(1)[0]
    group = [h for h, k in keys.items() if k == top_key]
    texts = {h: user_text(list(t)) for h, t in zip(s["conversation_hash"], s["conversation"]) if h in set(group)}
    cats_by = {h: sorted({i["category"] for i in labels[h].get("identifiers", [])
                          if i["subject"] == "self" and i["confidence"] != "low"} & DIRECT) for h in group}
    return group, [h for h in group if h in strong], texts, cats_by


def do_sample():
    if os.path.exists(ITEMS):
        sys.exit(f"{ITEMS} exists; the sample is drawn once.")
    os.makedirs(PRIV, exist_ok=True)
    group, strong, _, cats_by = load_group()
    pick = random.Random(SEED).sample(strong, min(N_ITEMS, len(strong)))
    with open(ITEMS, "w") as f:
        for k, h in enumerate(pick, 1):
            f.write(json.dumps({"item": k, "conversation_hash": h, "direct_labels": cats_by[h],
                                "group_size": len(group), "strong_in_group": len(strong)}) + "\n")
    print(f"group size {len(group)}, strong in group {len(strong)}; {len(pick)} items written")


def do_review():
    items = read_jsonl(ITEMS)
    if not items:
        sys.exit("run: python template_check.py sample")
    done = {v["item"] for v in read_jsonl(VERDICTS)}
    print("Loading the group (one minute)...")
    group, strong, texts, _ = load_group()
    corpus = list(texts.values())
    for it in items:
        if it["item"] in done:
            continue
        text = texts.get(it["conversation_hash"], "")
        while True:
            os.system("clear")
            print(f"Item {it['item']}/{len(items)}   direct labels: {', '.join(it['direct_labels'])}   "
                  f"group: {len(group)} conversations, {len(strong)} strong   user text: {len(text):,} chars\n")
            print("Address-like strings (count = group conversations containing the same string):")
            seen = []
            for m in ADDR.finditer(text):
                sstr = m.group(0)
                if sstr in seen:
                    continue
                seen.append(sstr)
                n = sum(sstr in t for t in corpus)
                print(f"  {HI}{sstr}{LO}   in {n} of {len(group)}")
                if len(seen) >= 6:
                    break
            if not seen:
                print("  (none found by pattern)")
            print("\nName cues:")
            cues = []
            for m in NAME_CUE.finditer(text):
                c = m.group(0).strip()
                if c in cues:
                    continue
                cues.append(c)
                n = sum(c in t for t in corpus)
                print(f"  {HI}{c}{LO}   in {n} of {len(group)}")
                if len(cues) >= 6:
                    break
            if not cues:
                print("  (none found by pattern)")
            print("\nt template text | u user's own | o other person/character | f nothing there | ? unsure | v view | q quit")
            a = input("verdict> ").strip().lower()
            if a == "q":
                return
            if a == "v":
                with tempfile.NamedTemporaryFile("w", suffix=".txt", dir=PRIV, delete=False) as tf:
                    tf.write(text)
                    tmp = tf.name
                try:
                    subprocess.call(["less", "-R", tmp])
                finally:
                    os.remove(tmp)
                continue
            if a in KEYS:
                with open(VERDICTS, "a") as fh:
                    fh.write(json.dumps({"item": it["item"], "verdict": KEYS[a]}) + "\n")
                break
    os.system("clear")
    print("All items reviewed. Run: python template_check.py summary")


def do_summary():
    items = read_jsonl(ITEMS)
    latest = {v["item"]: v["verdict"] for v in read_jsonl(VERDICTS)}
    counts = {v: sum(x == v for x in latest.values()) for v in KEYS.values()}
    rated = len(latest) - counts["unsure"]
    strong_in_group = items[0]["strong_in_group"] if items else 0
    share = wilson(counts["user_own"], rated)
    out = {"group_size": items[0]["group_size"] if items else 0, "strong_in_group": strong_in_group,
           "reviewed": len(latest), "counts": counts, "share_user_own": share,
           "estimated_user_own_in_group": round(strong_in_group * share["pct"] / 100, 1) if share["pct"] is not None else None}
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(os.path.join(OUT, "template_summary.json"), "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    {"sample": do_sample, "review": do_review, "summary": do_summary}.get(
        sys.argv[1] if len(sys.argv) > 1 else "", lambda: sys.exit("usage: python template_check.py sample|review|summary"))()
