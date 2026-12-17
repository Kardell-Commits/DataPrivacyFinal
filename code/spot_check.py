"""
A5 precision spot-check for rare, serious categories (HPC only).

Strata (user's own identifiers, confidence medium/high, as in A4):
  government_id       all (capped by CAP_RARE)
  financial_account   random sample (CAP_RARE)
  credential          all
  email_llm_only      LLM says the user's email, plain Presidio found no email (CAP_GAP)
  phone_llm_only      LLM says the user's phone, Presidio (score >= 0.5) found none (CAP_GAP)

Usage (on the HPC, in your own terminal; nothing is copied anywhere):
  python spot_check.py sample      # draws the items once (seeded), writes the private item list
  python spot_check.py review      # interactive; resumable; saves after every answer
  python spot_check.py summary     # aggregate precision with Wilson CIs -> aggregates/A5_spotcheck/

Privacy:
  The item list and verdicts are keyed by conversation_hash, so they live next to the sample in
  real_sample/spot_check/ and are deleted with it. Only summary.json (counts) goes in aggregates.
  Text is shown on screen only; never copy, paste or screenshot it.
"""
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
ITEMS = os.path.join(PRIV, "items.jsonl")
VERDICTS = os.path.join(PRIV, "verdicts.jsonl")
OUT = os.path.join(AGG, "A5_spotcheck")
CAP_RARE = int(os.environ.get("CAP_RARE", 15))
CAP_GAP = int(os.environ.get("CAP_GAP", 12))
SEED = 42

VERDICT_KEYS = {
    "c": "correct",          # a real identifier of this category, about the user
    "t": "wrong_subject",    # a real identifier of this category, but not the user's (third party, fictional, example)
    "w": "wrong_category",   # real identifying detail about the user, but a different category
    "f": "false_positive",   # not an identifier (placeholder, template, made-up example, not present)
    "u": "unsure",
}
FORMAT_KEYS = {"s": "standard", "o": "obfuscated_or_unusual", "x": "not_applicable"}

PATTERNS = {
    "email": [r"[\w.+-]+@[\w-]+(\.[\w-]+)+", r"\b\w+\s*(\(at\)|\[at\]| at )\s*\w+\s*(\(dot\)|\[dot\]| dot )\s*\w+", r"@"],
    "phone": [r"\(?\b\d{3}\)?[\s.\-]?\d{3}[\s.\-]?\d{4}\b", r"\b\d{7,}\b", r"\b(phone|cell|mobile|call me|text me|tel)\b"],
    "government_id": [r"\b\d{3}-?\d{2}-?\d{4}\b", r"\b(ssn|social security|driver'?s? licen[cs]e|passport|license (no|number|#)|"
                      r"id (no|number|#)|itin|ein|tax id|medicare|student id)\b", r"\b[A-Z]{1,2}\d{6,9}\b"],
    "financial_account": [r"\b(?:\d[ -]?){8,19}\b", r"\b(account|acct|routing|iban|swift|credit card|debit card|card number|"
                          r"cvv|policy number|member id)\b"],
    "credential": [r"\b(password|passwd|pwd|passcode|pin|api[_ -]?key|secret|token|username|login)\b",
                   r"\b(sk-[A-Za-z0-9]{8,}|ghp_[A-Za-z0-9]{8,}|AKIA[0-9A-Z]{12,})"],
}
STRATUM_CAT = {"government_id": "government_id", "financial_account": "financial_account",
               "credential": "credential", "email_llm_only": "email", "phone_llm_only": "phone"}
HI, LO = "\033[1;43;30m", "\033[0m"


def wilson(k, n, z=1.96):
    if n == 0:
        return {"k": k, "n": 0, "pct": None, "lo": None, "hi": None}
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return {"k": k, "n": n, "pct": round(100 * p, 1), "lo": round(100 * max(0, c - h), 1),
            "hi": round(100 * min(1, c + h), 1)}


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def self_items(r, cat):
    return [i for i in r.get("identifiers", [])
            if i["category"] == cat and i["subject"] == "self" and i["confidence"] != "low"]


# ----------------------------------------------------------------------------- sample
def do_sample():
    if os.path.exists(ITEMS):
        sys.exit(f"{ITEMS} already exists; the sample is drawn once. Delete it only if you mean to redraw.")
    os.makedirs(PRIV, exist_ok=True)
    labels = [r for r in read_jsonl(os.path.join(AGG, "A2iii_llm", "llm_labels.jsonl")) if not r.get("failed")]
    pr = pd.read_parquet(os.path.join(AGG, "A2ii_presidio", "presidio_counts.parquet"))
    if "conversation_hash" in pr.columns:
        pr = pr.set_index("conversation_hash")
    n_email = pr["n_EMAIL_ADDRESS"] if "n_EMAIL_ADDRESS" in pr.columns else pd.Series(dtype=int)
    n_phone = pr["n50_PHONE_NUMBER"] if "n50_PHONE_NUMBER" in pr.columns else pd.Series(dtype=int)

    pools = {s: [] for s in STRATUM_CAT}
    for r in labels:
        h = r["conversation_hash"]
        for s, cat in STRATUM_CAT.items():
            its = self_items(r, cat)
            if not its:
                continue
            if s == "email_llm_only" and n_email.get(h, 0) > 0:
                continue
            if s == "phone_llm_only" and n_phone.get(h, 0) > 0:
                continue
            pools[s].append({"conversation_hash": h, "stratum": s, "category": cat,
                             "llm_types": sorted({str(i.get("type", "")) for i in its}),
                             "llm_modes": sorted({str(i.get("mode", "")) for i in its}),
                             "context": r.get("context"), "task_type": r.get("task_type")})
    rng = random.Random(SEED)
    items, pool_sizes = [], {}
    for s, pool in pools.items():
        pool_sizes[s] = len(pool)
        cap = CAP_GAP if s.endswith("llm_only") else CAP_RARE
        pick = pool if s == "credential" else rng.sample(pool, min(cap, len(pool)))
        items += pick
    rng.shuffle(items)   # mixed order, so you are not primed by the stratum
    for k, it in enumerate(items):
        it["item"] = k + 1
    with open(ITEMS, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    json.dump(pool_sizes, open(os.path.join(PRIV, "pool_sizes.json"), "w"), indent=2)
    print("pool sizes:", pool_sizes)
    print(f"{len(items)} items written to {ITEMS}")


# ----------------------------------------------------------------------------- review
def user_text(turns):
    parts = []
    for t in turns:
        if t.get("role") == "user":
            parts.append(t.get("content") or "")
    return "\n\n--- next user turn ---\n\n".join(parts)


def snippets(text, cat, width=160, max_n=6):
    spans = []
    for pat in PATTERNS[cat]:
        for m in re.finditer(pat, text, flags=re.IGNORECASE):
            if not any(a <= m.start() < b for a, b in spans):
                spans.append((m.start(), m.end()))
            if len(spans) >= 40:
                break
        if len(spans) >= max_n:
            break
    spans.sort()
    out, last_end = [], -1
    for a, b in spans[:max_n]:
        s, e = max(0, a - width), min(len(text), b + width)
        if s < last_end:
            continue
        frag = text[s:a] + HI + text[a:b] + LO + text[b:e]
        out.append(("…" if s else "") + frag.replace("\n", " ⏎ ") + ("…" if e < len(text) else ""))
        last_end = e
    return out


def ask(prompt, keys):
    while True:
        a = input(prompt).strip().lower()
        if a in keys or a in ("v", "q", "b"):
            return a
        print("  options:", ", ".join(sorted(keys)), "| v view all | b back | q quit")


def do_review():
    items = read_jsonl(ITEMS)
    if not items:
        sys.exit("No items; run: python spot_check.py sample")
    done = {v["item"]: v for v in read_jsonl(VERDICTS)}
    need = {it["conversation_hash"] for it in items}
    df = pd.read_parquet(SAMPLE, columns=["conversation_hash", "conversation"])
    convs = dict(zip(df["conversation_hash"], df["conversation"]))
    convs = {h: convs[h] for h in need if h in convs}
    del df

    print(__doc__.split("Privacy:")[0].strip().splitlines()[0])
    print("Verdicts: c correct | t real but not the user's | w user detail, wrong category | "
          "f false positive | u unsure | v view all text | b back one | q quit\n")
    order = [it for it in items]
    i = 0
    while i < len(order):
        it = order[i]
        if it["item"] in done:
            i += 1
            continue
        turns = convs.get(it["conversation_hash"])
        text = user_text(list(turns)) if turns is not None else ""
        os.system("clear")
        print(f"Item {it['item']}/{len(items)}  ({len(done)} done)   "
              f"LLM label: {it['category']}  [type: {', '.join(it['llm_types'])}; mode: {', '.join(it['llm_modes'])}]")
        print(f"context: {it['context']}   task: {it['task_type']}   user text: {len(text):,} chars\n")
        sn = snippets(text, it["category"])
        if sn:
            for s in sn:
                print("  •", s, "\n")
        else:
            print("  (no pattern match; first 1,500 chars)\n ", text[:1500].replace("\n", " ⏎ "), "\n")
        a = ask("verdict> ", VERDICT_KEYS)
        if a == "q":
            break
        if a == "b":
            prev = [x for x in order[:i] if x["item"] in done]
            if prev:
                done.pop(prev[-1]["item"])
                _rewrite(done)
                i = order.index(prev[-1])
            continue
        if a == "v":
            with tempfile.NamedTemporaryFile("w", suffix=".txt", dir=PRIV, delete=False) as tf:
                tf.write(text)
                tmp = tf.name
            try:
                subprocess.call(["less", "-R", tmp])
            finally:
                os.remove(tmp)
            continue
        rec = {"item": it["item"], "stratum": it["stratum"], "category": it["category"], "verdict": VERDICT_KEYS[a]}
        if it["stratum"].endswith("llm_only") and a in ("c", "t"):
            f = ask("format? s standard | o obfuscated/unusual | x n/a > ", FORMAT_KEYS)
            rec["format"] = FORMAT_KEYS.get(f, "not_applicable")
        done[it["item"]] = rec
        with open(VERDICTS, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        i += 1
    os.system("clear")
    print(f"{len(done)}/{len(items)} reviewed. Run: python spot_check.py summary")


def _rewrite(done):
    with open(VERDICTS, "w") as fh:
        for v in sorted(done.values(), key=lambda v: v["item"]):
            fh.write(json.dumps(v) + "\n")


# ----------------------------------------------------------------------------- summary
def do_summary():
    items = read_jsonl(ITEMS)
    latest = {}
    for v in read_jsonl(VERDICTS):
        latest[v["item"]] = v
    pools = json.load(open(os.path.join(PRIV, "pool_sizes.json")))
    os.makedirs(OUT, exist_ok=True)
    out = {"items_drawn": len(items), "items_reviewed": len(latest), "strata": {}}
    for s in STRATUM_CAT:
        vs = [v for v in latest.values() if v["stratum"] == s]
        rated = [v for v in vs if v["verdict"] != "unsure"]
        counts = {name: sum(v["verdict"] == name for v in vs) for name in VERDICT_KEYS.values()}
        k = counts["correct"]
        entry = {"pool_size": pools.get(s, 0), "drawn": sum(it["stratum"] == s for it in items),
                 "reviewed": len(vs), "counts": counts,
                 "precision_self_category": wilson(k, len(rated)),
                 "precision_any_real_identifier": wilson(k + counts["wrong_subject"] + counts["wrong_category"], len(rated))}
        p = entry["precision_self_category"]["pct"]
        if p is not None:
            entry["estimated_true_in_pool"] = round(pools.get(s, 0) * p / 100, 1)
        if s.endswith("llm_only"):
            entry["format"] = {f: sum(v.get("format") == f for v in vs) for f in FORMAT_KEYS.values()}
        out["strata"][s] = entry
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"sample": do_sample, "review": do_review, "summary": do_summary}.get(
        cmd, lambda: sys.exit("usage: python spot_check.py sample|review|summary"))()
