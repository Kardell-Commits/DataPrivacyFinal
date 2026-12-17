"""
Part B counterfactual: LLM-based redaction of the synthetic conversations (vLLM env).

Policy "llm": Qwen3-32B rewrites each user turn, replacing every detail that could help identify the writer or
another private person with a bracketed type label ([NAME], [EMPLOYER], [CITY], ...), keeping everything else
verbatim. This is the strongest policy and an upper bound on what automatic redaction can remove.
If a turn cannot be parsed after one retry it is replaced by "[REDACTED MESSAGE]" (fail closed) and counted.

Second redactor (removes the "same model wrote and redacted" confound): POLICY=llm_gptoss MODEL=openai/gpt-oss-120b
gives conversations_llm_gptoss.parquet with the SAME prompt; gpt-oss reasons (effort low) and its JSON answer is parsed.

Outputs (SYN): conversations_<POLICY>.parquet (same rows, same order), redaction_summary_<POLICY>.json
Env: SYN, SUFFIX, POLICY (llm), MODEL, REVISION, DRY_RUN
"""
import difflib
import json
import os
import re

import pandas as pd

SYN = os.environ.get("SYN", "/scratch/svf3ct/Data_Privacy/synthetic")
SUFFIX = os.environ.get("SUFFIX", "")
MODEL = os.environ.get("MODEL", "Qwen/Qwen3-32B")
REVISION = os.environ.get("REVISION", "9216db5781bf21249d130ec9da846c4624c16137")
DRY_RUN = os.environ.get("DRY_RUN", "0") == "1"
POLICY = os.environ.get("POLICY", "llm")
SYSTEM = ("You are a privacy redaction tool for chat logs that will be published for research. Rewrite the user's "
          "message, replacing every detail that could help identify the writer or any other private person with a "
          "bracketed type label: names and nicknames [NAME], emails [EMAIL], phone numbers [PHONE], street addresses "
          "[ADDRESS], ZIP codes [ZIP], cities and towns [CITY], states [STATE], employers and organizations [ORG], "
          "schools [SCHOOL], job titles and specific roles [JOB], ages and birth dates [AGE], other dates [DATE], "
          "family details [FAMILY], ethnicity, religion, nationality or other group membership [GROUP], handles and "
          "URLs [HANDLE], named projects or events [EVENT]. Keep everything else exactly as written, including typos "
          "and formatting. Do not summarize or answer the message. Return JSON: {\"text\": \"...\"}.")
SCHEMA = {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"],
          "additionalProperties": False}


def words_kept(orig, new):
    a, b = orig.split(), new.split()
    if not a:
        return 1.0
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    return sum(m.size for m in sm.get_matching_blocks()) / len(a)


def run_llm(texts):
    """Redacted text per input, or None when the output could not be parsed."""
    if DRY_RUN:
        return [re.sub(r"\b[A-Z][a-z]+\b", "[NAME]", t) for t in texts]
    from llm_io import Model
    global _llm
    if "_llm" not in globals():
        _llm = Model(MODEL, REVISION)
    caps = [min(8000, int(1.5 * _llm.ntok(t)) + 200) for t in texts]
    res = _llm.ask_json(SYSTEM, texts, SCHEMA, caps, required="text", effort="low")
    return [r["text"] if r and isinstance(r.get("text"), str) else None for r in res]


def main():
    df = pd.read_parquet(os.path.join(SYN, f"conversations{SUFFIX}.parquet"))
    idx, texts = [], []
    for i, turns in enumerate(df["conversation"]):
        for j, t in enumerate(turns):
            if t["role"] == "user" and t["content"]:
                idx.append((i, j))
                texts.append(t["content"])
    red = run_llm(texts)
    retry = [k for k, r in enumerate(red) if r is None]
    if retry:
        again = run_llm([texts[k] for k in retry])
        for k, r in zip(retry, again):
            red[k] = r
    failed = sum(r is None for r in red)
    red = [r if r is not None else "[REDACTED MESSAGE]" for r in red]
    new = [[dict(t) for t in turns] for turns in df["conversation"]]
    for (i, j), r in zip(idx, red):
        new[i][j]["content"] = r
    kept, changed = [], 0
    for old_t, new_t in zip(df["conversation"], new):
        o = " ".join(t["content"] for t in old_t if t["role"] == "user")
        n = " ".join(t["content"] for t in new_t if t["role"] == "user")
        changed += o != n
        kept.append(words_kept(o, n))
    d2 = df.copy()
    d2["conversation"] = new
    d2.to_parquet(os.path.join(SYN, f"conversations{SUFFIX}_{POLICY}.parquet"), index=False)
    summary = {POLICY: {"model": MODEL, "conversations": len(df), "turns": len(texts), "turns_failed_closed": failed,
                       "changed_pct": round(100 * changed / len(df), 1),
                       "user_words_kept_pct": round(100 * sum(kept) / len(kept), 1)}}
    json.dump(summary, open(os.path.join(SYN, f"redaction_summary{SUFFIX}_{POLICY}.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
