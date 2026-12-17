"""
Part B counterfactuals: apply alternative redaction policies to the synthetic conversations (Presidio env).

Policies (user turns only; replaced spans become <PRESIDIO_ANONYMIZED_TYPE>, as in the release):
  wildchat        approximation of the release's acceptance rules: PERSON only after a name cue
                  ("my name is", "I'm", "Name:", sign-offs), EMAIL always, PHONE only near a phone cue,
                  CREDIT_CARD only near "card", URL only LinkedIn; everything else detected is kept
  presidio_direct every direct-identifier detection at score >= 0.4 (PERSON, EMAIL, PHONE, URL, SSN, licence,
                  passport, bank, card, IP), no cue rules
  presidio_all    every detection at score >= 0.4, including LOCATION, DATE_TIME, NRP
The release's email skip list is NOT applied: synthetic emails use reserved example domains that the real list
would skip, and real users' emails would not be skipped.

Outputs (SYN): conversations_<policy>.parquet (same rows, same order), redaction_summary_presidio.json
Utility cost per policy: share of conversations changed, share of user words kept (word-level diff).
Env: SYN, SUFFIX, SPACY_MODEL (en_core_web_trf), POLICIES
"""
import difflib
import json
import os
import re

import pandas as pd

SYN = os.environ.get("SYN", "/scratch/svf3ct/Data_Privacy/synthetic")
SUFFIX = os.environ.get("SUFFIX", "")
SPACY_MODEL = os.environ.get("SPACY_MODEL", "en_core_web_trf")
POLICIES = os.environ.get("POLICIES", "wildchat presidio_direct presidio_all").split()
DIRECT_TYPES = {"PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER", "URL", "US_SSN", "US_DRIVER_LICENSE", "US_PASSPORT",
                "US_BANK_NUMBER", "CREDIT_CARD", "IP_ADDRESS", "US_ITIN"}
NAME_CUE = re.compile(r"(my name is|my name's|name is|i am|i'm|\bim|name\s*[:=-]|call me|this is|signed|"
                      r"sincerely|regards|best|cheers|thanks|thank you)[\s,:-]*$", re.I)
PHONE_CUE = re.compile(r"\b(phone|call|tel|telephone|number|cell|mobile|text|contact|reach)\b", re.I)


def accept(policy, r, text):
    if policy == "presidio_all":
        return r.score >= 0.4
    if policy == "presidio_direct":
        return r.entity_type in DIRECT_TYPES and r.score >= 0.4
    before, around = text[max(0, r.start - 30):r.start], text[max(0, r.start - 40):r.end + 40]
    if r.entity_type == "PERSON":
        return bool(NAME_CUE.search(before))
    if r.entity_type == "EMAIL_ADDRESS":
        return True
    if r.entity_type == "PHONE_NUMBER":
        return r.score >= 0.4 and bool(PHONE_CUE.search(around))
    if r.entity_type == "CREDIT_CARD":
        return "card" in around.lower()
    if r.entity_type == "URL":
        return "linkedin" in text[r.start:r.end].lower()
    return False


def apply(text, spans):
    """Replace accepted spans (overlaps merged, longer span wins) from the end of the text."""
    spans = sorted(spans, key=lambda s: (s[0], -(s[1] - s[0])))
    merged = []
    for s in spans:
        if merged and s[0] < merged[-1][1]:
            if s[1] > merged[-1][1]:
                merged[-1] = (merged[-1][0], s[1], merged[-1][2])
            continue
        merged.append(s)
    for start, end, etype in reversed(merged):
        text = text[:start] + f"<PRESIDIO_ANONYMIZED_{etype}>" + text[end:]
    return text


def words_kept(orig, new):
    a, b = orig.split(), new.split()
    if not a:
        return 1.0
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    return sum(m.size for m in sm.get_matching_blocks()) / len(a)


def main():
    from presidio_analyzer import AnalyzerEngine
    from presidio_analyzer.nlp_engine import NlpEngineProvider
    nlp = NlpEngineProvider(nlp_configuration={"nlp_engine_name": "spacy",
                                               "models": [{"lang_code": "en", "model_name": SPACY_MODEL}]}).create_engine()
    analyzer = AnalyzerEngine(nlp_engine=nlp, supported_languages=["en"])
    df = pd.read_parquet(os.path.join(SYN, f"conversations{SUFFIX}.parquet"))
    det = []                       # per conversation: list of per-user-turn detections
    for turns in df["conversation"]:
        per = []
        for t in turns:
            if t["role"] == "user" and t["content"]:
                per.append(analyzer.analyze(text=t["content"], language="en", score_threshold=0.0))
            else:
                per.append([])
        det.append(per)
    summary = {}
    for policy in POLICIES:
        new_convs, changed, kept, etypes = [], 0, [], {}
        for turns, per in zip(df["conversation"], det):
            out, orig_txt, new_txt = [], [], []
            for t, res in zip(turns, per):
                if t["role"] != "user":
                    out.append(dict(t))
                    continue
                spans = [(r.start, r.end, r.entity_type) for r in res if accept(policy, r, t["content"])]
                for _, _, e in spans:
                    etypes[e] = etypes.get(e, 0) + 1
                nt = apply(t["content"], spans)
                out.append({"role": "user", "content": nt})
                orig_txt.append(t["content"])
                new_txt.append(nt)
            changed += "".join(orig_txt) != "".join(new_txt)
            kept.append(words_kept(" ".join(orig_txt), " ".join(new_txt)))
            new_convs.append(out)
        d2 = df.copy()
        d2["conversation"] = new_convs
        d2.to_parquet(os.path.join(SYN, f"conversations{SUFFIX}_{policy}.parquet"), index=False)
        summary[policy] = {"conversations": len(df), "changed_pct": round(100 * changed / len(df), 1),
                           "user_words_kept_pct": round(100 * sum(kept) / len(kept), 1),
                           "spans_replaced_by_type": dict(sorted(etypes.items(), key=lambda x: -x[1]))}
    json.dump(summary, open(os.path.join(SYN, f"redaction_summary{SUFFIX}_presidio.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
