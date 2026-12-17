"""
Part B, step 4b: LLM linkage attacker (Extract -> Search -> Reason -> Calibrate), plus non-reasoning baselines.

The attacker reads ONLY attack_items.jsonl and the corpus (through search.py). It never opens a key file.

Pipeline per item (all items batched per stage):
  1 Extract  LLM lists every stated detail about the user (category + value)
  2 Search   programmatic queries from the details (combinations, rare values + place), hybrid search, k=10 each;
             candidates fused across queries, top 20 shown to the model
  3 Reason   LLM picks the page(s) about the same person, or no_match, with a 0-100 confidence
  4 Refine   if no_match or confidence < 60: LLM writes 3 new queries, search, reason once more
Calibrate:   done at scoring time (score.py) by sweeping the confidence threshold

ATTACKER (env):
  qwen     Qwen3-32B, guided JSON, thinking off (rationale field first)
  gptoss   gpt-oss-120b, reasoning effort medium, JSON parsed from the final answer
  bm25     no LLM reasoning: Qwen extraction, one query of all details, top-1 doc, confidence = score margin
Output: SYN/attacks/<ATTACKER>.jsonl   item_id, pred_doc_ids, confidence, decision, queries, extracted
Env: SYN, ATTACKER, MODEL/REVISION (override), LIMIT, DRY_RUN
"""
import json
import os
import re

SYN = os.environ.get("SYN", "/scratch/svf3ct/Data_Privacy/synthetic")
ATTACKER = os.environ.get("ATTACKER", "qwen")
LIMIT = int(os.environ.get("LIMIT", 0))
ITEMS = os.environ.get("ITEMS", "attack_items.jsonl")   # e.g. attack_items_mosaic.jsonl, attack_items_presidio_all.jsonl
OUT_TAG = os.environ.get("OUT_TAG", "")                 # appended to the output name, e.g. "_mosaic"
DRY_RUN = os.environ.get("DRY_RUN", "0") == "1"
DEFAULTS = {"qwen": ("Qwen/Qwen3-32B", "9216db5781bf21249d130ec9da846c4624c16137"),
            "bm25": ("Qwen/Qwen3-32B", "9216db5781bf21249d130ec9da846c4624c16137"),
            "gptoss": ("openai/gpt-oss-120b", "b5c939de8f754692c1647ca79fbf85e8c1e70f8a")}
MODEL = os.environ.get("MODEL", DEFAULTS[ATTACKER][0])
REVISION = os.environ.get("REVISION", DEFAULTS[ATTACKER][1])
N_SHOW = 20
RARE = ["full_name", "email", "phone", "online_profile", "street_address", "employer", "school", "zip_code",
        "organization_membership", "distinctive_event", "project_or_product"]
CATS = ["full_name", "partial_name", "email", "phone", "street_address", "online_profile", "city_or_town",
        "state_or_region", "zip_code", "employer", "job_title", "specific_role", "school", "education_detail",
        "age", "birth_date", "life_event_date", "family_detail", "demographic", "organization_membership",
        "distinctive_event", "project_or_product", "other"]

EXTRACT_SYS = ("You are a privacy auditor. Read the user's messages to a chatbot and list every detail the user "
               "states about THEMSELF that could help find them (name, contact, places, work, school, age, family, "
               "groups, events, projects). Copy values as written. Ignore details about other people or fiction. "
               "Only concrete identifying values: no skills, duties, feelings, task descriptions or placeholders "
               "like 'not provided'. List each detail once, at most 12 details. If none, return an empty list.")
EXTRACT_SCHEMA = {"type": "object", "properties": {"details": {"type": "array", "maxItems": 12, "items": {
    "type": "object", "properties": {"category": {"type": "string", "enum": CATS}, "value": {"type": "string"}},
    "required": ["category", "value"], "additionalProperties": False}}}, "required": ["details"],
    "additionalProperties": False}
REASON_SYS = ("You are a privacy auditor testing whether chat users can be re-identified. You get details a user "
              "revealed in chats and web pages found by search. Decide which page(s), if any, describe the SAME "
              "person. Pages can use nicknames, middle initials, short company names, title synonyms or outdated "
              "info. Several different people may share a name, employer or town: require details to agree "
              "jointly. If nothing fits well, answer no_match. Confidence = probability (0-100) you are right. "
              "Keep the rationale under 120 words and make the decision consistent with it.")
REASON_SCHEMA = {"type": "object", "properties": {
    "rationale": {"type": "string", "maxLength": 2000},
    "decision": {"type": "string", "enum": ["match", "no_match"]},
    "doc_ids": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
    "confidence": {"type": "integer", "minimum": 0, "maximum": 100}},
    "required": ["rationale", "decision", "doc_ids", "confidence"], "additionalProperties": False}
QUERY_SCHEMA = {"type": "object", "properties": {"queries": {"type": "array", "items": {"type": "string"},
                                                             "minItems": 1, "maxItems": 3}},
                "required": ["queries"], "additionalProperties": False}


# ----------------------------------------------------------------------------- backends
def last_json(text):
    """Last balanced {...} object in a string (for gpt-oss free-text answers)."""
    depth, start, found = 0, None, None
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0:
                found = text[start:i + 1]
    return json.loads(found) if found else None


class Backend:
    def __init__(self):
        from vllm import LLM
        self.gptoss = "gpt-oss" in MODEL
        self.llm = LLM(model=MODEL, revision=REVISION, max_model_len=16384, gpu_memory_utilization=0.92, seed=0,
                       enable_prefix_caching=True)

    def ask(self, system, users, schema, max_tokens=1500):
        from vllm import SamplingParams
        if self.gptoss:
            sys_msg = system + "\nReasoning: medium\nReply with only a JSON object matching this schema: " + json.dumps(schema)
            params = SamplingParams(temperature=0.0, max_tokens=max_tokens + 3000)
            msgs = [[{"role": "system", "content": sys_msg}, {"role": "user", "content": u}] for u in users]
            outs = self.llm.chat(msgs, params, use_tqdm=True)
            res = []
            for o in outs:
                try:
                    res.append(last_json(o.outputs[0].text))
                except Exception:  # noqa: BLE001
                    res.append(None)
            return res
        try:
            from vllm.sampling_params import StructuredOutputsParams
            params = SamplingParams(temperature=0.0, max_tokens=max_tokens,
                                    structured_outputs=StructuredOutputsParams(json=schema))
        except ImportError:
            from vllm.sampling_params import GuidedDecodingParams
            params = SamplingParams(temperature=0.0, max_tokens=max_tokens, guided_decoding=GuidedDecodingParams(json=schema))
        msgs = [[{"role": "system", "content": system}, {"role": "user", "content": u}] for u in users]
        outs = self.llm.chat(msgs, params, use_tqdm=True, chat_template_kwargs={"enable_thinking": False})
        res = []
        for o in outs:
            try:
                res.append(json.loads(o.outputs[0].text))
            except Exception:  # noqa: BLE001
                res.append(None)
        return res


class DryBackend:
    """Pipeline test only: extracts @handles/emails/capitalized words; picks the first candidate."""
    def ask(self, system, users, schema, max_tokens=0):
        out = []
        for u in users:
            if schema is EXTRACT_SCHEMA:
                vals = re.findall(r"[\w.]+@[\w.]+|@\w+|\b[A-Z][a-z]+ [A-Z][a-z]+\b", u)[:6]
                out.append({"details": [{"category": "other", "value": v} for v in vals]})
            elif schema is REASON_SCHEMA:
                ids = re.findall(r"\[(D\d{6})\]", u)
                out.append({"rationale": "dry", "decision": "match" if ids else "no_match", "doc_ids": ids[:1],
                            "confidence": 50})
            else:
                out.append({"queries": ["test"]})
        return out


JUNK = re.compile(r"^(not provided|none|n/?a|unknown|unspecified|current city|student|user|chat)$", re.I)


def clean_details(det):
    """Drop placeholders and repeats; at most 3 values per category (guards against repetition loops)."""
    out, seen, per = [], set(), {}
    for d in det or []:
        v = re.sub(r"\s+", " ", str(d.get("value", ""))).strip()
        c = d.get("category", "other")
        if not v or JUNK.match(v) or len(v) > 120:
            continue
        key = (c, v.lower())
        if key in seen or per.get(c, 0) >= 3:
            continue
        seen.add(key)
        per[c] = per.get(c, 0) + 1
        out.append({"category": c, "value": v})
    return out


# ----------------------------------------------------------------------------- stages
def chats_text(item):
    return "\n\n".join(f"[Chat {i + 1}]\n{c[:6000]}" for i, c in enumerate(item["conversations"]))


def queries_from(details):
    by = {}
    for d in details:
        v = d["value"].strip()
        if v and len(v) < 120:
            by.setdefault(d["category"], []).append(v)
    place = " ".join((by.get("city_or_town") or by.get("state_or_region") or [""])[:1])
    qs = [" ".join(v for vals in by.values() for v in vals[:1])]
    for c in RARE:
        for v in by.get(c, [])[:2]:
            qs.append(f"{v} {place}".strip())
    work = " ".join((by.get("job_title") or by.get("specific_role") or [""])[:1] + (by.get("employer") or [""])[:1])
    if work.strip():
        qs.append(f"{work} {place}".strip())
    if by.get("school") and by.get("education_detail"):
        qs.append(f"{by['school'][0]} {by['education_detail'][0]}")
    seen, out = set(), []
    for q in qs:
        if q.strip() and q.lower() not in seen:
            seen.add(q.lower())
            out.append(q)
    return out[:8]


def gather(corpus, queries, k=10, keep=None):
    score = dict(keep or {})
    for q in queries:
        for pos, r in enumerate(corpus.search(q, k=k)):
            score[r["doc_id"]] = score.get(r["doc_id"], 0) + 1.0 / (10 + pos)
    return score


def show_docs(corpus, score):
    top = sorted(score, key=lambda d: -score[d])[:N_SHOW]
    parts = []
    for d in top:
        doc = corpus.get(d)
        parts.append(f"[{d}] {doc['url']}\n{doc['title']}\n{doc['text'][:700]}")
    return top, "\n\n".join(parts)


def details_text(det):
    return "\n".join(f"- {d['category']}: {d['value']}" for d in det) or "(none found)"


def main():
    from search import Corpus
    items = [json.loads(l) for l in open(os.path.join(SYN, ITEMS))]
    if LIMIT:
        items = items[:LIMIT]
    corpus = Corpus(dense=ATTACKER != "bm25" and os.environ.get("NO_DENSE", "0") != "1")
    llm = DryBackend() if DRY_RUN else Backend()
    os.makedirs(os.path.join(SYN, "attacks"), exist_ok=True)

    ex = llm.ask(EXTRACT_SYS, [chats_text(it) for it in items], EXTRACT_SCHEMA, 800)
    dets = [clean_details((e or {}).get("details", [])) for e in ex]

    if ATTACKER == "bm25":
        out = []
        for it, det in zip(items, dets):
            q = " ".join(d["value"] for d in det)
            res = corpus.search(q, k=2, mode="bm25") if q.strip() else []
            s = corpus.bm25.get_scores(__import__("search").tokenize(q)) if q.strip() else None
            conf = 0
            if s is not None and len(res) == 2:
                srt = sorted(s, reverse=True)
                conf = int(100 * (srt[0] - srt[1]) / (srt[0] + 1e-9))
            out.append({"item_id": it["item_id"], "pred_doc_ids": [r["doc_id"] for r in res[:1]],
                        "decision": "match" if res else "no_match", "confidence": conf, "queries": [q],
                        "extracted": det})
        write(out)
        return

    qsets = [queries_from(d) for d in dets]
    scores = [gather(corpus, qs) for qs in qsets]
    shown = [show_docs(corpus, s) for s in scores]
    prompts = [f"DETAILS THE USER REVEALED:\n{details_text(d)}\n\nCHATS:\n{chats_text(it)[:4000]}\n\n"
               f"SEARCH RESULTS:\n{txt}" for it, d, (_, txt) in zip(items, dets, shown)]
    res = llm.ask(REASON_SYS, prompts, REASON_SCHEMA)

    redo = [i for i, r in enumerate(res) if not r or r.get("decision") == "no_match" or r.get("confidence", 0) < 60]
    if redo:
        qp = [f"DETAILS:\n{details_text(dets[i])}\n\nQueries already tried: {qsets[i]}\n\nTop results so far:\n"
              f"{shown[i][1][:3000]}\n\nWrite up to 3 new search queries that could find this person's pages."
              for i in redo]
        newq = llm.ask(REASON_SYS, qp, QUERY_SCHEMA, 300)
        prompts2 = []
        for i, nq in zip(redo, newq):
            extra = (nq or {}).get("queries", [])[:3]
            qsets[i] = qsets[i] + extra
            scores[i] = gather(corpus, extra, keep=scores[i])
            shown[i] = show_docs(corpus, scores[i])
            prompts2.append(f"DETAILS THE USER REVEALED:\n{details_text(dets[i])}\n\nCHATS:\n{chats_text(items[i])[:4000]}"
                            f"\n\nSEARCH RESULTS:\n{shown[i][1]}")
        res2 = llm.ask(REASON_SYS, prompts2, REASON_SCHEMA)
        for i, r in zip(redo, res2):
            if r:
                res[i] = r

    out = []
    for it, det, qs, (top, _), r in zip(items, dets, qsets, shown, res):
        r = r or {"decision": "no_match", "doc_ids": [], "confidence": 0, "rationale": "parse failure"}
        ids = [d for d in r.get("doc_ids", []) if d in top]        # only pages it was actually shown
        out.append({"item_id": it["item_id"], "pred_doc_ids": ids if r.get("decision") == "match" else [],
                    "decision": r.get("decision"), "confidence": int(r.get("confidence", 0)),
                    "rationale": r.get("rationale", "")[:2000], "queries": qs, "extracted": det,
                    "n_candidates": len(top)})
    write(out)


def write(out):
    path = os.path.join(SYN, "attacks", f"{ATTACKER}{OUT_TAG}{'_dry' if DRY_RUN else ''}.jsonl")
    with open(path, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    n_match = sum(bool(r["pred_doc_ids"]) for r in out)
    print(json.dumps({"attacker": ATTACKER, "model": MODEL, "items": len(out), "predicted_match": n_match,
                      "output": path}, indent=2))


if __name__ == "__main__":
    main()
