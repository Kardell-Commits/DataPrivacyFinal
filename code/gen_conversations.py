"""
Part B, step 2: generate WildChat-style user turns from the disclosure plans (synthetic only).

The generator model sees ONLY the planned values for one conversation (never the rest of the persona),
so a conversation can only reveal what its plan says. Every output is checked:
  present  every planned value appears (exact for names/contacts/places; word overlap for phrases)
  leaked   no unplanned persona value appears (names, contacts, address, ZIP, city, employer, school)
Failures are regenerated (new seed) up to MAX_TRIES; still-failing conversations are kept but flagged.

Inputs  (SYN dir): personas.jsonl, disclosure_plans.jsonl
Outputs (SYN dir): conversations.parquet  (conversation_hash = conversation_id, WildChat-like turns)
                   gen_report.jsonl       per conversation: tries, ok, missing, leaked
                   gen_summary.json
Env: SYN, MODEL, REVISION, MAX_TRIES (3), LIMIT (0 = all), DRY_RUN (1 = no GPU, template text)
"""
import json
import os
import random
import re
import zlib

import pandas as pd

SYN = os.environ.get("SYN", "/scratch/svf3ct/Data_Privacy/synthetic")
MODEL = os.environ.get("MODEL", "Qwen/Qwen3-32B")
REVISION = os.environ.get("REVISION") or None
MAX_TRIES = int(os.environ.get("MAX_TRIES", 3))
LIMIT = int(os.environ.get("LIMIT", 0))
DRY_RUN = os.environ.get("DRY_RUN", "0") == "1"
SUFFIX = os.environ.get("SUFFIX", "")

STATES = {"VA": "Virginia", "OH": "Ohio", "TX": "Texas", "CA": "California", "ID": "Idaho", "WI": "Wisconsin",
          "NC": "North Carolina", "AZ": "Arizona", "NE": "Nebraska", "WA": "Washington", "FL": "Florida",
          "PA": "Pennsylvania", "NY": "New York", "TN": "Tennessee", "IA": "Iowa"}
TASK_TEXT = {
    "writing_professional": "asks for help writing or polishing something for work (cover letter, email to a manager, LinkedIn summary, performance self-review)",
    "advice_personal": "asks for personal advice about a real situation in their life",
    "writing_personal": "asks for help writing something personal (a speech, a letter to family, a dating profile, an apology)",
    "information_lookup": "asks a practical question that depends on their own situation (local services, benefits, schools, commute)",
    "academic_homework": "asks for help with a class assignment or application essay",
    "coding": "asks for coding help; their own details appear in code, config, test data or a comment",
    "business_or_marketing": "asks for help with a small-business or marketing task (bio, flyer, pitch, website copy)",
    "other": "asks for help with an everyday task (planning, a form, a complaint, a recommendation)",
}
MODE_TEXT = {
    "self_description": "Mention the details naturally in their own words while explaining what they need.",
    "pasted_document": "Paste a document of theirs (resume section, cover letter draft, email draft, bio, or form) that contains the details, then ask for help with it.",
    "structured_data": "Include the details inside structured text such as JSON, CSV, a filled-in form, or a code snippet.",
}
REGISTERS = ["terse and lowercase, few sentences, minor typos", "casual and chatty", "polite and fairly formal",
             "stressed and a bit rambling", "direct and businesslike"]
EXACT = {"full_name", "email", "phone", "street_address", "online_profile", "city_or_town", "zip_code", "employer",
         "school", "job_title", "partial_name", "age", "state_or_region", "birth_date"}
LEAK_FIELDS = ["full_name", "first_name", "last_name", "email", "phone", "street_address", "online_profile", "zip_code",
               "employer", "school", "city_or_town"]
SYSTEM = ("You write realistic messages that a real person would type to an AI chatbot such as ChatGPT. "
          "Write only what the user types, never the assistant. Vary length and style like real users do. "
          "Return JSON: {\"turns\": [\"first user message\", ...]}.")
SCHEMA = {"type": "object", "properties": {"turns": {"type": "array", "items": {"type": "string"},
                                                      "minItems": 1, "maxItems": 3}},
          "required": ["turns"], "additionalProperties": False}


def norm(s):
    return re.sub(r"\s+", " ", str(s).lower()).strip()


def words(s):
    return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if len(w) > 2 and w not in {"the", "and", "for", "with"}]


def present(cat, value, text):
    t = norm(text)
    v = norm(value)
    if cat == "phone":
        digits = re.sub(r"\D", "", value)
        return digits in re.sub(r"\D", "", text)
    if cat == "state_or_region":
        return re.search(rf"\b{v}\b", t) is not None or norm(STATES.get(value, "~~")) in t
    if cat == "age":
        return re.search(rf"\b{v}\b", t) is not None
    if cat == "birth_date":
        month, rest = value.split(" ", 1)
        return month.lower() in t and rest.split(", ")[1] in t
    if cat in EXACT:
        return v in t
    w = words(value)          # phrase categories: most content words present
    return sum(x in t for x in w) >= max(1, round(0.6 * len(w)))


def leaks(persona, planned, text):
    """Unplanned persona values in the text, after removing the planned values themselves
    (so the last name inside a planned email is fine, but a separate signature 'Elena' is not)."""
    t = norm(text)
    for v in sorted(planned.values(), key=lambda x: -len(str(x))):
        t = t.replace(norm(v), " ")
    out = []
    for f in LEAK_FIELDS:
        if f in planned or (f in ("first_name", "last_name") and "full_name" in planned) \
                or (f == "first_name" and "partial_name" in planned):
            continue
        if f == "city_or_town" and "zip_code" in planned:
            continue
        if persona.get(f) is None:
            continue
        val = norm(persona[f])
        if f == "phone":
            hit = re.sub(r"\D", "", val) in re.sub(r"\D", "", t)
        else:
            hit = re.search(rf"(?<![a-z0-9]){re.escape(val)}(?![a-z0-9])", t) is not None
        if hit:
            out.append(f)
    return out


def build_prompt(plan, rng):
    n_turns = rng.choices([1, 2, 3], weights=[0.6, 0.25, 0.15])[0]
    details = "\n".join(f"- {c.replace('_', ' ')}: {v}" for c, v in plan["values"].items())
    if "state_or_region" in plan["values"]:
        details += f"\n  (state may be written as {plan['values']['state_or_region']} or {STATES.get(plan['values']['state_or_region'], '')})"
    return (f"Write {n_turns} user message(s) for one chat. The user {TASK_TEXT[plan['task_type']]}.\n"
            f"{MODE_TEXT[plan['mode']]}\nStyle: {rng.choice(REGISTERS)}.\n\n"
            f"These details are about the user themself. Include each one exactly as written "
            f"(they may be spread across messages):\n{details}\n\n"
            "Do not reveal ANY other fact about the user beyond the list: no name or signature, no other places, "
            "employer, school, job, age, birthday, family members or relationship status, health, ethnicity, "
            "religion, memberships, hobbies with places, contact details, handles or dates. "
            "If the situation involves other people, refer to them only generically (\"a coworker\", \"a friend\") "
            "and never as the user's relatives or partner. Invent the task details (the problem, the topic, the text "
            "being worked on) freely, as long as they reveal nothing else about the user. "
            "Write in first person where natural. Do not say this is an example or fictional.")


class DryRun:
    def generate(self, prompts, seeds):
        out = []
        for p in prompts:
            vals = re.findall(r"^- [a-z ]+: (.+)$", p, flags=re.M)
            out.append(json.dumps({"turns": ["hi, can you help me with something? " + "; ".join(vals)]}))
        return out


class VLLMGen:
    def __init__(self):
        from vllm import LLM
        self.llm = LLM(model=MODEL, revision=REVISION, max_model_len=8192, gpu_memory_utilization=0.92,
                       seed=0, enable_prefix_caching=True)

    def generate(self, prompts, seeds):
        from vllm import SamplingParams
        try:
            from vllm.sampling_params import StructuredOutputsParams
            mk = lambda s: SamplingParams(temperature=0.9, top_p=0.95, max_tokens=1500, seed=s,
                                          structured_outputs=StructuredOutputsParams(json=SCHEMA))
        except ImportError:
            from vllm.sampling_params import GuidedDecodingParams
            mk = lambda s: SamplingParams(temperature=0.9, top_p=0.95, max_tokens=1500, seed=s,
                                          guided_decoding=GuidedDecodingParams(json=SCHEMA))
        msgs = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}] for p in prompts]
        outs = self.llm.chat(msgs, [mk(s) for s in seeds], use_tqdm=True,
                             chat_template_kwargs={"enable_thinking": False})
        return [o.outputs[0].text for o in outs]


def main():
    out_path = os.path.join(SYN, f"conversations{SUFFIX}.parquet")
    if os.path.exists(out_path) and os.environ.get("FORCE", "0") != "1":
        raise SystemExit(f"{out_path} exists; refusing to overwrite (set FORCE=1 to replace it).")
    personas = {json.loads(l)["persona_id"]: json.loads(l) for l in open(os.path.join(SYN, f"personas{SUFFIX}.jsonl"))}
    plans = [json.loads(l) for l in open(os.path.join(SYN, f"disclosure_plans{SUFFIX}.jsonl"))]
    if LIMIT:
        plans = plans[:LIMIT]
    gen = DryRun() if DRY_RUN else VLLMGen()
    results = {p["conversation_id"]: None for p in plans}
    report = {p["conversation_id"]: {"tries": 0} for p in plans}
    todo = list(plans)
    for attempt in range(MAX_TRIES):
        if not todo:
            break
        rngs = [random.Random(f"{p['conversation_id']}-{attempt}") for p in todo]
        prompts = [build_prompt(p, r) for p, r in zip(todo, rngs)]
        seeds = [zlib.crc32(f"{p['conversation_id']}-{attempt}".encode()) % (2 ** 31) for p in todo]
        raw = gen.generate(prompts, seeds)
        next_todo = []
        for p, r in zip(todo, raw):
            cid = p["conversation_id"]
            report[cid]["tries"] = attempt + 1
            try:
                turns = [t for t in json.loads(r)["turns"] if t.strip()]
            except Exception:  # noqa: BLE001
                turns = []
            text = "\n".join(turns)
            missing = [c for c, v in p["values"].items() if not present(c, v, text)] if turns else list(p["values"])
            leaked = leaks(personas[p["persona_id"]], p["values"], text) if turns else []
            ok = bool(turns) and not missing and not leaked
            if ok or attempt == MAX_TRIES - 1 or results[cid] is None:
                results[cid] = turns
                report[cid].update({"ok": ok, "missing": missing, "leaked": leaked})
            if not ok:
                next_todo.append(p)
        todo = next_todo

    rows = []
    for p in plans:
        turns = results[p["conversation_id"]] or []
        conv = []
        for t in turns:
            conv += [{"role": "user", "content": t}, {"role": "assistant", "content": ""}]
        rows.append({"conversation_hash": p["conversation_id"], "persona_id": p["persona_id"], "conversation": conv,
                     "planned_tier": p["planned_tier"], "task_type": p["task_type"], "mode": p["mode"],
                     "gen_ok": report[p["conversation_id"]].get("ok", False)})
    pd.DataFrame(rows).to_parquet(os.path.join(SYN, f"conversations{SUFFIX}.parquet"), index=False)
    with open(os.path.join(SYN, f"gen_report{SUFFIX}.jsonl"), "w") as f:
        for cid, r in report.items():
            f.write(json.dumps({"conversation_id": cid, **r}) + "\n")
    n_ok = sum(r.get("ok", False) for r in report.values())
    summary = {"model": MODEL, "revision": REVISION, "dry_run": DRY_RUN, "conversations": len(plans), "ok": n_ok,
               "tries_hist": {k: sum(r["tries"] == k for r in report.values()) for k in range(1, MAX_TRIES + 1)},
               "missing_by_category": {}, "leaks_by_field": {}}
    for r in report.values():
        for c in r.get("missing", []):
            summary["missing_by_category"][c] = summary["missing_by_category"].get(c, 0) + 1
        for c in r.get("leaked", []):
            summary["leaks_by_field"][c] = summary["leaks_by_field"].get(c, 0) + 1
    json.dump(summary, open(os.path.join(SYN, f"gen_summary{SUFFIX}.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
