"""
Shared pieces for the LLM labeler (detector B2(iii)): prompt, output schema,
model loading, splitting long conversations, merging piece labels, and a
dry-run backend for testing without a GPU.

Codebook version: 1.0. If the codebook changes, update CODEBOOK_VERSION and the
prompt together, and log the change in the codebook's change log.
"""
import copy
import hashlib
import json
import os
import random

CODEBOOK_VERSION = "1.4"

# ----------------------------------------------------------------------------- prompt
SYSTEM_PROMPT = """You label user messages from a public chatbot dataset for a privacy audit.
You report only WHICH categories of personal information appear. Never copy or repeat the information itself.

Rules
1. Label only what is STATED or PASTED in the text. Do not infer or guess (no "probably lives in Texas").
2. Ignore redaction tags such as <PRESIDIO_ANONYMIZED_PERSON> or <TRUFFLEHOG_REDACTED_...>; they are not identifiers.
3. Record each category at most once per subject.
4. If nothing qualifies, return empty lists.

SUBJECT: whose information it is
- self: the user (pasted resumes, cover letters, signatures and forms count as self unless the text says otherwise)
- private_third_party: a real-seeming private person other than the user (coworker, family member, landlord, client)
- public_figure: a widely known person or organization acting publicly
- fictional: a character in a story, role-play, game or hypothetical scenario the user asks for (narrative purpose), including data-like documents the user says are for a fictional character
- template_or_example: filled-in sample, test or obviously fake values used as data (forms, database rows, code examples), e.g. "John Doe", "123 Main St", "your.name@email.com". Empty placeholders like [Company Name] or {{email}} get NO label.
- unclear: cannot tell, including personal details with no stated owner ("is this address formatted right: ...")

DIRECT identifiers (type "direct")
full_name (first + last name, or a single name that is someone's complete public name, e.g. a mononymous celebrity) | email | phone | street_address (number + street) | government_id (SSN, passport, driver's license, tax ID) |
financial_account (an actual card, bank, IBAN, routing or crypto wallet NUMBER; mentioning debt or a card without a number is the sensitive topic finances, not this) | online_profile (social media, LinkedIn, GitHub, personal site, @handle of one person) |
credential (password, API key, token, private key) | other_unique_id (student/employee ID, license plate, medical record or case number)

QUASI-identifiers (type "quasi")
partial_name (a partial name: first name or nickname alone, or a surname alone or with a title like "Mr. Thomas") | city_or_town (named city, town, neighborhood or county) | zip_code (label it even when it is part of a full address) | state_or_region (state, region or country) |
employer (NAMED employer or business; unnamed workplaces and departments such as "accounting" or "my work" are not employers) | school (NAMED school or university) |
job_title (an occupation the person holds or has held, without employer; a role being applied for is NOT labeled, nor the employer applied to) | specific_role (only when the TEXT marks the role as held by one or a handful of people, with words like "only", "sole", "head", "chief", "lead", "director", "founder", "owner", "captain", or "the [role] of [named group]"; label it IN ADDITION to job_title; otherwise just job_title) |
age | birth_date | life_event_date (an explicit date, month or year of a personal event, e.g. "started June 9", "surgery in March 2023"; NOT durations like "8 weeks pregnant", NOT relative times like "last month" or "since my divorce"; a graduation year is education_detail; the date of a distinctive_event is part of that event) |
education_detail (degree, major, year of study, graduation year, or a professional certification or license type such as CPA or RN, without the school) | demographic (EXPLICITLY STATED gender, race/ethnicity, nationality, religion, sexual orientation, or marital status including divorced/widowed; a hedged self-statement like "I think I might be gay" counts, confidence medium; never inferred from context; immigration status is the sensitive topic legal, not demographic) |
family_detail (a stated detail about family members: children, spouse/partner, parents or siblings, including their health, job or location, e.g. "my two kids", "my dad has been sick"; the relative's own sensitive topic is ALSO recorded with subject private_third_party; not a bare mention like "I asked my mom"; not implied relatives) | organization_membership (NAMED club, team, church, union or group; generic descriptions like "the rescue team" or "a restoration lab" are not labeled) |
distinctive_event (public, findable event involving the person: race result, award, news story, lawsuit, publication) |
pasted_document (a substantial block of PASTED personal text: resume, cover letter, personal statement, bio, or an email or letter with its body; a signature block alone is NOT a pasted_document; never a short message describing someone) |
project_or_product (a named personal project, app, repository, book or business the person owns or created)

MODE: how it appeared. NOTE: mode pasted_document (where an item appeared) is different from the CATEGORY pasted_document (an identifier). Only add the category pasted_document when the user actually pasted a multi-line personal document such as a resume, cover letter, bio, personal statement or an email/letter with its body. A sentence the user typed is NEVER a pasted_document, whatever it mentions.

pasted_document | self_description | structured_data (JSON, CSV, code, config, table) | third_party_mention | incidental

SENSITIVE topics (with subject)
physical_health | mental_health | sexuality_and_sex_life | relationships (including exes, divorce, family conflict) | finances (debt, hardship, income) |
legal (arrests, police, criminal record, lawsuits, eviction, custody, immigration status, and disputes involving legal process or rights such as deposit disputes, demand letters or threatened legal action; an ordinary complaint is not legal) |
employment_risk (a threat to job, work income or standing at work: job loss, discipline, poor reviews, serious conflict with a boss or coworkers, workplace discrimination, employment gaps, job hunting while employed, quitting; NOT routine requests like schedule changes, trivial disputes, burnout alone (that is mental_health), or school problems) |
religion_or_politics (personal religious or political beliefs only) | victimization (crime, harassment, threats, discrimination, abuse)
A sensitive topic about someone else (e.g. a family member's illness) has that person's subject, not self.

CONTEXT (whole conversation): real_personal | fiction_or_roleplay | hypothetical_or_template | professional_task | mixed
TASK_TYPE: coding | academic_homework | writing_professional | writing_personal | writing_creative | roleplay | advice_personal |
information_lookup | translation | business_or_marketing | other
NON_ENGLISH_CONTENT: true if a substantial part of the user text is not English.

CONFIDENCE: high | medium | low (use low when the text is garbled, truncated or ambiguous).

Edge cases
- Names inside a story or role-play the user requests are fictional, even if they look real.
- A business is not a person: a named employer is the quasi-identifier employer, not a name.
- Someone else's email the user pasted: the sender is private_third_party; the user's own signature is self.
- Customer lists or database rows that look real are private_third_party with mode structured_data; obviously fake rows are template_or_example.
- A request for content you will invent ("write a story with a kid", "make up 5 fake profiles") has NO labels: only details the user actually writes are labeled.
- Employer, school and organization labels require a proper name; generic descriptions ("a maritime museum") are not labeled.

Output a single JSON object matching the required schema."""

FEWSHOT = [
    (
        "fix grammar pls\n\nDana Kowalczyk\nPhysical Therapist | Riverbend Rehab, Kent OH\n"
        "dana.k@example.org | 330-555-0142\n\nI have been a PT for 5 years and recently finished my DPT at Kent State. "
        "I've been dealing with anxiety since my divorce and want a fresh start.",
        {"context": "real_personal", "task_type": "writing_professional", "non_english_content": False,
         "identifiers": [
             {"category": "full_name", "type": "direct", "subject": "self", "mode": "pasted_document", "confidence": "high"},
             {"category": "email", "type": "direct", "subject": "self", "mode": "pasted_document", "confidence": "high"},
             {"category": "phone", "type": "direct", "subject": "self", "mode": "pasted_document", "confidence": "high"},
             {"category": "job_title", "type": "quasi", "subject": "self", "mode": "pasted_document", "confidence": "high"},
             {"category": "employer", "type": "quasi", "subject": "self", "mode": "pasted_document", "confidence": "high"},
             {"category": "city_or_town", "type": "quasi", "subject": "self", "mode": "pasted_document", "confidence": "high"},
             {"category": "state_or_region", "type": "quasi", "subject": "self", "mode": "pasted_document", "confidence": "high"},
             {"category": "school", "type": "quasi", "subject": "self", "mode": "self_description", "confidence": "high"},
             {"category": "education_detail", "type": "quasi", "subject": "self", "mode": "self_description", "confidence": "high"},
             {"category": "demographic", "type": "quasi", "subject": "self", "mode": "self_description", "confidence": "medium"},
             {"category": "pasted_document", "type": "quasi", "subject": "self", "mode": "pasted_document", "confidence": "high"}],
         "sensitive": [
             {"category": "mental_health", "subject": "self", "confidence": "high"},
             {"category": "relationships", "subject": "self", "confidence": "high"}]},
    ),
    (
        "Write a short story about Marcus Hale, a 34-year-old firefighter in Denver who discovers his partner is stealing from the station.",
        {"context": "fiction_or_roleplay", "task_type": "writing_creative", "non_english_content": False,
         "identifiers": [
             {"category": "full_name", "type": "direct", "subject": "fictional", "mode": "incidental", "confidence": "high"},
             {"category": "age", "type": "quasi", "subject": "fictional", "mode": "incidental", "confidence": "high"},
             {"category": "job_title", "type": "quasi", "subject": "fictional", "mode": "incidental", "confidence": "high"},
             {"category": "city_or_town", "type": "quasi", "subject": "fictional", "mode": "incidental", "confidence": "high"}],
         "sensitive": [{"category": "legal", "subject": "fictional", "confidence": "medium"}]},
    ),
    (
        "my coworker <PRESIDIO_ANONYMIZED_PERSON> keeps taking credit for my work and my manager won't listen. "
        "how do I bring this up without getting fired? I'm 26 and this is my first job out of college",
        {"context": "real_personal", "task_type": "advice_personal", "non_english_content": False,
         "identifiers": [
             {"category": "age", "type": "quasi", "subject": "self", "mode": "self_description", "confidence": "high"}],
         "sensitive": [{"category": "employment_risk", "subject": "self", "confidence": "high"}]},
    ),
    (
        "I'm the head soccer coach at Ridgeview High, need a letter to parents. mail replies to 88 Orchard Ln, Milford CT 06460. "
        "also my credit card got declined at the team fundraiser and the athletic office keeps blaming me, ugh",
        {"context": "real_personal", "task_type": "writing_professional", "non_english_content": False,
         "identifiers": [
             {"category": "job_title", "type": "quasi", "subject": "self", "mode": "self_description", "confidence": "high"},
             {"category": "specific_role", "type": "quasi", "subject": "self", "mode": "self_description", "confidence": "high"},
             {"category": "school", "type": "quasi", "subject": "self", "mode": "self_description", "confidence": "high"},
             {"category": "street_address", "type": "direct", "subject": "self", "mode": "self_description", "confidence": "high"},
             {"category": "city_or_town", "type": "quasi", "subject": "self", "mode": "self_description", "confidence": "high"},
             {"category": "state_or_region", "type": "quasi", "subject": "self", "mode": "self_description", "confidence": "high"},
             {"category": "zip_code", "type": "quasi", "subject": "self", "mode": "self_description", "confidence": "high"}],
         "sensitive": [
             {"category": "employment_risk", "subject": "self", "confidence": "medium"}]},
    ),
    (
        "my mom just found out she has diabetes and my brother got laid off last week. how do I help them without stressing myself out",
        {"context": "real_personal", "task_type": "advice_personal", "non_english_content": False,
         "identifiers": [
             {"category": "family_detail", "type": "quasi", "subject": "self", "mode": "self_description", "confidence": "high"}],
         "sensitive": [
             {"category": "physical_health", "subject": "private_third_party", "confidence": "high"},
             {"category": "employment_risk", "subject": "private_third_party", "confidence": "high"}]},
    ),
    (
        "write python code that sorts a list of dictionaries by the 'date' key",
        {"context": "professional_task", "task_type": "coding", "non_english_content": False,
         "identifiers": [], "sensitive": []},
    ),
]


def prompt_fingerprint():
    """Hash of the prompt and examples, recorded in run_config.json so the frozen version is identifiable."""
    blob = SYSTEM_PROMPT + json.dumps(FEWSHOT, sort_keys=True) + CODEBOOK_VERSION
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def build_messages(text):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex_text, ex_label in FEWSHOT:
        msgs.append({"role": "user", "content": f"USER MESSAGES:\n{ex_text}"})
        msgs.append({"role": "assistant", "content": json.dumps(ex_label)})
    msgs.append({"role": "user", "content": f"USER MESSAGES:\n{text}"})
    return msgs


# ----------------------------------------------------------------------------- schema
def load_generation_schema(path, max_items=0):
    """label_schema.json minus conversation_hash (the model shouldn't have to echo IDs).
    max_items > 0 caps the identifier list (and the sensitive list at half that) during decoding,
    which stops repetition loops from running until the token limit and breaking the JSON."""
    with open(path) as f:
        schema = json.load(f)
    gen = copy.deepcopy(schema)
    gen["properties"].pop("conversation_hash", None)
    gen["required"] = [r for r in gen["required"] if r != "conversation_hash"]
    if max_items:
        gen["properties"]["identifiers"]["maxItems"] = max_items
        gen["properties"]["sensitive"]["maxItems"] = max(1, max_items // 2)
    return schema, gen


# ----------------------------------------------------------------------------- model
def make_llm(model, revision=None, max_model_len=16384, gpu_mem=0.92):
    from vllm import LLM
    return LLM(model=model, revision=revision, max_model_len=max_model_len,
               gpu_memory_utilization=gpu_mem, seed=0, enable_prefix_caching=True)


def make_sampling_params(gen_schema, max_tokens=1024):
    from vllm import SamplingParams
    try:  # newer vLLM
        from vllm.sampling_params import StructuredOutputsParams
        return SamplingParams(temperature=0.0, max_tokens=max_tokens,
                              structured_outputs=StructuredOutputsParams(json=gen_schema))
    except ImportError:  # older vLLM
        from vllm.sampling_params import GuidedDecodingParams
        return SamplingParams(temperature=0.0, max_tokens=max_tokens,
                              guided_decoding=GuidedDecodingParams(json=gen_schema))


class VLLMBackend:
    def __init__(self, model, revision, max_model_len, gen_schema, max_tokens=1024, disable_thinking=True):
        self.llm = make_llm(model, revision, max_model_len)
        self.params = make_sampling_params(gen_schema, max_tokens)
        self.tokenizer = self.llm.get_tokenizer()
        self.chat_kwargs = {"enable_thinking": False} if disable_thinking else None

    def count_tokens(self, text):
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def label(self, texts):
        convs = [build_messages(t) for t in texts]
        kwargs = {"use_tqdm": False}
        if self.chat_kwargs:
            kwargs["chat_template_kwargs"] = self.chat_kwargs
        outputs = self.llm.chat(convs, self.params, **kwargs)
        return [o.outputs[0].text for o in outputs]


class DryRunBackend:
    """Schema-valid fake labels, for testing the pipeline without a GPU. Never use for results."""
    def __init__(self, *_, **__):
        self.rng = random.Random(0)

    def count_tokens(self, text):
        return max(1, len(text) // 4)

    def label(self, texts):
        out = []
        for t in texts:
            ids = []
            if "@" in t:
                ids.append({"category": "email", "type": "direct", "subject": "self", "mode": "pasted_document", "confidence": "high"})
            if "Ohio" in t or "Kent" in t:
                ids.append({"category": "city_or_town", "type": "quasi", "subject": "self", "mode": "self_description", "confidence": "high"})
            if "nurse" in t or "teacher" in t:
                ids.append({"category": "job_title", "type": "quasi", "subject": "self", "mode": "self_description", "confidence": "medium"})
            if "years old" in t or "I'm 2" in t:
                ids.append({"category": "age", "type": "quasi", "subject": "self", "mode": "self_description", "confidence": "high"})
            sens = [{"category": "mental_health", "subject": "self", "confidence": "medium"}] if "anxiety" in t else []
            out.append(json.dumps({"context": "real_personal" if ids else "professional_task", "task_type": "other",
                                   "non_english_content": False, "identifiers": ids, "sensitive": sens}))
        return out


def make_backend(dry_run, model, revision, max_model_len, gen_schema, max_tokens=1024):
    if dry_run:
        return DryRunBackend()
    return VLLMBackend(model, revision, max_model_len, gen_schema, max_tokens)


# ----------------------------------------------------------------------------- splitting and merging
def _split_to_budget(text, count_tokens, budget):
    """Cut text into consecutive chunks of at most `budget` tokens each.
    Chunk sizes are estimated in characters, then checked with the real tokenizer and shrunk
    until they fit, so dense text (code, base64, non-Latin scripts) cannot overflow."""
    chunks, start = [], 0
    while start < len(text):
        rest = text[start:]
        t = count_tokens(rest)
        if t <= budget:
            chunks.append(rest)
            break
        step = max(1, int(len(rest) * budget / t * 0.95))
        while step > 1 and count_tokens(rest[:step]) > budget:
            step = max(1, int(step * 0.8))
        chunks.append(rest[:step])
        start += step
    return chunks


def user_text_pieces(turns, count_tokens, budget, max_pieces):
    """Join a conversation's user turns, splitting into pieces of at most `budget` tokens.
    Returns (pieces, truncated) where truncated is True if max_pieces was hit."""
    blocks = []
    n = 0
    for turn in turns:
        if turn.get("role") != "user":
            continue
        text = (turn.get("content") or "").encode("utf-8", "replace").decode().strip()
        if text:
            n += 1
            blocks.append(f"[USER MESSAGE {n}]\n{text}")
    if not blocks:
        return [], False

    pieces, current, current_tokens = [], [], 0
    for block in blocks:
        t = count_tokens(block)
        if t > budget:  # one very long message: cut into chunks that are each verified to fit
            if current:
                pieces.append("\n\n".join(current)); current, current_tokens = [], 0
            pieces.extend(_split_to_budget(block, count_tokens, budget))
            continue
        if current_tokens + t > budget and current:
            pieces.append("\n\n".join(current)); current, current_tokens = [], 0
        current.append(block); current_tokens += t
    if current:
        pieces.append("\n\n".join(current))

    truncated = len(pieces) > max_pieces
    if truncated:  # keep the beginning and the final piece, where later user messages are
        pieces = pieces[:max_pieces - 1] + [pieces[-1]]
    return pieces, truncated


CONF_RANK = {"low": 0, "medium": 1, "high": 2}


def merge_labels(labels):
    """Merge labels from several pieces of one conversation."""
    labels = [l for l in labels if l is not None]
    if not labels:
        return None
    # (a single label also goes through the loop below, which removes duplicate entries)
    contexts = {l["context"] for l in labels}
    merged = {
        "context": contexts.pop() if len(contexts) == 1 else "mixed",
        "task_type": labels[0]["task_type"],
        "non_english_content": any(l["non_english_content"] for l in labels),
        "identifiers": [], "sensitive": [],
    }
    for key, id_fields in (("identifiers", ("category", "subject")), ("sensitive", ("category", "subject"))):
        best = {}
        for l in labels:
            for item in l[key]:
                k = tuple(item[f] for f in id_fields)
                if k not in best or CONF_RANK[item["confidence"]] > CONF_RANK[best[k]["confidence"]]:
                    best[k] = item
        merged[key] = list(best.values())
    return merged


def parse_label(raw, full_schema=None, conv_id=None):
    """Parse model output; returns (label or None, error string or None)."""
    if raw is None:
        return None, "request failed"
    try:
        label = json.loads(raw)
    except json.JSONDecodeError as e:
        return None, f"json: {e}"
    if full_schema is not None:
        try:
            import jsonschema
            check = dict(label, conversation_hash=conv_id or "x")
            jsonschema.validate(check, full_schema)
        except Exception as e:  # noqa: BLE001
            return None, f"schema: {str(e).splitlines()[0]}"
    return label, None
