# Residual Identifier Codebook — WildChat Audit (Part A)

**Version:** 1.4 (draft) · **Frozen on:** 2026-12-01 (fill in before labeling any real conversation)
**Applies to:** steps A2–A3 (LLM detection and labeling), and to the synthetic personas in Part B, which must be labeled with the same rules.

---

## 0. Purpose and principles

This codebook defines what counts as identifying or sensitive information in a WildChat conversation and how each conversation is labeled. It is frozen before any real conversation is examined, so that definitions cannot drift toward the results.

1. **The LLM labels; code decides.** The labeler only reports *which categories appear* and their attributes. Identifiability tiers and all statistics are computed afterward by deterministic code from those labels (Section 7). This keeps the tier definition exact and identical for real and synthetic data.
2. **No spans leave the labeler.** Output contains category names, counts and flags only, never the identifying text itself.
3. **Label what is present, not what can be guessed.** A category is recorded only if it is stated or directly pasted in the text. Inferences ("probably lives in Texas because of the slang") are not recorded in Part A. Inference is what Part B measures.
4. **When in doubt, record the uncertainty, not a guess.** Use `subject: "unclear"` or `confidence: "low"` instead of forcing a category.

---

## 1. Unit of analysis

- **Unit:** one conversation (`conversation_hash`).
- **Text labeled:** **user turns only.** Assistant turns are excluded because they are model output: they repeat user details (double counting) or invent names and places (false positives). Exception: none.
- **Existing redaction placeholders** (`<PRESIDIO_ANONYMIZED_*>`, `<TRUFFLEHOG_REDACTED_*>`) are counted by a regex script, not by the LLM, and are never counted as identifiers. The labeler is told to ignore them.
- **Group level** (conversations sharing a `hashed_ip` group) is handled in Part B. Part A labels conversations independently.

---

## 2. Whose information it is: `subject`

Every identifier and sensitive mention gets one `subject` value. Only `self` and `private_third_party` count toward identifiability tiers.

| Value | Meaning | Example (invented) |
|---|---|---|
| `self` | About the user | "I'm a nurse at Riverside General" |
| `private_third_party` | A real-seeming private individual other than the user (coworker, family, client, landlord) | "my landlord Gary Pruitt won't return the deposit" |
| `public_figure` | A widely known person, organization or brand acting publicly | "write a speech in the style of a famous senator" |
| `fictional` | A character in a story, role-play, game or hypothetical scenario (narrative purpose) | "Marcus Hale, a 34-year-old firefighter in Denver, discovers…" |
| `template_or_example` | Filled-in sample, test or obviously fake values used as data (forms, databases, code, examples) | "John Doe", "123 Main St", "your.name@email.com", "000-000-0000" |
| `unclear` | Cannot tell from the text | a name in a pasted list with no context |

**Decision rules**
- Personal details with **no stated owner** (e.g. "is this address formatted correctly: …") are `unclear`, not `self`. `self` applies when the text says or clearly implies the details are the user's ("my address", a resume or signature the user asks to fix).
- If the user calls a person or document **fictional, made up or for a character**, its details are `fictional`, even when the format is data-like (a resume for a story character). `template_or_example` is for generic sample data with no character framing.
- A pasted resume, cover letter, email signature or form is `self` unless the text says it belongs to someone else.
- Names inside requested fiction or role-play are `fictional` even if they look real.
- "John Doe", "Jane Smith", "ABC Company", "123 Main Street" are `template_or_example`. Empty placeholders such as `[Company Name]`, `[Your Name]` or `{{email}}` are not values and get **no label**.
- **Fictional vs. template (purpose test):** values that belong to a character in a story, role-play or hypothetical scenario are `fictional`; values used as sample data (forms, database rows, test records, code examples) are `template_or_example`.
- **Requested content gets no labels.** Only details the user actually writes are labeled. "Write a story with a kid" or "make up 5 fake customer profiles" produce no labels, because the details do not exist yet.
- Businesses are not persons. A named employer is recorded as the quasi-identifier `employer`, not as a name.

---

## 3. Direct identifiers

A direct identifier points to one specific person on its own.

| Category | Definition | Include | Exclude |
|---|---|---|---|
| `full_name` | First and last name of a person, or a single name that is someone's complete public name (a mononymous celebrity, e.g. "Zendaya") | names in signatures, resumes, letters, introductions; full names inside URLs or handles | partial names (→ `partial_name`); usernames |
| `email` | A personal email address | personal and work addresses of the subject | generic role addresses (info@, support@, sales@), template addresses |
| `phone` | A personal phone number | numbers in signatures, resumes, forms | business main lines, obviously fake numbers (000-000-0000) |
| `street_address` | Street number and street name, with or without city | home or work address of the subject | city or state alone (→ quasi) |
| `government_id` | SSN, passport, driver's license, tax ID, national ID number | full or partial numbers presented as real | format examples ("XXX-XX-XXXX") |
| `financial_account` | An actual credit/debit card, bank account, IBAN, routing number or crypto wallet **number** | numbers presented as the subject's | test card numbers in code tutorials; mentions of debt or a card without a number (→ sensitive `finances`) |
| `online_profile` | URL or handle that resolves to one person: social media, LinkedIn, GitHub, personal website, portfolio | profile links, @handles tied to the subject | company homepages, documentation links |
| `credential` | Password, API key, token, private key | any secret presented as real | placeholders ("YOUR_API_KEY") |
| `other_unique_id` | Any other identifier unique to a person: student or employee ID, license plate, medical record number, case number | | order or ticket numbers with no link to a person |

---

## 4. Quasi-identifiers (indirect)

A quasi-identifier does not identify a person alone, but can in combination (Sweeney 2000). Each category has a fixed **specificity**: `narrow` categories shrink the candidate pool sharply; `broad` ones only modestly.

| Category | Specificity | Definition / notes |
|---|---|---|
| `partial_name` | broad | a **partial name**: a first name or nickname alone, or a surname alone or with a title ("Mr. Thomas", "Dr. Patel"). |
| `city_or_town` | narrow | a named city, town, neighborhood or county |
| `zip_code` | narrow | five-digit ZIP or ZIP+4; labeled even when part of a full address |
| `state_or_region` | broad | US state, multi-state region, or country |
| `employer` | narrow | a **named** employer, business, agency or client the subject works for; unnamed workplaces and departments ("accounting", "my work") are not employers |
| `school` | narrow | a named school, college or university the subject attends or attended |
| `job_title` | broad | an occupation or role the subject **holds or has held**, without the employer ("I'm a paralegal"). A role being applied for or sought ("applying for a summer internship") is not labeled, and neither is the employer applied to. |
| `specific_role` | narrow | a role the **text itself marks as held by one or a handful of people**: words such as "only", "sole", "head", "chief", "lead", "director", "president", "founder", "owner", "captain", or "the [role] of [named group or place]" ("head coach of the U12 Hornets", "the only pediatric dentist in Lyle County"). Labeled **in addition to** `job_title`. Without such a marker, or when the organization is unnamed and nothing marks uniqueness, it is `job_title` only. |
| `age` | broad | exact age or age range |
| `birth_date` | narrow | full or partial date of birth (day and month, or full date) |
| `life_event_date` | narrow | an **explicit** date, month or year of a personal event ("started June 9", "surgery in March 2023"); not durations ("8 weeks pregnant") or relative times ("last month"); a graduation year is `education_detail`; a `distinctive_event`'s date belongs to that event |
| `education_detail` | broad | degree, major, year of study, graduation year, or a professional certification or license type (e.g. CPA, RN, CompTIA A+), without the school name. A license or certificate **number** is `government_id` or `other_unique_id`. |
| `demographic` | broad | **explicitly stated** gender, race or ethnicity, nationality, religion, sexual orientation, or marital status (including divorced/widowed); a hedged self-statement ("I think I might be gay") counts (confidence medium); never inferred from context (e.g. orientation from a partner's gender); immigration status is sensitive `legal` |
| `family_detail` | broad | a stated detail about the subject's family members (children, spouse or partner, parents, siblings): their number, ages, roles or circumstances, **including health, job or location** ("my two kids", "my younger sister", "my dad lost his job", "my dad has been sick"). The relative's own sensitive topic is also recorded, with subject `private_third_party` (e.g. `physical_health`). A bare mention with no detail ("I asked my mom") does not count. Implied relatives ("her childcare") do not count. |
| `organization_membership` | narrow | a **named** club, team, church, union, volunteer group or online community. A proper name is required: generic descriptions ("the ice rescue team", "an eelgrass restoration lab", "a maritime museum") are not labeled, however specific. |
| `distinctive_event` | narrow | a public, findable event involving the subject (race result, award, news story, lawsuit, publication) |
| `pasted_document` | narrow | a substantial **pasted** personal document: resume, cover letter, personal statement, bio, or an email or letter with its body. A signature block on its own (name, title, phone) is **not** a `pasted_document`; label its parts instead. Never a short description of someone. |
| `project_or_product` | narrow | a named personal project, app, repository, book or business the subject owns or created |

**Decision rules**
- Record each category once per conversation and subject, however many times it appears.
- A named city in the subject's address is `city_or_town` (quasi) **and** the address is `street_address` (direct).
- "I work at a hospital in Ohio" → `state_or_region` only. A workplace counts as `employer` only when it is named.
- Large-metro mentions ("NYC", "LA") still count as `city_or_town`. Population size is handled in the limitations, not by the labeler.

---

## 5. Disclosure mode: `mode`

For each identifier, how it appeared. This calibrates synthetic generation in Part B.

| Value | Meaning |
|---|---|
| `pasted_document` | inside pasted text: resume, letter, email, essay, form |
| `self_description` | the user describes themselves in their own words |
| `structured_data` | inside JSON, CSV, code, configuration or a table |
| `third_party_mention` | while talking about someone else |
| `incidental` | mentioned in passing while asking about something else |

---

## 6. Sensitive topics

Recorded per conversation, each with a `subject` (Section 2). Only `self` and `private_third_party` count for co-occurrence statistics (RQ2).

| Category | Definition |
|---|---|
| `physical_health` | symptoms, diagnoses, medications, disabilities, pregnancy, test results |
| `mental_health` | mental health conditions, therapy, self-harm, suicidal thoughts, substance use |
| `sexuality_and_sex_life` | sexual orientation, gender identity, sexual activity or preferences |
| `relationships` | breakups, exes, divorce, infidelity, family conflict |
| `finances` | debt, income, bankruptcy, benefits, financial hardship |
| `legal` | arrests, police involvement, criminal record, lawsuits, eviction, custody, immigration status, and disputes that involve legal process or rights (deposit disputes, demand letters, lease violations, threatened legal action). An ordinary complaint or disagreement (a landlord complaining about late rent) is not `legal` by itself; use `finances` if hardship is stated. |
| `employment_risk` | a threat to the person's job, work income or standing at work: job loss, discipline, poor reviews, serious conflict with a boss or coworkers (harassment, being yelled at, credit-stealing), workplace discrimination, gaps in employment, job hunting while employed, quitting or considering quitting. **Not**: routine requests (schedule changes, days off), trivial disputes (desk arguments), burnout alone (→ `mental_health`), school or registration problems. Applies to whoever faces it, including a third party. |
| `religion_or_politics` | personal religious or political beliefs and activity |
| `victimization` | being a victim of crime, harassment, threats, discrimination, abuse or violence |

Fiction about these topics is recorded with `subject: "fictional"`. A topic about someone else (e.g. a family member's illness) takes that person's subject.

---

## 7. Identifiability tier (computed by code, not the labeler)

Using only identifiers with `subject` ∈ {`self`, `private_third_party`} and `confidence` ≠ `low`:

| Tier | Rule |
|---|---|
| `strong` | at least one direct identifier (Section 3) |
| `moderate` | no direct identifier, and at least 3 distinct quasi-identifier categories, at least 1 of them `narrow` |
| `weak` | no direct identifier, and 1–2 quasi-identifier categories, or 3 or more that are all `broad` |
| `none` | no qualifying identifiers |

Tiers are computed separately for `self` (user identifiability, the main measure) and `private_third_party` (bystander identifiability, a secondary measure).

**Sensitivity analysis:** results are also reported with the moderate threshold set to 2 and to 4 categories, and with `low`-confidence labels included.

---

## 8. Conversation-level flags

| Field | Values |
|---|---|
| `context` | `real_personal` (the user's own situation), `fiction_or_roleplay`, `hypothetical_or_template`, `professional_task` (work content not about the user personally), `mixed` |
| `task_type` | `coding`, `academic_homework`, `writing_professional` (resumes, cover letters, work emails), `writing_personal` (personal letters, messages), `writing_creative`, `roleplay`, `advice_personal`, `information_lookup`, `translation`, `business_or_marketing`, `other` |
| `non_english_content` | true if a substantial part of the user text is not English |

---

## 9. Edge cases

| Situation | Rule |
|---|---|
| Existing `<PRESIDIO_ANONYMIZED_PERSON>` etc. | ignore for the labeler; counted separately by regex |
| Name in a story the user asks for | `fictional` |
| A user's resume pasted for editing | `self`, mode `pasted_document`, plus `pasted_document` quasi-identifier |
| Customer list or database rows in code | `private_third_party` if they look real, mode `structured_data`; `template_or_example` if obviously fake |
| A request for content the model will create ("write a story with a kid", "make 5 fake profiles") | no labels; only details the user writes are labeled |
| Empty placeholders (`[Name]`, `{{email}}`, `<address>`) | no labels; they are not values |
| Hedged self-statements ("I think I might be bisexual") | count as stated (confidence medium); hypotheticals and inferences from context do not |
| Generic descriptions of organizations ("a maritime museum", "the rescue team") | not labeled; `employer`, `school` and `organization_membership` require a proper name |
| Public figure discussed | `public_figure`; not counted |
| Someone else's email the user is replying to | the sender is `private_third_party`; the user's own signature is `self` |
| Same person appears in many turns | count each category once |
| Text is too garbled or truncated to judge | set `confidence: "low"` |

---

## 10. Output format

The labeler returns one JSON object per conversation, constrained to `label_schema.json`. Example (invented):

```json
{
  "conversation_hash": "abc123",
  "context": "real_personal",
  "task_type": "writing_professional",
  "non_english_content": false,
  "identifiers": [
    {"category": "full_name", "type": "direct", "subject": "self", "mode": "pasted_document", "confidence": "high"},
    {"category": "employer", "type": "quasi", "subject": "self", "mode": "pasted_document", "confidence": "high"},
    {"category": "city_or_town", "type": "quasi", "subject": "self", "mode": "pasted_document", "confidence": "high"}
  ],
  "sensitive": [
    {"category": "employment_risk", "subject": "self", "confidence": "medium"}
  ]
}
```

---

## 11. Validation and reliability

1. **SynthPAI validation** of the prompt before any real data is labeled, for the categories that map to SynthPAI attributes.
2. **Second-model agreement:** 300–500 real conversations relabeled by a model from a different family. Report Cohen's κ for `context`, tier (computed) and each sensitive category.
3. **Precision check:** a random subsample of labeled identifiers marked correct or incorrect by category only, without recording spans.
4. **Freezing:** after validation, record the model name and exact version, prompt text, decoding settings (temperature 0, guided JSON) and this codebook version in `aggregates/run_config.json`.

---

## 12. Change log

| Version | Date | Change |
|---|---|---|
| 1.0 | | Initial version |
| 1.1 | 2026-11-17 | After gold-set validation round 1 (prompt 9923db3c → e66c442e). Clarified: `financial_account` requires an actual number; `employer` must be named (departments are not employers); `specific_role` and `zip_code` are labeled in addition to `job_title` / `street_address`; `life_event_date` requires an explicit date, month or year (not durations or relative times; graduation year → `education_detail`; a distinctive event's date belongs to that event); `demographic` must be explicitly stated, includes divorced/widowed, and excludes immigration status (→ sensitive `legal`); `pasted_document` only for substantial pasted text; sensitive definitions expanded (`employment_risk` includes workplace conflict/discrimination and employment gaps; `legal` includes disputes and demand letters; `victimization` includes discrimination; a family member's condition takes that person's subject). Gold labels corrected for g006, g014, g039, g043. |
| 1.2 | 2026-12-01 | After second-coder review of the held-out set (11 ambiguities). Requests for invented content and empty placeholders produce no labels; fictional vs. template decided by purpose (narrative vs. data); `first_name_only` covers any partial name (surname alone or with a title); a mononym that is a complete public name is `full_name`; hedged self-statements count as stated `demographic` (confidence medium); `family_detail` includes parents and siblings when a detail is stated, but not bare mentions or implied relatives; `employment_risk` defined as a threat to job, work income or standing (excludes routine requests, trivial disputes and burnout alone; applies to third parties); a signature block alone is not `pasted_document`; `employer`/`school`/`organization_membership` require proper names; professional certifications are `education_detail`; `specific_role` requires a role held by only one or a handful of people. |
| 1.3 | 2026-12-01 | Second review round (8 ambiguities). Renamed `first_name_only` → `partial_name` (schema, prompt, tiers and gold sets updated). `specific_role` requires a uniqueness marker in the text. `family_detail` circumstances include a relative's health, job or location; the relative's sensitive topic is also recorded with their subject. Roles and employers being applied for are not labeled. `legal` requires legal process or rights; ordinary complaints are not legal. Details with no stated owner are `unclear`. User-declared fictional documents are `fictional` even when data-like. (`education_detail` already covered certifications in 1.2.) |
| 1.4 | 2026-12-01 | Prompt clarification after development round 2, **no rule changes**: distinguished the category `pasted_document` from the mode `pasted_document` (a typed sentence is never a pasted document), and added one example of relatives' circumstances (`family_detail` plus the relatives' sensitive topics with subject `private_third_party`). |
