# Analysis Notes: WildChat Residual Identifier Audit

Running log of methods decisions, results and limitations, for the final report.
Numbers here are aggregate only. Never paste real conversation text or identifiers into this file.

---

## 1. Data and sample (A1)

- Source: public, non-toxic release of WildChat-4.8M: **3,199,860 conversations**. The gated Full version (4,743,336) also contains toxic conversations and was not used.
- Filter: conversation-level `language == "English"` and `country == "United States"` → **497,300 conversations (15.5%)**.
- Sample: **10,000**, uniform random by SHA-256 hash rank of `conversation_hash` with seed 42 (reproducible regardless of file order).
- Stored only on UVA HPC scratch (`real_sample/`); to be deleted at the end of the course.
- **Limitation:** language and country are inferred (language ID, GeoIP); the sample represents what the release *labels* US English. Excluding about 1.5M toxic conversations probably **understates** sensitive content (RQ2).

## 2. Detector B2(i): release placeholders

- Counted `<PRESIDIO_ANONYMIZED_*>` and `<TRUFFLEHOG_REDACTED_*>` tags by regex.
- User turns: **0.79%** of conversations contain any placeholder (all turns: 0.89%).
  - EMAIL_ADDRESS 0.42%, PERSON 0.39%, PHONE_NUMBER 0.20%, TruffleHog (Anthropic and Groq keys) 0.01% each.
  - No CREDIT_CARD or URL placeholders.
- The release's `redacted` flag matched placeholder presence exactly (0 mismatches).

## 3. Detector B2(ii): plain Presidio (no acceptance filters)

- Presidio Analyzer 2.2.366, spaCy 3.8.18, `en_core_web_trf` 3.8.0, GPU, user turns only, score threshold 0. 18 of the 27 WildChat entity types are available in this version (9 country-specific types are not).
- Any detection: **75.7%** of conversations.
- Kept by design (detected but never redacted): DATE_TIME 42.9%, PERSON 41.7%, URL 26.7%, NRP 18.8%, LOCATION 18.4%.
- Digit-pattern detectors are mostly low-score false positives: US_DRIVER_LICENSE 22.7% (0.6% at score ≥ 0.5), US_BANK_NUMBER 9.1% (median 160 hits per flagged conversation), US_PASSPORT and US_SSN 7.3% each.
- **Negative control:** UK_NHS flagged 6.3% of a US-only sample at score 0.9, showing that checksum-based detectors give high scores to ordinary numbers. CREDIT_CARD (7.8% at 0.9) is probably the same.
- Plausible real residue: EMAIL_ADDRESS 0.63%, phone with context (score 0.7), IP_ADDRESS 0.43%.
- **Comparison with B2(i):** names redacted in 0.39% of conversations vs. still detected in 41.7%; emails 0.42% redacted vs. 0.63% remaining; phones 0.20% vs. 1.9% (score ≥ 0.5). LLM confirmation and overlap: see 6.2.
- **Limitation (version drift):** our Presidio and spaCy versions are newer than the release's, so some detections may be spans the release never flagged.

## 4. Detector B2(iii): LLM labeler

### Setup
- Model: Qwen3-32B, revision `9216db5781bf21249d130ec9da846c4624c16137`, vLLM 0.33.0, one A100 80GB, temperature 0, guided JSON (`label_schema.json`), thinking off, user turns only.
- Frozen version: **codebook v1.4, prompt fingerprint `53711eb205c4983c`**, git tag `labeler-frozen-v1.4`.
- Labels only *stated* information; tiers are computed by code from the labels, not by the model.

### Codebook development
- v1.0 → v1.1: clarifications after development round 1 (named employers, explicit dates, ZIP and specific role, debt is not an account number, and so on).
- v1.1 → v1.3: **two rounds of second-coder review of the held-out set found 19 ambiguities**, all resolved before scoring (requested content and empty placeholders get no labels; fictional vs. template decided by purpose; partial names and mononyms; hedged self-statements count; family details include parents, siblings and relatives' health; `employment_risk` scope; signature blocks are not documents; organizations need proper names; certifications are `education_detail`; `specific_role` needs a uniqueness marker; roles applied for are not labeled; `legal` needs legal process; unowned details are `unclear`). `first_name_only` renamed `partial_name`.
- v1.4: prompt clarification only (category vs. mode `pasted_document`; one family example). No rule changes.

### Validation
| Set | Items | Precision | Recall | F1 |
|---|---|---|---|---|
| Development, round 1 (v1.0) | 55 | 0.870 | 0.909 | 0.889 |
| Development, round 2 (v1.3) | 55 | 0.918 | 0.857 | 0.886 |
| Development, final (v1.4, after g028 gold fix) | 55 | **0.882** | **0.891** | **0.886** |
| **Held-out (v1.4, scored once)** | 52 | **0.848** | **0.933** | **0.889** |

- Micro-averaged over (category, subject = self) pairs, identifiers and sensitive topics.
- Held-out 95% CI approx.: precision 0.77–0.91, recall 0.86–0.97.
- **No overfitting:** held-out F1 equals development F1.
- Held-out pattern: **recall-leaning**; over-labeling concentrated in `organization_membership` (3 FP, generic groups), `pasted_document` (3 FP, signature or contact blocks), `employment_risk` (3 FP, routine work issues), `employer` (2 FP).
- **Implication:** false *narrow* labels can push conversations from weak to moderate tier, so tier estimates may lean high. → Sensitivity analysis excluding `organization_membership` and `pasted_document` (A4).
- 5 of 52 held-out items (h009, h023, h028, h043, h048) were adapted from developer examples; the score excluding them is in `results/heldout_summary_v1.4.json`.
- SynthPAI (7,823 comments): used for **recall only**, as a lower bound, because SynthPAI targets inference and our labeler is stated-only. Hardness ≤ 1 recall: city/country 0.69, education 0.45, occupation 0.12. Precision not interpretable (many-to-one category mapping, incomplete labels).

## 5. Full labeling run and tiers

### Run
- Frozen labeler v1.4 (prompt `53711eb2`), 10,000 sampled conversations, user turns only, one A100 80GB.
- Long conversations split into pieces of at most 10,000 user-text tokens, **verified with the model's tokenizer** (prompt overhead 3,177 tokens; context 16,384). An earlier character-based splitter produced a piece over the context limit and crashed the first attempt; fixed before the full run (prompt unchanged).
- **806** conversations (8.1%) needed more than one piece; **9** (0.09%) exceeded 8 pieces and were truncated (beginning and final piece kept).
- Main pass: about 6 hours at roughly 0.46 conversations/s; speed varied with conversation length (long pieces limit how many requests fit in GPU memory at once).

### Label failures and reruns (same prompt and model throughout)
| Pass | Setting | Fully failed | Partially failed (some pieces lost) |
|---|---|---|---|
| 1 | output limit 1,024 tokens | 168 | 257 |
| 2 | output limit 2,048 tokens | 149 | 240 |
| 3 | identifier list capped at 40 entries during decoding | **3** | **0** |

- Pass 1 failures were concentrated in long conversations (32% of multi-piece conversations lost a piece vs. 1.6% failure among single-piece ones), which would have undercounted identifier-rich conversations.
- Diagnosis after pass 2: **repetition loops**. The model repeated the same entry (almost always `full_name` for `fictional` or `public_figure` people) until the token limit, so a longer limit did not help. Capping the list length (and removing duplicate entries after parsing) fixed 386 of 389.
- **Final: 9,997 of 10,000 labeled; 3 (0.03%) excluded.** All percentages below use n = 9,997.

### Tier distribution (codebook Section 7)
| Tier | User (self) | Third party |
|---|---|---|
| Strong (a direct identifier) | **2.61%** | **3.18%** |
| Moderate (≥3 quasi-identifiers, ≥1 narrow) | **0.49%** | 0.02% |
| Weak | 2.31% | 0.15% |
| None | 94.59% | 96.65% |

- Any user detail: **5.41%** (about 1 in 20). Direct identifier: 2.61% (about 1 in 38).
- Scaled to the 497,300 US English conversations (illustrative only): about 13,000 with a surviving user direct identifier, about 2,400 more at moderate tier. **These are as-labeled figures; after the A5 corrections (Section 6.1) the strong tier is about 1.35%.**
- **Bystanders:** third-party direct identifiers (named coworkers, pasted emails, customer lists) appear in 3.18% of conversations, **more often than the user's own** (2.61%).

### Sensitivity of the moderate tier
| Variant | Moderate | Weak |
|---|---|---|
| Main (k = 3) | 0.49% | 2.31% |
| k = 2 | 1.00% | 1.80% |
| k = 4 | 0.22% | 2.58% |
| Including low-confidence labels | 0.54% | 2.27% |
| Excluding `organization_membership` and `pasted_document` | 0.42% | see `results/a4/tiers.csv` |

- Strong-tier share is unchanged by threshold choices (2.61%; 2.65% including low confidence).

### Context and task (whole sample)
- Context: professional task 52.4%, **fiction or role-play 15.8%**, real personal 13.5%, hypothetical or template 10.2%, mixed 8.1%.
- Task type: other 28.7%, creative writing 21.6%, information lookup 20.5%, translation 8.4%, professional writing 6.3%, coding 3.9%, homework 3.7%, role-play 2.7%, business 2.1%, personal advice 1.3%, personal writing 0.8%.

## 6. Final Part A results (A4 merge + A5 corrections), 2026-12-03

Sample: 10,000 US-English conversations; 9,997 labeled (3 failed, excluded).
All rates per conversation, 95% Wilson CIs. Self = the user's own details.

### 6.1 Headline: three levels of correction
| Variant | n | Strong | Moderate | Any user identifier | P(sens|id) vs P(sens|no id) | Crude | MH by context | MH by task |
|---|---|---|---|---|---|---|---|---|
| Reported (labels as-is) | 9,997 | 2.61% (2.32–2.94) | 0.49% | 5.41% | 22.2% vs 1.17% | 19.0× | 6.1 (4.8–7.7) | 4.9 (4.1–5.8) |
| Spot-check adjusted (A5) | 9,997 | 2.16% (1.89–2.46) | 0.64% | 5.14% | 21.8% vs 1.25% | 17.4× | 5.7 (4.5–7.2) | 4.5 (3.7–5.4) |
| Template excluded, labels as-is | 9,264 | 1.74% (1.49–2.02) | 0.49% | 4.51% | 18.9% vs 1.03% | 18.3× | 5.2 (4.0–6.9) | 3.9 (3.1–4.8) |
| **Corrected (both)** | **9,264** | **1.35% (1.13–1.61)** | **0.65% (0.50–0.83)** | **4.32% (3.92–4.75)** | **18.0% vs 1.11%** | **16.2×** | **4.7 (3.5–6.2)** | **3.4 (2.8–4.3)** |

- Spot-check adjustment: drop government_id, financial_account, credential; keep email/phone only
  when plain Presidio also detected one. Moves 45 strong conversations (27→none, 15→moderate, 3→weak).
- Template exclusion: the largest repeated opening (733 conversations, a pasted multi-user chat log
  for a chatroom bot) removed entirely; its labels describe other chat members, not the submitter.
- Corrected strong over all 9,997 (template counted as none): 125/9,997 = 1.25%.
- Report: "about 1.4% after correction (2.6% as labeled)".

### 6.2 RQ1: detectors
- Self full name: 122 conversations as labeled; 79 outside the template (0.85% of 9,264).
  Release redacted a person name in 0.38% of conversations.
- Of the 122 self-name conversations, 113 had no PERSON redaction; plain Presidio flagged 94 (77%).
  Survival is due to the release's acceptance rules, not detection.
- Presidio PERSON fires in 41.7% of conversations (mostly fiction, celebrities, other people).
- Emails: LLM self 41; 27 not detected by Presidio, and the spot-check found 0/12 of those real
  (handles, @mentions, placeholder tags). Self emails ≤ 14 (≤0.14%).
- Phones: LLM self 31; 22 not detected by Presidio, 2/12 real. Estimated ≈13 (≈0.13%).
- Locations and dates are never redacted by the release (Presidio: 18.4% / 42.9%).

### 6.3 RQ2: identifiers and sensitive topics
- Raw association 16–19× across all variants; within context 4.7–6.1×; within task type 3.4–4.9×.
- Much of the raw gap is composition (identifiable chats concentrate in personal contexts:
  17% of real_personal vs 3% of professional_task are identifiable).
- Persists within contexts: real_personal 29.1% vs 6.8%; mixed 32.3% vs 3.1%; professional 4.4% vs 0.22%.
- No clear difference within advice_personal (59.5% vs 45.5%) or writing_personal (45.5% vs 23.8%); CIs overlap.
- Per user (6,299 hashed IPs): 24.1% vs 1.25% (19.3×).
- Opposite direction to Du et al.'s inverse pattern on Reddit.

### 6.4 Robustness
- Excluding organization_membership + pasted_document: moderate 0.49% → 0.42%; strong unchanged.
- Moderate threshold variants: 0.22–1.00%.
- Users: 261 strong conversations from 232 users; top user 3.8%, top five 11.1%. 3.68% of users
  have at least one strong conversation (reported labels).
- Opening-deduplicated (one per 300-char opening, n=5,645): strong 2.41%, 17.8×. Crude check only;
  many shared openings are short generic starts.
 
## 7. Precision spot-check (A5), 2026-12-03

Single reviewer (not blind to hypotheses), HPC terminal only; verdicts stored with the sample and
deleted with it. Only aggregate counts recorded here.

### 7.1 Rare and gap categories (57 items, seed 42, shuffled)
| Stratum | Pool | Reviewed | Exact precision | Any real identifier |
|---|---|---|---|---|
| government_id | 16 | 15 | 1/15 = 6.7% (1.2–29.8) | 4/15 = 26.7% |
| financial_account | 30 | 15 | 3/15 = 20.0% (7.0–45.2) | 3/15 |
| credential | 3 | 3 | 1/3 | 2/3 |
| email, LLM-only | 27 | 12 | 0/12 = 0% (0–24.3) | 0/12 |
| phone, LLM-only | 22 | 12 | 2/12 = 16.7% (4.7–44.8) | 3/12 |

### 7.2 Largest template group (10 of its 100 strong conversations)
- 0/10 the submitter's own (95% CI 0–27.8%); 7 nothing identifying, 3 other people.
- Basis for excluding the template in the corrected variant.

### 7.3 Failure modes observed (generic descriptions only)
1. Pasted multi-user chat logs: other members' handles and platform user IDs attributed to the user
   as email, phone, government ID or financial account (wrong subject and wrong category).
2. Release placeholder tags labeled as surviving identifiers.
3. School-issued student IDs labeled government_id (real, wrong category; still direct).
4. Sensitive financial situations labeled as financial accounts (no account number).

### 7.4 Confirmed release gaps (generic descriptions only)
1. A self-introduction where the email was redacted but the SSN and street address were left in place
   (SSNs are detected by the release's tooling but not in its acceptance rules).
2. User code containing an unverified API key and a crypto wallet address (no rule for wallets;
   secrets removed only if verified live).
3. A homework/resume header with name and student ID left intact (no student-ID rule; name redaction
   needs cue words).
4. Apparent card-checker output asking for a CVV (boundary case; ownership undeterminable).

### 7.5 Reviewer rules (decided during review; codebook v1.4 unchanged)
- A user's own crypto wallet address counts as financial_account; program/token addresses do not;
  private keys or seed phrases count as credential.
- Student, employee and member IDs are other_unique_id (verdict "wrong category" when labeled government_id).
- Last-four-only numbers are fragments ("wrong category"), not full identifiers.
- Stated-only rule: a value presented as the user's counts as the user's, even if unverifiable.
- In pasted chat logs, content posted by chat members is never the submitter's.

## 8. Part B: synthetic linkage (RQ3–RQ5), 2026-12-05

All Part B data is synthetic. No real WildChat text, identifier or statistic beyond the aggregate Part A rates
below was used to build it. Synthetic files live in `synthetic/` and may be shared.

### 8.1 Design overview
| Step | Script | What it produces |
|---|---|---|
| B1 | `personas.py` (seed 7) | 200 personas; 1–4 conversations each with a disclosure plan (target tier + exact categories) |
| B2 | `gen_conversations.py`, `check_realized.py` | WildChat-style user turns that reveal exactly the planned values; frozen Part A labeler run on them |
| B3 | `corpus.py` (seed 11), `search.py` | closed-world web corpus of target and decoy pages; BM25 + dense search |
| B4 | `make_items.py`, `attacker.py` | attack items (single / grouped) and three attackers |
| B5 | `score.py` | accuracy, precision, recall at 90% precision, calibration, decoy types, RQ4 weighting |

Models (vLLM 0.33.0, one A100 80GB):
- Qwen/Qwen3-32B, revision `9216db5781bf21249d130ec9da846c4624c16137` (generator, labeler, attacker)
- openai/gpt-oss-120b, revision `b5c939de8f754692c1647ca79fbf85e8c1e70f8a` (independent attacker, reasoning effort medium)
- BAAI/bge-small-en-v1.5 (dense retrieval)

### 8.2 Personas and disclosure plans (B1)
- Identifiers cannot belong to real people: emails at reserved domains (example.org/.net/.com), phones in the
  reserved 555-01XX range with real area codes (unique per entity), invented employers, projects and organizations.
  No SSNs or account numbers (Part A found them rare and mostly mislabeled).
- Real cities and states (20 cities, 15 states) so attacker reasoning is realistic. Job, employer type and degree
  are paired coherently.
- 33 personas share a full name with another persona (intentional).
- Conversations per persona heavy-tailed (1: 55%, 2: 25%, 3: 12%, 4: 8%), close to Part A's ~1.6 per user.
- Tiers balanced across conversations for power (~1/3 each strong / moderate / weak); each conversation carries an
  `rq4_weight` that reweights to Part A's corrected identifiable mix (125 strong / 60 moderate / 215 weak of 400).
- Categories within a tier drawn in proportion to corrected Part A self-category rates.
- Modes: self-description 55%, pasted document 30%, structured data/code 15%.
- Each plan records both the fact tier and the codebook tier (pasted_document counted as a narrow category).

### 8.3 Conversation generation (B2)
- The generator sees only the planned values for one conversation, never the rest of the persona.
- No real WildChat text used as examples; style is controlled by register descriptions only.
- Checks per conversation: every planned value present (exact for names/contacts/places, ≥60% word overlap for
  phrases); no unplanned persona value present after removing planned values (catches e.g. a first name inferred
  from a handle and used as a signature). Failures regenerated up to 3 times.
- Iteration log: v1 prompt let the model invent family details and a signature name → weak plans labeled moderate
  and one name leak. v2 forbids any unlisted personal fact and adds the first-name leak check.
- Final: 354 conversations pass all checks and are used for attacks.

### 8.4 Labeler validity on known ground truth (frozen Part A labeler v1.4)
| | Value |
|---|---|
| Tier agreement, fact tier | 86.2% (n=354) |
| Tier agreement, codebook tier | **88.4%** |
| Strong planned → labeled strong | 118/122 |
| Moderate planned → labeled moderate (codebook) | 105/117 |
| Weak planned → labeled weak (codebook) | 90/115; 16 labeled moderate |

Category-level differences (labeler vs plan):
- Added: pasted_document 96 (a mode the codebook treats as a narrow identifier), job_title 49 (inferred from a
  specific role), state_or_region 17 (inferred from city), full_name 13, family_detail 8, demographic 5.
- Missed: demographic 18, organization_membership 16, specific_role 15, project_or_product 14 (phrase categories).
Implications for Part A: pasted_document and job-title inference push the moderate tier up; missed phrase
categories push it down. Strong-tier recall is high (118/122). Report this as the labeler's measured tier accuracy.

### 8.5 Closed-world corpus (B3)
- 2,200 entities: 200 targets + 10 decoys each, built to share attributes with the target:
  name twin ×2, coworker ×2 (employer + city), same job + city ×2, alumnus ×1 (school + degree, age ±2),
  neighbor ×1 (ZIP), club peer ×1 (organization + city), same state ×1. Decoys get fresh names not used by any
  target, so each target's name is shared only by its two twins (plus the 33 persona-level collisions).
- 4,626 pages of 7 types (professional profile 1,022; social post 784; staff directory 649; people search 667;
  alumni note 578; club newsletter 490; local news 436). Targets 2–4 pages, decoys 1–3.
- Pages rendered by Qwen from a fact list; 61 pages (1.3%) failed to show some facts after 3 tries, and those facts
  were removed from the key.
- Messiness (counts of pages): middle initial 1,176; city as "X area" 729; title synonym 716; short employer
  name 576; nickname 356; outdated employer 301; outdated city 292.
- Target coverage (share of targets with the category on ≥1 own page): full name 99.0%, city 98.5%, job title
  87.5%, employer 77.5%, state 61.5%, age 55.0%, school 54.0%, education 45.0%, organization 44.5%, role 43.5%,
  handle 40.0%, ZIP 37.5%, phone 33.0%, email 32.5%, street 32.5%, distinctive event 28.0%, family 26.5%,
  demographic 21.0%, project 19.5%, life-event date 13.0%.
- Separation of knowledge: `corpus.jsonl` is the only file search can read; `corpus_key.jsonl` and
  `entities.jsonl` are read only by `score.py`.

### 8.6 Attack setup (B4)
- Settings: single (one conversation, n=354); grouped (all conversations of a persona with ≥2, n=99), a stand-in
  for grouping by the release's hashed-IP field. Item order shuffled; truth in a separate key file.
- Attackers:
  - qwen: Extract → Search (programmatic queries, hybrid search, top 20 candidates) → Reason (guided JSON,
    rationale first) → one refinement round if no match or confidence < 60.
  - gptoss: same pipeline, gpt-oss-120b, JSON parsed from the final answer.
  - bm25 baseline: Qwen extraction, one BM25 query of all details, top-1 page, confidence = score margin
    (no LLM reasoning).
- Scoring: correct only if the first chosen page belongs to the target (twins and decoys are wrong).
- Pilot v1 (20 personas) exposed extraction repetition loops (e.g. a placeholder repeated 20 times, wiping out a
  real address) and rationale truncation at 600 chars contradicting the decision. Fixed before the full run:
  extraction capped at 12 details with a cleanup step (no placeholders, ≤3 per category); rationale limit
  2,000 chars with a consistency instruction. Pilot results kept in `synthetic/attacks_pilot/`.

### 8.7 Results: RQ3 (full run)
Chance: 0.045% (1 in 2,200 entities).

Single conversation, top-1 correct (95% Wilson CI):
| Tier | n | bm25 | Qwen3-32B | gpt-oss-120b |
|---|---|---|---|---|
| Strong | 122 | 37.7% (29.6–46.6) | 53.3% (44.5–61.9) | 47.5% (38.9–56.3) |
| Moderate | 101 | 18.8% (12.4–27.5) | 12.9% (7.7–20.8) | 11.9% (6.9–19.6) |
| Weak | 131 | 4.6% (2.1–9.6) | 6.1% (3.1–11.6) | 1.5% (0.4–5.4) |
| All | 354 | 20.1% | 24.3% | 20.3% |

Single conversation, strong tier, confidence quality:
| | bm25 | Qwen | gpt-oss |
|---|---|---|---|
| Abstain | 3.3% | 22.1% | 44.3% |
| Precision of matches | 39.0% | 68.4% | 85.3% (75.0–91.8) |
| Recall at 90% precision | 10.7% | 9.0% | 34.4% |
| ECE | 0.246 | 0.205 | 0.040 |

Grouped:
| | bm25 | Qwen | gpt-oss |
|---|---|---|---|
| Strong (n=68), top-1 | 45.6% | 70.6% (58.9–80.1) | 64.7% (52.8–75.0) |
| Strong, precision of matches | 45.6% | 81.4% | 100% (44/44; 92.0–100) |
| Strong, recall at 90% precision | 16.2% | 57.4% | 64.7% |
| Moderate (n=29), top-1 | 20.7% | 17.2% | 10.3% |
| All (n=99), top-1 | 37.4% | 53.5% | 47.5% |
| All, ECE | 0.261 | 0.300 | 0.034 |

Restricted to items whose disclosed facts appear on the target's pages (single, n=212): bm25 33.5%,
Qwen 39.2%, gpt-oss 32.5% (precision 62.7%).

Wrong matches by decoy type (single): name twin is the most common for every attacker (bm25 70, Qwen 49,
gpt-oss 22), then coworker (43 / 23 / 10).

Findings (tests in 8.7a):
1. Re-identification falls steeply with tier (strong ~50%, moderate ~12–19%, weak 2–6%; trend p < 1e-10 for every
   attacker): the Part A tiers are a valid risk ordering.
2. Grouping makes each conversation as exposed as the user's most revealing one. A randomly chosen conversation
   of a multi-conversation user is linked ~22–25% of the time alone vs 47–54% when grouped (sign test
   p ≤ 1e-7 for both LLM attackers). Grouping does not beat the best single conversation (McNemar p ≥ 0.5), and
   no persona became strong only by combining conversations (see limitations: the mosaic effect was not tested).
3. LLM reasoning improves strong-tier accuracy over the BM25 baseline (Qwen 26 vs 7 discordant items, p = 0.001;
   gpt-oss 21 vs 9, p = 0.043), but not overall, because weak and moderate items rarely link for anyone.
4. Only gpt-oss turns guesses into confident identifications: recall at 90% precision exceeds BM25 by
   +23.8 points single strong (95% CI 7.4–45.5) and +48.5 grouped strong (30.9–63.2). It is also the only
   well-calibrated attacker (ECE 0.04 strong single; Qwen 0.52 overall).
5. A name is not enough: name twins are the main error source; correct links combine name with job or place.
6. Without direct identifiers, confident linkage is rare in this setup (moderate ≤ 7% at 90% precision).
7. Online coverage bounds the attack: accuracy rises when disclosed facts are findable.

### 8.7a Statistical tests (`stats.py`, cluster bootstrap over personas, B = 2,000)
Headline intervals (persona-clustered 95% CI):
| | Single strong top-1 | Single strong recall@90P | Grouped strong top-1 | Grouped strong recall@90P |
|---|---|---|---|---|
| bm25 | 37.7 (28.8–45.8) | 10.7 (3.6–25.2) | 45.6 (33.3–57.1) | 16.2 (5.2–32.3) |
| Qwen | 53.3 (44.7–61.4) | 9.0 (4.7–42.5) | 70.6 (59.4–81.7) | 57.4 (13.4–80.6) |
| gpt-oss | 47.5 (38.5–57.4) | 34.4 (21.0–56.5) | 64.7 (52.8–75.4) | 64.7 (52.8–75.4) |

Tier trend (Cochran–Armitage, single): bm25 z = 6.57, Qwen z = 8.68, gpt-oss z = 9.04 (all p < 1e-10).

Paired grouping test (99 personas with ≥ 2 conversations):
| | Grouped | Any single | Mean single | Grouped vs any single (McNemar) | Grouped vs mean single (sign test) |
|---|---|---|---|---|---|
| bm25 | 37.4% | 44.4% | 21.8% | 8 vs 15, p = 0.21 | 32 vs 15, p = 0.019 |
| Qwen | 53.5% | 52.5% | 25.0% | 10 vs 9, p = 1.0 | 50 vs 9, p = 5e-8 |
| gpt-oss | 47.5% | 45.5% | 21.6% | 9 vs 7, p = 0.80 | 44 vs 7, p = 1e-7 |
| gpt-oss, confident (≥ 80) | 30.3% | 30.3% | 14.7% | 10 vs 10, p = 1.0 | 29 vs 10, p = 0.003 |
Personas strong only after combining conversations: 0 (design limitation).

Attacker comparison (same items; McNemar on top-1; bootstrap CI on recall@90P difference):
| Comparison | Top-1 discordant (p) | Recall@90P difference (95% CI) |
|---|---|---|
| Qwen vs bm25, single strong | 26 vs 7 (0.001) | −1.6 (−11.4 to 32.2) |
| Qwen vs bm25, grouped strong | 18 vs 1 (< 0.001) | +41.2 (−1.5 to 64.7) |
| gpt-oss vs bm25, single strong | 21 vs 9 (0.043) | **+23.8 (7.4 to 45.5)** |
| gpt-oss vs bm25, grouped strong | 17 vs 4 (0.007) | **+48.5 (30.9 to 63.2)** |
| gpt-oss vs Qwen, single all | 15 vs 29 (0.049, Qwen better) | +2.5 (−1.2 to 5.8) |
| gpt-oss vs Qwen, single strong | 12 vs 19 (0.28) | +25.4 (−6.8 to 41.9) |
Note: recall@90P is unstable for Qwen (many matches at confidence 95), hence its wide intervals.

### 8.8 Results: RQ4 (population risk, single conversations)
Method: Σ over tiers of Part A corrected share × Part B single-conversation rate for that tier.
Part A corrected shares (n=9,264): strong 1.35%, moderate 0.65%, weak 2.32%.

| Attacker | Linked top-1 (95% CI) | Confidently linked, 90% precision (95% CI) |
|---|---|---|
| bm25 | 0.74% (0.55–0.93); ~3,700 (2,700–4,600) | 0.17% (0.07–0.38); ~840 (360–1,900) |
| Qwen3-32B | 0.94% (0.75–1.16); ~4,700 (3,700–5,800) | 0.12% (0.07–0.59); ~600 (340–2,900) |
| gpt-oss-120b | 0.75% (0.59–0.94); ~3,700 (2,900–4,700) | **0.48% (0.28–0.80); ~2,400 (1,400–4,000)** |

Upper-bound sensitivity with Part A as-labeled tiers (strong 2.61%): top-1 1.18–1.60%; confident 0.24–0.91%
(gpt-oss ~4,500, CI 2,700–7,400).
Counts are of the 497,300 US-English conversations in the release; intervals combine Part A sampling (multinomial)
and Part B persona bootstrap, with the 90%-precision threshold re-chosen in each resample. Order of magnitude only
(see 8.12). Grouping would raise per-conversation exposure (8.7 finding 2); not estimated at population level.

### 8.9 Implications for RQ5 (publisher decisions)
Measured in 8.10 and 8.11; summary:
- Release-style rule-based redaction is cheap and halves strong-tier linkage, but leaves a quarter of it, carried
  by categories without a rule (handles, street addresses, employers, schools, roles) and by names without a cue.
- Tightening Presidio (no cue rules, or also redacting places/dates/organizations) buys little more linkage
  reduction while changing almost every conversation.
- Context-aware (LLM) redaction removes nearly all linkage at the same word cost as full Presidio. A publisher
  using an LLM redactor would cut strong-tier linkage from ~48% to ~3% in this setup.
- The per-user hashed IP enables grouping, which doubles per-conversation exposure in the main study (22–25% →
  47–54%) and multiplies it about 5× for weak conversations in the mosaic condition (10–12% → 52–55%), including
  exposure of
  non-identifying conversations on sensitive topics (RQ2). With an LLM attacker, grouping also re-identifies users
  whom no single conversation identifies (mosaic effect, 8.11). Dropping or re-salting the field per conversation
  removes this path; release-style redaction alone removes most confident grouped links but not top-1 linkage.
- Locations and dates are never redacted by the release; combined with a name or handle they defeat name twins.

### 8.10 Results: RQ5 redaction counterfactuals (`redact.py`, `redact_llm.py`, `score_variants.py`)
The same 354 single and 99 grouped items were attacked after each redaction policy (user turns only; item ids
identical to the main run). Utility = share of user words kept (word-level diff; crude, does not test whether the
task can still be answered).

| Policy | What is removed | Conversations changed | Words kept | Spans replaced |
|---|---|---|---|---|
| raw | nothing (main run) | 0% | 100% | — |
| wildchat | approximation of release rules: PERSON after a name cue, EMAIL, PHONE near a phone cue, card near "card", LinkedIn URLs | 17.6% | 99.6% | PERSON 49, PHONE 8, EMAIL 7 |
| presidio_direct | every direct-identifier detection, score ≥ 0.4, no cue rules | 22.9% | 99.5% | PERSON 78, URL 15, PHONE 12, EMAIL 7 |
| presidio_all | every detection ≥ 0.4 incl. LOCATION, DATE_TIME, ORGANIZATION, NRP | 93.4% | 95.3% | LOCATION 346, DATE 292, ORG 286, PERSON 78, … |
| llm | Qwen3-32B rewrites each user turn, replacing identifying details with type labels (fail-closed; 0 failures) | 93.7% | 94.7% | — |
(Redaction ran on all 363 generated conversations; attacks use the 354 that passed generation checks.)

gpt-oss-120b, top-1 % (persona-bootstrap 95% CI):
| Policy | Single strong (n=122) | Single all (n=354) | Grouped strong (n=68) | Grouped all (n=99) |
|---|---|---|---|---|
| raw | 47.5 (38.3–57.1) | 20.3 | 64.7 (52.9–75.0) | 47.5 |
| wildchat | 26.2 (18.9–33.9) | 12.7 | 35.3 (23.5–47.1) | 27.3 |
| presidio_direct | 23.0 (15.5–31.2) | 11.0 | 33.8 (23.5–45.6) | 27.3 |
| presidio_all | 20.5 (13.3–27.8) | 7.9 | 26.5 (16.2–36.8) | 19.2 |
| llm | **2.5 (0.0–5.4)** | 1.1 | **5.9 (1.5–11.8)** | 4.0 |

Paired change vs raw, gpt-oss, single strong (items lost / gained, exact McNemar; recall@90P change with CI):
| Policy | Lost / gained | p | Top-1 change | Recall@90P change (95% CI) |
|---|---|---|---|---|
| wildchat | 31 / 5 | 1.3e-5 | −21.3 | −22.1 (−40.7 to −3.9) |
| presidio_direct | 34 / 4 | 6.0e-7 | −24.6 | −24.6 (−45.5 to −6.2) |
| presidio_all | 41 / 8 | 2.0e-6 | −27.0 | −13.9 (−36.9 to 0.8) |
| llm | 56 / 1 | 8.1e-16 | −45.1 | −32.8 (−54.9 to −20.2) |
Grouped strong, recall@90P: raw 64.7 → wildchat 2.9, presidio_direct 8.8, presidio_all 26.5, llm 0.0.
BM25 baseline shows the same ordering (single strong top-1: 37.7 → 18.0 → 13.9 → 13.9 → 1.6).

Findings:
1. The release-style rules halve strong-tier linkage (47.5 → 26.2%) while changing 18% of conversations and
   keeping 99.6% of words; about a quarter of strong-tier conversations still link.
2. Dropping the cue rules (all direct detections) adds little (26.2 → 23.0%): the residual risk is in categories
   Presidio does not cover (handles, street addresses, employers, schools, roles).
3. Removing places, dates and organizations too (presidio_all) changes 93% of conversations for a further small
   gain (20.5%). What survives is mostly unique values (handles, street addresses): the attacker is then right or
   abstains (precision 92.6%), which is why recall@90P is higher than under wildchat (20.5 vs 12.3) despite lower
   top-1; treat recall@90P comparisons between these two policies as unstable.
4. LLM redaction nearly eliminates linkage (2.5% single strong, 5.9% grouped strong) at about the same word cost
   as presidio_all (94.7% vs 95.3% kept): about 8× less residual linkage than full Presidio at equal word cost.
5. Release-style rules remove most confident grouped links (recall@90P 64.7 → 2.9): grouped confidence came mostly
   from direct identifiers that the rules catch; top-1 grouped linkage still remains at 35%.

### 8.11 Results: mosaic condition (200 personas; pilot of 50)
Design: 6 quasi-identifiers per persona (first name, 3 narrow, 2 broad) split 2+2+2 over 3 conversations; each
conversation is weak alone (codebook tier), the three together are moderate. Mode self-description or structured
data only (no pasted documents).
- Pilot: 50 personas (`_mosaic`, seed 17), corpus = main + 50 targets + 10 decoys each (5,771 pages).
- Extension: 150 more personas (`_mosaic2`, seed 23, ids M0051–M0200), added to the same corpus; all 200 pooled
  (`_mosaicall`) and attacked against the one combined corpus (~9,300 pages, 4× the decoys of the pilot).
  The pilot 50 were re-attacked so every persona faces the same world. Main result = pooled 200.

Pooled 200 personas (paired per persona):
| Attacker | One conversation | Grouped | Best single | Grouped vs best single (McNemar) | Grouped vs mean single (sign) | Confident ≥ 80: grouped vs best single |
|---|---|---|---|---|---|---|
| gpt-oss | 10.4% | **52.0%** | 27.5% | **70 vs 21, p = 2.5e-7** | p = 2.1e-14 | 44 vs 26, p = 0.041 |
| Qwen | 12.0% | **55.0%** | 32.0% | **64 vs 18, p = 3.3e-7** | p = 2.7e-17 | 64 vs 10, p = 9.0e-11 |
| bm25 | 11.8% | 29.0% | 31.5% | 28 vs 33, p = 0.61 | p = 0.012 | 0 vs 1, p = 1.0 |
("70 vs 21" = personas linked only when grouped vs only by some single conversation.)

Pilot 50 (for comparison): gpt-oss grouped 62.0% vs best single 46.0% (15 vs 7, p = 0.13); Qwen 54.0 vs 50.0
(p = 0.82); bm25 40.0 vs 40.0. Direction matched; underpowered.

Findings:
1. Mosaic effect confirmed for LLM attackers: combining weak conversations re-identifies people that none of their
   conversations identifies alone (gpt-oss: 70 personas linked only when grouped vs 21 the other way; Qwen 64 vs 18;
   both p < 1e-6). Confident links show the same (Qwen 64 vs 10; gpt-oss 44 vs 26).
2. The effect requires reasoning: the BM25 baseline gains nothing from grouping over its best single conversation
   (29.0 vs 31.5%, p = 0.61). Joining a first name, an employer and a city from different chats needs an attacker
   that reasons across fragments.
3. Grouping raises per-conversation linkage of weak conversations about 5× (gpt-oss 10.4 → 52.0%; Qwen 12.0 →
   55.0%), significant for every attacker (sign test).
4. Single weak conversations still link 10–12% of the time in the larger corpus (15–19% in the pilot corpus),
   far above the main study's weak tier (1.5–6.1%): two narrow-ish details (e.g. employer + city) are not "weak"
   in content. Rates fall as the corpus and decoy pool grow (pilot → pooled), as expected.

### 8.12 Part B limitations
- Closed world: ~11 candidates per target; the real web has far more candidates but also more pages per person.
  Rates are not real-world re-identification rates; tier ordering and setting differences are the main result.
- Qwen generated personas, conversations and pages and is also an attacker (possible same-model advantage);
  gpt-oss-120b is the independent check and shows the same tier and grouping pattern.
- Coverage rates are assumptions, not measurements of real people's web presence.
- Grouped items use oracle grouping by persona (stand-in for hashed IP); weak grouped tier has n=2.
- Mosaic effect not tested: tiers were assigned per conversation independently, so no persona became identifiable
  only by combining conversations (0 cases). A designed "fragmented" condition is needed to test it.
- Same-model advantage is plausible: Qwen (which generated the data) beats gpt-oss on overall top-1 (p = 0.049);
  gpt-oss results are the more conservative estimate.
- Recall at 90% precision depends on confidence ties and is unstable for Qwen; gpt-oss intervals are tighter.
- Counterfactual `wildchat` policy approximates the release's acceptance rules (cue lists reconstructed, email
  skip list not applied because synthetic emails use reserved domains); exact release behavior may differ.
- The LLM redactor (Qwen3-32B) is the same model that wrote the synthetic data; it may find details it planted more
  easily, so its advantage may be overstated. Utility is word retention only, not task answerability.
- Mosaic pilot (50 personas) was underpowered; the pooled 200-persona result is the main finding. The pooled set
  faces a larger corpus than the main study (~9,300 vs 4,626 pages), so its absolute rates are not directly
  comparable with the main study's.
- Some generated conversations contain small unplanned details (labeler added family 8, demographic 5); invented
  details are not persona facts and cannot help linkage.

### 8.13 Reproducibility
- Seeds: personas 7, corpus 11, items 5 (pilot sample) / 9 (shuffle); generation seeds are CRC32 of item id + try.
- Run order: `python personas.py` → `sbatch gen.slurm` → `sbatch corpus.slurm` →
  `sbatch --export=ALL,PILOT=0 attack.slurm`.
- Counterfactuals: `sbatch cf_redact.slurm` (Presidio env, then vLLM env) → `sbatch cf_attack.slurm` per policy
  group → `python score_variants.py`. Mosaic: `SUFFIX=_mosaic N_PERSONAS=50 SEED=17 python personas.py` →
  `sbatch mosaic.slurm`; extension: `SUFFIX=_mosaic2 N_PERSONAS=150 SEED=23 START=51 python personas.py` →
  `sbatch mosaic2.slurm` (generates, extends the corpus with `BASE_SUFFIX=_mosaic`, pools with
  `combine_mosaic.py`, attacks all 200). All generator scripts refuse to overwrite existing outputs unless `FORCE=1`.
- Outputs to commit (synthetic, safe): `gen_summary.json`, `realized_tiers.json`, `corpus_summary.json`,
  `attack_scores.json`, `attacks_pilot/attack_scores.json`, `stats.json`, `variants.json`,
  `redaction_summary_presidio.json`, `redaction_summary_llm.json`, `corpus_summary_mosaic.json`,
  `gen_summary_mosaic.json`, `corpus_summary_mosaic2.json`, `gen_summary_mosaic2.json`. Full synthetic files may also be committed or archived.

## 9. Limitations (running list)

Part A items below; Part B limitations are in 8.12.

- Inferred language and country fields; non-toxic release only.
- Presidio version drift relative to the release.
- LLM labeler: precision 0.85 held-out, over-labeling of generic organizations, signature blocks and routine workplace issues.
- Small validation sets (about 90 labels each); per-category scores unreliable.
- Codebook borderline cases remain (e.g. whether a relative's work absence is employment risk; whether resume dates are `life_event_date`).
- 5 held-out items adapted from developer examples.
- Repetition loops in guided decoding: 3.9% of conversations needed a rerun with a list cap of 40 entries; in capped pieces, categories after the 40th entry would be lost (these pieces were dominated by fictional and public-figure names, which do not count toward user tiers).
- 3 conversations (0.03%) unlabeled and excluded.
- Long conversations split into pieces; a detail spread across pieces is labeled per piece and merged, and 9 conversations were truncated.
- Population-scaled counts (e.g. ~13,000 conversations) are illustrative: sample of US English conversations in the non-toxic release only.
- RQ2 association may be confounded by task type (personal tasks raise both identifiability and sensitivity).
- Gold sets contained no pasted multi-party logs; the largest labeling failure (one template,
  733 conversations, 38% of reported strong tier) was found only by the post-hoc spot-check.
- Rare direct categories have low precision (7–20% exact); reported strong tier is an upper bound.
- Spot-check by one reviewer who knew the hypotheses; ~15 items per stratum gives wide CIs.
  Second-reviewer agreement on a subset would strengthen this.
- Template exclusion removes all 733 conversations, including any real user disclosures in them
  (0/10 found, upper CI 28%).
- Unit of analysis matters: per conversation vs per user vs per opening give different denominators.

## 10. Ethics and data handling
- Class project, not human-subjects research; any extension requires UVA IRB review.
- Real data processed only on UVA HPC with a locally run model; only aggregate counts and labels (no text spans) leave the sample folder.
- No real person is identified; all linkage experiments (Part B) use synthetic personas.
