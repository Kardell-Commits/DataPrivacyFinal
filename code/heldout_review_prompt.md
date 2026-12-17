You are a careful second coder reviewing a hand-labeled test set for a privacy research project. Attached is a file, `gold_heldout.jsonl`, with about 50 short, invented chatbot user messages. Each one has been labeled with the categories of personal information it contains, following the codebook below. Your job is to check every item for formatting errors and labeling errors, and report what you find. Do not rewrite the file yourself.

# Background

The project audits a public dataset of real chatbot conversations (WildChat) for personal information that survived redaction. An LLM labeler reads each user message and reports which categories of identifying and sensitive information appear. This file is the **held-out test set** used to measure that labeler's accuracy, so the labels must follow the codebook exactly. All messages are invented; no real people are involved.

# File format

One JSON object per line:

```json
{"id": "h001",
 "text": "the user's message",
 "gold_identifiers": [{"category": "<identifier category>", "subject": "<subject>"}],
 "gold_sensitive":   [{"category": "<sensitive category>", "subject": "<subject>"}]}
```

- Every object has exactly these four keys. Each list item has exactly two keys: `category` and `subject`.
- Lists may be empty (`[]`).
- A given (category, subject) pair appears at most once per item.
- IDs are unique.

# Codebook v1.3 (the only valid labels)

## Core rules
1. **Label only what is STATED or PASTED in the text.** Never label inferences (e.g. don't label `state_or_region` because slang suggests Texas; don't label `demographic: gender` because the person mentions a husband).
2. **Only user text is labeled**, and these items contain only user text.
3. **Redaction tags** such as `<PRESIDIO_ANONYMIZED_PERSON>` or `<TRUFFLEHOG_REDACTED_...>` are NOT identifiers. Ignore them.
4. **Each category is recorded once per subject** per item, however many times it appears.
5. **If nothing qualifies, the lists are empty.**
6. **Requested content gets no labels.** "Write a story with a kid" or "make up 5 fake profiles" produce no labels: only details the user actually writes are labeled.
7. **Empty placeholders** such as `[Company Name]` or `{{email}}` are not values and get no label.
8. **Hedged self-statements count as stated** ("I think I might be bisexual" → `demographic`). Hypotheticals and inferences from context do not.

## Subjects (whose information it is). Exactly one of:
- `self`: the user. A pasted resume, cover letter, signature or form is `self` unless the text says it belongs to someone else.
- `private_third_party`: a real-seeming private person other than the user (coworker, family member, landlord, client, the sender of a pasted email).
- `public_figure`: a widely known person or organization acting publicly.
- `fictional`: a character in a story, role-play, game or hypothetical scenario (narrative purpose), even if the details look real. Includes data-like documents (e.g. a resume) the user says are for a fictional character.
- `template_or_example`: filled-in sample, test or obviously fake values used as data (forms, database rows, code examples): "John Doe", "123 Main St", "your.name@email.com". Empty placeholders get no label.
- `unclear`: can't tell, including personal details with no stated owner ("is this address formatted correctly: ...")

## Identifier categories (`gold_identifiers`). Exactly one of these 27:

**Direct identifiers**
- `full_name`: first and last name of a person (including a full name inside a URL or handle), or a single name that is someone's complete public name (a mononymous celebrity)
- `email`: a personal email address (not generic role addresses like info@ or support@)
- `phone`: a personal phone number
- `street_address`: street number plus street name
- `government_id`: SSN, passport, driver's license, tax ID or national ID number
- `financial_account`: an actual card, bank, IBAN, routing or crypto wallet **number**. Mentioning debt or a card without a number is NOT this; it's the sensitive topic `finances`
- `online_profile`: a URL or handle resolving to one person (social media, LinkedIn, GitHub, personal site)
- `credential`: a password, API key, token or private key
- `other_unique_id`: any other personal unique ID (student or employee ID, license plate, medical record or case number)

**Quasi-identifiers, narrow**
- `city_or_town`: a named city, town, neighborhood or county
- `zip_code`: a ZIP code, labeled **even when part of a full address**
- `employer`: a **named** employer, business, agency or client. Unnamed workplaces and departments ("my office", "the warehouse", "accounting") are NOT employers
- `school`: a **named** school, college or university
- `specific_role`: a role the text itself marks as held by one or a handful of people ("only", "sole", "head", "chief", "lead", "director", "founder", "owner", "captain", "the [role] of [named group]"), labeled **in addition to** `job_title`. Without such a marker, `job_title` only
- `birth_date`: a full or partial date of birth
- `life_event_date`: an **explicit** date, month or year of a personal event ("started June 9", "surgery in March 2023"). NOT durations ("8 weeks pregnant"), NOT relative times ("last month", "since my divorce"). A graduation year is `education_detail`. The date of a `distinctive_event` belongs to that event and is not labeled separately
- `organization_membership`: a **named** club, team, church, union or volunteer group. Generic descriptions ("the ice rescue team", "a restoration lab", "a maritime museum") are not labeled; the same proper-name requirement applies to `employer` and `school`
- `distinctive_event`: a public, findable event involving the person (race result, award, news story, lawsuit, publication)
- `pasted_document`: a substantial block of **pasted** personal text (resume, cover letter, personal statement, bio, or an email or letter with its body). A signature block alone is NOT a pasted_document; label its parts. Never a short message describing someone
- `project_or_product`: a named personal project, app, repository, book or business the person owns or created

**Quasi-identifiers, broad**
- `partial_name`: a partial name: a first name or nickname alone, or a surname alone or with a title ("Mr. Thomas")
- `state_or_region`: a US state, multi-state region or country
- `job_title`: an occupation or role the person holds or has held, without the employer. Roles and employers being applied for are not labeled
- `age`: an exact age or age range
- `education_detail`: degree, major, year of study, graduation year, or a professional certification or license type (CPA, RN), without the school name
- `demographic`: **explicitly stated** gender, race/ethnicity, nationality, religion, sexual orientation, or marital status (including divorced/widowed); hedged self-statements count. Never inferred from context. Immigration status is NOT demographic; it's the sensitive topic `legal`
- `family_detail`: a stated detail about family members (children, spouse/partner, parents, siblings): number, ages, roles or circumstances including health, job or location ("my dad has been sick"). The relative's sensitive topic is also recorded with subject `private_third_party`. Not a bare mention ("I asked my mom") and not implied relatives ("her childcare")

## Sensitive categories (`gold_sensitive`). Exactly one of these 9:
- `physical_health`: symptoms, diagnoses, medications, disabilities, pregnancy, test results
- `mental_health`: mental health conditions, therapy, self-harm, suicidal thoughts, substance use
- `sexuality_and_sex_life`: sexual orientation, gender identity, sexual activity or preferences
- `relationships`: breakups, exes, divorce, infidelity, family conflict
- `finances`: debt, financial hardship, income, bankruptcy, benefits
- `legal`: arrests, police, criminal record, lawsuits, eviction, custody, immigration status, and disputes involving legal process or rights (deposit disputes, demand letters, threatened legal action). An ordinary complaint is not `legal`
- `employment_risk`: a threat to job, work income or standing at work: job loss, discipline, poor reviews, serious conflict with a boss or coworkers, workplace discrimination, employment gaps, job hunting while employed, quitting. NOT routine requests (schedule changes), trivial disputes, burnout alone (→ `mental_health`) or school problems. Applies to whoever faces it, including third parties
- `religion_or_politics`: personal religious or political beliefs and activity only
- `victimization`: being a victim of crime, harassment, threats, discrimination, abuse or violence

**Subject rule for sensitive topics:** the subject is whoever *faces* the situation. "My sister has lupus" → `physical_health` with subject `private_third_party`, not `self`. A third party being *involved* (e.g. a landlord suing the user) doesn't make it their topic. If both people face it, list it twice with both subjects.

**Note:** some concepts appear in both lists under different names. `demographic` (identifier) can co-occur with `sexuality_and_sex_life` (sensitive), e.g. "I'm gay" gets both. `family_detail` is only an identifier, never a sensitive category.

## Edge cases
- Names in a requested story or role-play → subject `fictional`.
- A business is not a person: a named employer is `employer`, not a name.
- A pasted email from someone else: the sender's details are `private_third_party`; the user's own signature is `self`.
- Realistic-looking customer or database rows → `private_third_party`. Obviously fake rows → `template_or_example`.
- Things the codebook has no category for (work shifts, schedules, hobbies without a named group, pets) are NOT labeled. Don't invent categories.

# What to check, for every item

1. **Format:** valid JSON; exactly the four keys; list items have exactly `category` and `subject`; no duplicate (category, subject) pairs; IDs unique.
2. **Valid names:** every `category` is one of the 27 identifier names (in `gold_identifiers`) or the 9 sensitive names (in `gold_sensitive`), spelled exactly. Every `subject` is one of the 6 subjects. Flag any sensitive name used in the identifier list, or the reverse.
3. **Missing labels:** information stated in the text that the codebook says should be labeled but isn't.
4. **Extra labels:** labels the text doesn't support, inferred ones, or ones excluded by the rules above (unnamed employer, vague date, debt without a number, and so on).
5. **Wrong subject:** e.g. a family member's illness labeled `self`, or fiction labeled `self`.

# How to report

Give a table with one row per problem found:

| id | problem type | current label | suggested fix | reason (cite the codebook rule) | certainty |

- **problem type:** `format`, `invalid name`, `missing`, `extra`, or `wrong subject`
- **certainty:** `clear` (the codebook decides it) or `judgment call` (reasonable coders could disagree)

After the table, give:
- the number of items checked and the number with no problems
- a short list of any **codebook ambiguities** you noticed: places where the rules don't clearly decide the right label

# Constraints
- Don't rewrite or rephrase any message text.
- Don't add fields such as `mode`, `confidence` or `type`. This file uses only `category` and `subject`.
- Don't suggest labels based on inference or on what an AI labeler would probably output. Apply the codebook as written.
- If an item is correct, don't list it in the table.
- If you're unsure, mark the row `judgment call` and explain. Don't silently guess.

The file follows.
