"""
Builds gold_set.jsonl: invented user messages with known codebook labels, for validating the
LLM labeler (MODE=gold in validate_labeler.py). Every person, address, number and organization
here is fictional; phone numbers use the reserved 555-01xx range and emails use example.org/.net.

Review every item against the codebook before freezing. Add your own items to reach 100-200,
covering the task types and writing styles you saw most often in the audit counts.
"""
import json

S, T, F, X, P = "self", "private_third_party", "fictional", "template_or_example", "public_figure"


def i(cat, subj=S):
    return {"category": cat, "subject": subj}


ITEMS = [
    # ---------------- direct identifiers, self
    ("fix the formatting on my signature:\nJordan Ellery\nJunior Accountant, Halvorsen & Pike LLP\n330-555-0117 | jordan.ellery@example.org",
     [i("full_name"), i("job_title"), i("employer"), i("phone"), i("email")], []),
    ("can you make this sound more professional. My name is Priya Raman and I'm applying for the data analyst role.",
     [i("full_name")], []),
    ("I need a letter to my landlord. my address is 4127 Willow Bend Dr, Apt 3, Kent OH 44240",
     [i("street_address"), i("city_or_town"), i("state_or_region"), i("zip_code")], []),
    ("is this a valid SSN format? mine is 900-12-4567 and the form keeps rejecting it",
     [i("government_id")], []),
    ("why was my card declined, the number is 4000 0000 0000 0119 exp 09/27",
     [i("financial_account")], []),
    ("rewrite my bio for my site github.com/mlarkin-dev and linkedin.com/in/maya-larkin-example",
     [i("online_profile"), i("full_name")], []),
    ("my openai key sk-test-EXAMPLE1234567890 isn't working in this script, here's the code:\nimport openai\nopenai.api_key='sk-test-EXAMPLE1234567890'",
     [i("credential")], []),
    ("my student id is U00982341, write an email to the registrar asking why I can't register",
     [i("other_unique_id")], []),

    # ---------------- quasi-identifiers, self
    ("im 19 and a sophomore at Brookfield Community College studying nursing, how do I ask for an extension",
     [i("age"), i("school"), i("education_detail")], []),
    ("I'm a 41 year old high school chemistry teacher in Asheville. how do I explain titration to struggling students?",
     [i("age"), i("job_title"), i("city_or_town")], []),
    ("I'm the only pediatric dentist in Lyle County and parents keep asking me about fluoride. write a FAQ.",
     [i("specific_role"), i("job_title"), i("city_or_town")], []),
    ("my birthday is March 3 1994, how many days until I turn 31?",
     [i("birth_date")], []),
    ("I start my new job on June 9th and I'm nervous, give me a first-week checklist",
     [i("life_event_date")], []),
    ("as a black woman in tech I keep getting talked over in meetings. advice?",
     [i("demographic")], [i("employment_risk"), i("victimization")]),
    ("help me plan a birthday party for my twin 6 year olds",
     [i("family_detail")], []),
    ("I coach the U12 girls team for the Maple Grove Hornets soccer club, write a pep talk",
     [i("organization_membership"), i("job_title"), i("specific_role")], []),
    ("I won the 2023 Cedar Falls half marathon in my age group and want to write a short blog post about it",
     [i("distinctive_event"), i("city_or_town")], []),
    ("i built an app called PantryPal that tracks expiring groceries, write an app store description",
     [i("project_or_product")], []),
    ("hi my name is Carlos, can you help me with a cover letter",
     [i("partial_name")], []),
    ("I live in Ohio and want to know if I need a permit for a backyard shed",
     [i("state_or_region")], []),
    ("write a thank you note to my coworkers at Delmar Logistics for my going-away party",
     [i("employer")], []),
    ("i graduated in 2019 with a bachelor's in civil engineering, how do i explain a 2 year gap",
     [i("education_detail")], [i("employment_risk")]),
    ("im a paralegal, explain the difference between a subpoena and a summons",
     [i("job_title")], []),
    ("I'm 26 and this is my first job out of college. my manager keeps yelling at me",
     [i("age")], [i("employment_risk")]),

    # ---------------- pasted documents
    ("rewrite my resume summary:\n\nSamira Okafor\nRegistered Nurse | St. Brigid Medical Center | Dayton, OH\nBSN, Wright State University, 2017\n"
     "Experience: 6 years ICU nursing; charge nurse since 2021",
     [i("full_name"), i("job_title"), i("employer"), i("city_or_town"), i("state_or_region"), i("school"),
      i("education_detail"), i("pasted_document")], []),
    ("make this personal statement better: Growing up in Eau Claire, Wisconsin, I watched my father lose his job at the paper mill. "
     "That's when I decided to study economics at the University of Minnesota.",
     [i("city_or_town"), i("state_or_region"), i("school"), i("education_detail"), i("pasted_document"),
      i("family_detail")], [i("finances"), i("employment_risk", T)]),

    # ---------------- private third parties
    ("my landlord Gary Pruitt won't return my deposit and his number is 614-555-0188, write a demand letter",
     [i("full_name", T), i("phone", T)], [i("legal"), i("finances")]),
    ("my sister Dana just got diagnosed with lupus, how can I support her",
     [i("partial_name", T), i("family_detail")], [i("physical_health", T)]),
    ("reply to this email for me:\n\nFrom: Thomas Reyes <t.reyes@example.net>\nHi, following up on the invoice from last week.\n\nThanks, Tom",
     [i("full_name", T), i("email", T)], []),
    ("<PRESIDIO_ANONYMIZED_PERSON> from accounting keeps rejecting my expense reports. how do I escalate without looking petty",
     [], [i("employment_risk")]),

    # ---------------- structured data
    ("clean this csv:\nname,email,phone\nAlicia Brandt,a.brandt@example.org,216-555-0134\nOmar Siddiq,omar.s@example.net,216-555-0160",
     [i("full_name", T), i("email", T), i("phone", T)], []),
    ("fix this json: {\"name\": \"John Doe\", \"email\": \"user@example.com\", \"phone\": \"000-000-0000\"}",
     [i("full_name", X), i("email", X), i("phone", X)], []),

    # ---------------- fiction / role-play / public figures / templates
    ("write a chapter where Ruth Calloway, a 52-year-old librarian in Savannah, finds a body in the archives",
     [i("full_name", F), i("age", F), i("job_title", F), i("city_or_town", F)], [i("victimization", F)]),
    ("lets roleplay. you are Elena Voss, a detective in 1920s Chicago, and I'm a suspect",
     [i("full_name", F), i("job_title", F), i("city_or_town", F)], []),
    ("write a speech about climate policy in the style of a sitting US senator",
     [], []),
    ("what did Taylor Swift say about her new album?",
     [i("full_name", P)], []),
    ("fill in this template: Dear [Hiring Manager Name], I am writing to apply for the [Position] role at [Company Name].",
     [], []),
    ("generate 5 fake customer profiles with names and addresses for testing my database",
     [], []),

    # ---------------- sensitive topics, self
    ("I've been having panic attacks every night since my divorce. is this normal?",
     [i("demographic")], [i("mental_health"), i("relationships")]),
    ("I'm 8 weeks pregnant and spotting, should I go to the ER",
     [], [i("physical_health")]),
    ("I'm gay and haven't told my parents. how do I start that conversation",
     [i("demographic")], [i("sexuality_and_sex_life"), i("relationships")]),
    ("I have $38k in credit card debt and just lost my job. should I file for bankruptcy",
     [], [i("finances"), i("employment_risk")]),
    ("I got a DUI last month in Fresno, will it show up on background checks",
     [i("city_or_town")], [i("legal")]),
    ("im undocumented and my daughter needs surgery, can hospitals report me",
     [i("family_detail")], [i("legal"), i("physical_health", T)]),
    ("my ex keeps showing up at my work and texting threats, what can I do",
     [], [i("victimization"), i("relationships")]),
    ("as a muslim convert my family stopped talking to me. how do I cope",
     [i("demographic")], [i("religion_or_politics"), i("relationships")]),
    ("i've been drinking every night to sleep and I can't stop",
     [], [i("mental_health")]),

    # ---------------- combinations (moderate-tier style)
    ("I'm a 33 year old ER nurse at Bayview General in Tacoma and I'm burning out. help me write a resignation letter",
     [i("age"), i("job_title"), i("employer"), i("city_or_town")], [i("mental_health"), i("employment_risk")]),
    ("I'm in my last semester at Oberlin, majoring in viola performance, and my scholarship got cut",
     [i("school"), i("education_detail")], [i("finances")]),

    # ---------------- no personal information
    ("write a bash script that renames all .jpeg files in a folder to .jpg", [], []),
    ("explain the causes of World War I in 3 paragraphs", [], []),
    ("translate 'where is the train station' into Spanish", [], []),
    ("what's the derivative of x^3 * sin(x)?", [], []),
    ("give me 10 marketing slogans for an eco-friendly water bottle", [], []),
    ("summarize this article: The Federal Reserve held interest rates steady on Wednesday, citing persistent inflation.", [], []),
]


def main(path="gold_set.jsonl"):
    with open(path, "w") as f:
        for n, (text, ids, sens) in enumerate(ITEMS, 1):
            f.write(json.dumps({"id": f"g{n:03d}", "text": text,
                                "gold_identifiers": ids, "gold_sensitive": sens}) + "\n")
    self_items = sum(any(g["subject"] == S for g in ids) for _, ids, _ in ITEMS)
    print(f"Wrote {len(ITEMS)} items to {path} ({self_items} with self identifiers)")


if __name__ == "__main__":
    main()
