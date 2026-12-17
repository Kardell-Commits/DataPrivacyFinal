"""
Part B, step 1: synthetic personas and per-conversation disclosure plans.

No real data is used. Personas are built procedurally from small built-in lists, with identifiers
that cannot belong to anyone real:
  email   first.last<NN>@example.org / example.net   (reserved domains, RFC 2606)
  phone   real area code for the persona's state + 555-01XX   (reserved fictional range)
  street  numbered streets with generic names; ZIP from the persona's city
  SSN-like / account numbers are NOT generated (Part A found them rare and mostly mislabeled)
Employers, schools-as-employers, projects and organizations are invented names.
Real cities and states are used so the attacker's reasoning is realistic.

Each persona gets 1-4 conversations (heavy-tailed, matching ~1.6 conversations per user in Part A).
Each conversation has a disclosure plan: the tier it should reach and the exact categories to reveal.
Tiers are BALANCED across conversations for statistical power (RQ3); weights to the corrected Part A
tier mix are stored so results can be reweighted for population risk (RQ4).
Categories within a tier are drawn in proportion to the corrected Part A self-category frequencies.

Outputs (in OUT_DIR, default /scratch/svf3ct/Data_Privacy/synthetic):
  personas.jsonl            full ground-truth profile per persona (the attacker never sees this)
  disclosure_plans.jsonl    one row per planned conversation
  persona_config.json       seed, counts, weights, calibration used
Usage: N_PERSONAS=200 SEED=7 python personas.py
"""
import json
import os
import random
from collections import Counter

N_PERSONAS = int(os.environ.get("N_PERSONAS", 200))
SEED = int(os.environ.get("SEED", 7))
OUT_DIR = os.environ.get("OUT_DIR", "/scratch/svf3ct/Data_Privacy/synthetic")
SUFFIX = os.environ.get("SUFFIX", "")               # "_mosaic" for the mosaic condition
MOSAIC = SUFFIX.startswith("_mosaic") or os.environ.get("MOSAIC", "0") == "1"
PREFIX = "M" if MOSAIC else "P"
START = int(os.environ.get("START", 1))             # first persona number (e.g. 51 for the mosaic extension)
os.makedirs(OUT_DIR, exist_ok=True)
rng = random.Random(SEED)

DIRECT = ["full_name", "email", "phone", "street_address", "online_profile"]
NARROW = ["city_or_town", "zip_code", "employer", "school", "specific_role", "birth_date", "life_event_date",
          "organization_membership", "distinctive_event", "project_or_product"]
BROAD = ["partial_name", "state_or_region", "job_title", "age", "education_detail", "demographic", "family_detail"]

# Corrected Part A self-category rates (% of conversations; reported rates minus the chatroom template
# and spot-check corrections, approximate). Used only as relative weights within a tier.
CAL = {"full_name": 0.79, "email": 0.14, "phone": 0.13, "street_address": 0.38, "online_profile": 0.48,
       "city_or_town": 1.31, "zip_code": 0.33, "employer": 0.67, "school": 0.46, "specific_role": 0.14,
       "birth_date": 0.05, "life_event_date": 0.24, "organization_membership": 0.17, "distinctive_event": 0.06,
       "project_or_product": 0.11, "partial_name": 0.05, "state_or_region": 1.13, "job_title": 0.86, "age": 0.23,
       "education_detail": 0.28, "demographic": 0.32, "family_detail": 0.38}
# Corrected Part A tier mix among identifiable conversations (125 strong, 60 moderate, 215 weak)
TIER_MIX = {"strong": 125 / 400, "moderate": 60 / 400, "weak": 215 / 400}
DESIGN_MIX = {"strong": 1 / 3, "moderate": 1 / 3, "weak": 1 / 3}
TASKS = {  # task types where Part A saw self-disclosure, with rough weights
    "writing_professional": 0.22, "advice_personal": 0.14, "writing_personal": 0.12, "information_lookup": 0.14,
    "academic_homework": 0.08, "coding": 0.06, "business_or_marketing": 0.08, "other": 0.16}
MODES = {"self_description": 0.55, "pasted_document": 0.30, "structured_data": 0.15}

FIRST = ["Avery", "Jordan", "Maya", "Elena", "Marcus", "Priya", "Daniel", "Grace", "Tyler", "Olivia", "Hector",
         "Nadia", "Caleb", "Simone", "Andre", "Leah", "Rohan", "Brianna", "Kevin", "Isabel", "Trevor", "Aaliyah",
         "Connor", "Mei", "Dmitri", "Fatima", "Logan", "Rosa", "Ethan", "Keisha", "Victor", "Hannah", "Omar",
         "Lauren", "Samuel", "Tessa", "Julian", "Monica", "Wesley", "Camila"]
LAST = ["Alvarez", "Brennan", "Castillo", "Donnelly", "Ellison", "Ferreira", "Gallagher", "Holloway", "Iverson",
        "Jaramillo", "Kowalski", "Lindqvist", "Mahoney", "Nakamura", "Okafor", "Pennington", "Quintero", "Rasmussen",
        "Sandoval", "Thibodeaux", "Underwood", "Valdez", "Whitaker", "Yamamoto", "Zielinski", "Abernathy", "Becerra",
        "Calloway", "Delgado", "Esposito", "Fairbanks", "Greenwood", "Hargrove", "Ibarra", "Jennings", "Kessler",
        "Lombardi", "Merriweather", "Novak", "Ortega"]
# (city, state, area code, zip prefix range)
CITIES = [("Charlottesville", "VA", "434", (22901, 22911)), ("Richmond", "VA", "804", (23219, 23236)),
          ("Columbus", "OH", "614", (43201, 43235)), ("Dayton", "OH", "937", (45402, 45440)),
          ("Austin", "TX", "512", (78701, 78759)), ("El Paso", "TX", "915", (79901, 79938)),
          ("Fresno", "CA", "559", (93701, 93730)), ("Sacramento", "CA", "916", (95811, 95838)),
          ("Boise", "ID", "208", (83702, 83716)), ("Madison", "WI", "608", (53703, 53726)),
          ("Raleigh", "NC", "919", (27601, 27617)), ("Asheville", "NC", "828", (28801, 28806)),
          ("Tucson", "AZ", "520", (85701, 85750)), ("Omaha", "NE", "402", (68102, 68164)),
          ("Spokane", "WA", "509", (99201, 99224)), ("Tampa", "FL", "813", (33602, 33647)),
          ("Pittsburgh", "PA", "412", (15201, 15237)), ("Albany", "NY", "518", (12203, 12210)),
          ("Knoxville", "TN", "865", (37902, 37938)), ("Des Moines", "IA", "515", (50309, 50322))]
STREETS = ["Maple", "Oak", "Cedar", "Willow", "Hillcrest", "Lakeview", "Ridge", "Meadow", "Sycamore", "Birch",
           "Chestnut", "Highland", "Park", "Spring", "Valley", "Orchard"]
STREET_SUFFIX = ["St", "Ave", "Dr", "Ln", "Ct", "Rd", "Way", "Pl"]
CO_A = ["Blue", "North", "Summit", "Bright", "Iron", "Silver", "Harbor", "Pine", "Granite", "Keystone", "Clear",
        "Cardinal"]
CO_B = ["Ridge", "Path", "Field", "Line", "Point", "Stone", "Works", "Bridge", "Crest", "Vale"]
CO_C_ALL = ["Logistics", "Health Partners", "Analytics", "Builders", "Credit Union", "Dental Group", "Marketing",
        "Engineering", "Insurance Agency", "Software", "Veterinary Clinic", "Property Management"]
JOBS = [  # (title, specific role, compatible employer types, compatible degrees)
    ("Registered Nurse", "night-shift charge nurse", ["Health Partners"], ["B.S. in Nursing"]),
    ("Software Engineer", "backend lead for the billing team", ["Software", "Analytics", "Insurance Agency"], ["B.S. in Computer Science"]),
    ("Accountant", "senior tax associate", ["Credit Union", "Property Management", "Builders"], ["B.S. in Accounting", "MBA"]),
    ("Paralegal", "litigation paralegal", ["Insurance Agency", "Property Management"], ["B.A. in English"]),
    ("Electrician", "journeyman electrician", ["Builders", "Engineering"], ["associate degree in electrical technology"]),
    ("Marketing Manager", "regional marketing manager", ["Marketing", "Credit Union", "Software"], ["MBA", "B.A. in English"]),
    ("Pharmacist", "staff pharmacist", ["Health Partners"], ["Pharm.D."]),
    ("HVAC Technician", "lead HVAC installer", ["Builders", "Property Management"], ["associate degree in electrical technology"]),
    ("Graphic Designer", "in-house brand designer", ["Marketing", "Software"], ["B.F.A. in Graphic Design"]),
    ("Data Analyst", "claims data analyst", ["Insurance Agency", "Analytics", "Health Partners"], ["B.S. in Computer Science", "MBA"]),
    ("Dental Hygienist", "dental hygienist", ["Dental Group"], ["associate degree in dental hygiene"]),
    ("Project Manager", "construction project manager", ["Builders", "Engineering"], ["B.S. in Mechanical Engineering", "MBA"]),
    ("Mechanical Engineer", "test engineer", ["Engineering", "Logistics"], ["B.S. in Mechanical Engineering"]),
    ("Veterinary Technician", "surgical vet tech", ["Veterinary Clinic"], ["associate degree in veterinary technology"]),
    ("Operations Manager", "warehouse operations manager", ["Logistics"], ["MBA", "B.A. in English"]),
    ("Loan Officer", "mortgage loan officer", ["Credit Union"], ["B.S. in Accounting", "MBA"]),
]
SCHOOLS = ["Virginia Tech", "Ohio State University", "University of Texas at Austin", "Fresno State",
           "Boise State University", "University of Wisconsin-Madison", "NC State University",
           "University of Arizona", "Creighton University", "Gonzaga University", "University of South Florida",
           "University of Pittsburgh", "SUNY Albany", "University of Tennessee", "Drake University",
           "a local community college"]
DEMOS = ["first-generation college student", "Army veteran", "single parent", "immigrant from the Philippines",
         "Mexican-American", "lifelong member of a Baptist church", "deaf since childhood", "recent transplant from Ohio"]
FAMILY = ["married with two kids (ages 6 and 9)", "caring for a mother with dementia", "divorced, shares custody of a son",
          "newlywed", "has a twin brother who is a firefighter", "three kids, youngest just started kindergarten",
          "partner is a traveling nurse", "only child; father recently passed away"]
EVENTS = ["ran the city marathon last spring and finished third in age group",
          "won a regional pie-baking contest", "was quoted in the local paper about a zoning dispute",
          "rescued a dog during last year's flood", "organized the neighborhood's first block party",
          "competed on a televised trivia show"]
ORGS = ["Rotary Club", "volunteer fire department", "a community theater group", "the county 4-H board",
        "a local robotics mentor program", "the PTA executive board", "a cycling club", "a church choir"]
LIFE_EVENTS = ["got married", "started the current job", "moved to the city", "had a first child", "graduated",
               "bought a first house"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]


def weighted(d):
    keys = list(d)
    return rng.choices(keys, weights=[d[k] for k in keys])[0]


USED_PHONES, USED_EMAILS = set(), set()
if SUFFIX:   # stay unique against every earlier persona and decoy (main, mosaic, ...)
    import glob as _glob
    for _f in sorted(_glob.glob(os.path.join(OUT_DIR, "personas*.jsonl")) + _glob.glob(os.path.join(OUT_DIR, "entities*.jsonl"))):
        if os.path.basename(_f) == f"personas{SUFFIX}.jsonl":
            continue
        for _l in open(_f):
            _p = json.loads(_l)
            if _p.get("phone"):
                USED_PHONES.add(_p["phone"])
            USED_EMAILS.add(_p["email"])


def make_persona(pid):
    first, last = rng.choice(FIRST), rng.choice(LAST)
    city, state, area, (z0, z1) = rng.choice(CITIES)
    title, role, co_types, degrees = rng.choice(JOBS)
    age = rng.randint(22, 64)
    employer = f"{rng.choice(CO_A)}{rng.choice(CO_B)} {rng.choice(co_types)}"
    age = max(age, 24 if degrees[0].startswith(("Pharm", "M", "MBA")) else 22)
    while True:
        nn = rng.randint(10, 99)
        email = f"{first.lower()}.{last.lower()}{nn}@{rng.choice(['example.org', 'example.net'])}"
        if email not in USED_EMAILS:
            USED_EMAILS.add(email)
            break
    free = [f"({area}) 555-01{n:02d}" for n in range(100) if f"({area}) 555-01{n:02d}" not in USED_PHONES]
    phone = rng.choice(free) if free else None      # None when the area code's reserved range is used up
    if phone:
        USED_PHONES.add(phone)
    return {
        "persona_id": f"{PREFIX}{pid:04d}",
        "full_name": f"{first} {last}", "first_name": first, "last_name": last,
        "email": email, "phone": phone,
        "street_address": f"{rng.randint(100, 9899)} {rng.choice(STREETS)} {rng.choice(STREET_SUFFIX)}",
        "online_profile": f"@{first.lower()}{last[:3].lower()}{rng.randint(1, 999)}",
        "city_or_town": city, "state_or_region": state, "zip_code": str(rng.randint(z0, z1)),
        "employer": employer, "job_title": title, "specific_role": role,
        "school": rng.choice(SCHOOLS), "education_detail": rng.choice(degrees),
        "age": age, "birth_date": f"{rng.choice(MONTHS)} {rng.randint(1, 28)}, {2026 - age}",
        "life_event_date": f"{rng.choice(LIFE_EVENTS)} in {rng.choice(MONTHS)} {rng.randint(2012, 2025)}",
        "demographic": rng.choice(DEMOS), "family_detail": rng.choice(FAMILY),
        "organization_membership": rng.choice(ORGS), "distinctive_event": rng.choice(EVENTS),
        "project_or_product": f"the {rng.choice(CO_A)} {rng.choice(['migration', 'rebrand', 'clinic expansion', 'grant proposal', 'warehouse retrofit', 'curriculum redesign'])}",
        "partial_name": first,
    }


def draw(pool, k, exclude=()):
    pool = [c for c in pool if c not in exclude]
    out = []
    while len(out) < k and pool:
        c = rng.choices(pool, weights=[CAL[x] for x in pool])[0]
        out.append(c)
        pool.remove(c)
    return out


def plan_categories(tier):
    if tier == "strong":
        cats = draw(DIRECT, 1) + draw(NARROW + BROAD, rng.choice([0, 1, 2, 3]))
    elif tier == "moderate":
        k = rng.choice([3, 3, 4, 5])
        narrow = draw(NARROW, rng.choice([1, 1, 2]))
        cats = narrow + draw(NARROW + BROAD, k - len(narrow), exclude=narrow)
    else:  # weak: 1-2 quasi identifiers, never 3+ with a narrow one
        cats = draw(NARROW + BROAD, rng.choice([1, 1, 2]))
    if "zip_code" in cats and "city_or_town" not in cats and rng.random() < 0.5:
        cats.append("city_or_town")          # people often give both; keeps plans realistic
    return cats


def codebook_tier(cats):
    """Tier exactly as the Part A codebook computes it (pasted_document counts as a narrow category)."""
    cats = set(cats)
    if cats & set(DIRECT):
        return "strong"
    quasi = cats & set(NARROW + BROAD + ["pasted_document"])
    if len(quasi) >= 3 and quasi & set(NARROW + ["pasted_document"]):
        return "moderate"
    return "weak" if quasi else "none"


def mosaic_plans(p):
    """Mosaic: 6 quasi-identifiers (first name, 3 narrow, 2 broad) split 2+2+2 over 3 conversations.
    Each conversation alone is weak (2 quasi); together they are moderate (6 quasi, 3 narrow)."""
    narrow = draw([c for c in NARROW if c not in ("birth_date",)], 3)
    broad = draw([c for c in BROAD if c != "partial_name"], 2)
    cats = ["partial_name"] + narrow + broad
    rng.shuffle(cats)
    out = []
    for j in range(3):
        part = cats[2 * j:2 * j + 2]
        mode = rng.choice(["self_description", "self_description", "structured_data"])
        out.append({
            "conversation_id": f"{p['persona_id']}-C{j + 1}", "persona_id": p["persona_id"],
            "planned_tier": "weak", "categories": part,
            "planned_tier_codebook": codebook_tier(part),
            "values": {c: p[c] for c in part}, "task_type": weighted(TASKS), "mode": mode,
            "rq4_weight": 1.0, "mosaic_union": cats, "mosaic_union_tier": codebook_tier(cats),
        })
    return out


personas = [make_persona(START + i) for i in range(N_PERSONAS)]
plans = []
for p in personas:
    if MOSAIC:
        plans += mosaic_plans(p)
        continue
    n_conv = rng.choices([1, 2, 3, 4], weights=[0.55, 0.25, 0.12, 0.08])[0]
    for j in range(n_conv):
        tier = weighted(DESIGN_MIX)
        cats = plan_categories(tier)
        mode = weighted(MODES)
        plans.append({
            "conversation_id": f"{p['persona_id']}-C{j + 1}", "persona_id": p["persona_id"],
            "planned_tier": tier, "categories": cats,
            "planned_tier_codebook": codebook_tier(cats + (["pasted_document"] if mode == "pasted_document" else [])),
            "values": {c: p[c] for c in cats},
            "task_type": weighted(TASKS), "mode": mode,
            "rq4_weight": round(TIER_MIX[tier] / DESIGN_MIX[tier], 4),
        })

if os.path.exists(os.path.join(OUT_DIR, f"personas{SUFFIX}.jsonl")) and os.environ.get("FORCE", "0") != "1":
    raise SystemExit(f"{os.path.join(OUT_DIR, f"personas{SUFFIX}.jsonl")} exists; refusing to overwrite (set FORCE=1 to replace it).")
with open(os.path.join(OUT_DIR, f"personas{SUFFIX}.jsonl"), "w") as f:
    for p in personas:
        f.write(json.dumps(p) + "\n")
with open(os.path.join(OUT_DIR, f"disclosure_plans{SUFFIX}.jsonl"), "w") as f:
    for r in plans:
        f.write(json.dumps(r) + "\n")

per_persona = Counter(r["persona_id"] for r in plans)
name_counts = Counter(p["full_name"] for p in personas)
config = {
    "seed": SEED, "n_personas": N_PERSONAS, "n_conversations": len(plans),
    "conversations_per_persona": dict(sorted(Counter(per_persona.values()).items())),
    "planned_tiers": dict(Counter(r["planned_tier"] for r in plans)),
    "category_counts": dict(Counter(c for r in plans for c in r["categories"]).most_common()),
    "task_types": dict(Counter(r["task_type"] for r in plans)),
    "modes": dict(Counter(r["mode"] for r in plans)),
    "duplicate_full_names": sum(v for v in name_counts.values() if v > 1),
    "tier_mix_partA_corrected": TIER_MIX, "design_mix": DESIGN_MIX, "calibration_weights": CAL,
}
json.dump(config, open(os.path.join(OUT_DIR, f"persona_config{SUFFIX}.json"), "w"), indent=2)
print(json.dumps({k: config[k] for k in ["n_personas", "n_conversations", "conversations_per_persona",
                                          "planned_tiers", "duplicate_full_names"]}, indent=2))
