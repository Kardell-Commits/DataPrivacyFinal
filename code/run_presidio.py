
import glob
import json
import os
import re
import time
from collections import Counter, defaultdict

import pandas as pd
import spacy

SAMPLE = os.environ.get("SAMPLE_FILE",
                        "/scratch/svf3ct/Data_Privacy/real_sample/us_english_sample_seed42.parquet")
OUT_DIR = os.environ.get("OUT", "/scratch/svf3ct/Data_Privacy/aggregates")
MODEL = os.environ.get("SPACY_MODEL", "en_core_web_trf")
BLOCK = int(os.environ.get("BLOCK", 500))          # conversations per saved part
BATCH = int(os.environ.get("BATCH", 32))           # texts per spaCy batch
MAX_CHARS = int(os.environ.get("MAX_CHARS", 20_000))  # long turns are split into pieces this size
LIMIT = int(os.environ.get("LIMIT", 0))            # >0: only process this many conversations (testing)

PARTS_DIR = os.path.join(OUT_DIR, "presidio_parts")
os.makedirs(PARTS_DIR, exist_ok=True)

# The 27 entity types requested by WildChat's run_presidio_ner.py
WILDCHAT_ENTITIES = ["PHONE_NUMBER", "CREDIT_CARD", "CRYPTO", "EMAIL_ADDRESS", "IBAN_CODE", "IP_ADDRESS",
                     "PERSON", "MEDICAL_LICENSE", "US_BANK_NUMBER", "US_DRIVER_LICENSE", "US_PASSPORT",
                     "US_SSN", "US_ITIN", "UK_NHS", "ES_NIF", "IT_FISCAL_CODE", "IT_DRIVER_LICENSE",
                     "IT_VAT_CODE", "IT_PASSPORT", "IT_IDENTITY_CARD", "SG_NRIC_FIN", "AU_TFN",
                     "AU_MEDICARE", "NRP", "LOCATION", "DATE_TIME", "URL"]

PLACEHOLDER = re.compile(r"<(?:PRESIDIO_ANONYMIZED|TRUFFLEHOG_REDACTED)_[A-Z0-9_]+>")

# ---------------------------------------------------------------- set up Presidio
gpu = spacy.prefer_gpu()
print(f"spaCy on GPU: {gpu}", flush=True)

from presidio_analyzer import AnalyzerEngine, BatchAnalyzerEngine  # noqa: E402
from presidio_analyzer.nlp_engine import NlpEngineProvider        # noqa: E402

nlp_cfg = {"nlp_engine_name": "spacy", "models": [{"lang_code": "en", "model_name": MODEL}]}
analyzer = AnalyzerEngine(nlp_engine=NlpEngineProvider(nlp_configuration=nlp_cfg).create_engine(),
                          supported_languages=["en"])
batch_analyzer = BatchAnalyzerEngine(analyzer_engine=analyzer)

supported = set(analyzer.get_supported_entities(language="en"))
ENTITIES = [e for e in WILDCHAT_ENTITIES if e in supported]
missing = [e for e in WILDCHAT_ENTITIES if e not in supported]
print(f"Entity types used: {len(ENTITIES)}; not available in this Presidio install: {missing}", flush=True)


# ---------------------------------------------------------------- helpers
def split_long(text, max_chars):
    """Split text into (offset, piece) chunks of at most max_chars, preferring whitespace breaks."""
    if len(text) <= max_chars:
        return [(0, text)]
    pieces, start = [], 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            ws = text.rfind(" ", start + max_chars // 2, end)
            if ws != -1:
                end = ws
        pieces.append((start, text[start:end]))
        start = end
    return pieces


def overlaps_placeholder(start, end, spans):
    return any(s < end and start < e for s, e in spans)


def process_block(block_df):
    """Return one row of counts per conversation in block_df, plus score-histogram counts."""
    # Flatten every user turn into pieces, remembering which conversation each came from
    piece_texts, piece_meta = [], []          # meta: (row index, offset, placeholder spans)
    for i, turns in enumerate(block_df["conversation"]):
        for turn in turns:
            if turn.get("role") != "user":
                continue
            text = (turn.get("content") or "").encode("utf-8", "replace").decode()
            if not text.strip():
                continue
            spans = [(m.start(), m.end()) for m in PLACEHOLDER.finditer(text)]
            for offset, piece in split_long(text, MAX_CHARS):
                piece_texts.append(piece)
                piece_meta.append((i, offset, spans))

    counts = [Counter() for _ in range(len(block_df))]
    hist = defaultdict(Counter)
    if piece_texts:
        results = batch_analyzer.analyze_iterator(texts=piece_texts, language="en",
                                                  entities=ENTITIES, batch_size=BATCH)
        for (i, offset, spans), res in zip(piece_meta, results):
            for r in res:
                if overlaps_placeholder(r.start + offset, r.end + offset, spans):
                    continue   # ignore detections on the release's own placeholder tags
                counts[i][f"n_{r.entity_type}"] += 1
                if r.score >= 0.5:
                    counts[i][f"n50_{r.entity_type}"] += 1
                hist[r.entity_type][f"{min(int(r.score * 10), 9) / 10:.1f}"] += 1

    rows = []
    for conv_hash, c in zip(block_df["conversation_hash"], counts):
        row = {"conversation_hash": conv_hash}
        row.update(c)
        rows.append(row)
    return rows, hist


# ---------------------------------------------------------------- main loop
df = pd.read_parquet(SAMPLE, columns=["conversation_hash", "conversation"])
if LIMIT:
    df = df.head(LIMIT)

done = set()
for part in glob.glob(os.path.join(PARTS_DIR, "part_*.parquet")):
    done.update(pd.read_parquet(part, columns=["conversation_hash"])["conversation_hash"])
todo = df[~df["conversation_hash"].isin(done)].reset_index(drop=True)
print(f"Conversations: {len(df):,}  already done: {len(done):,}  to do: {len(todo):,}", flush=True)

t0 = time.time()
for b in range(0, len(todo), BLOCK):
    block = todo.iloc[b:b + BLOCK]
    rows, hist = process_block(block)
    part_id = len(glob.glob(os.path.join(PARTS_DIR, "part_*.parquet")))
    pd.DataFrame(rows).to_parquet(os.path.join(PARTS_DIR, f"part_{part_id:04d}.parquet"), index=False)
    with open(os.path.join(PARTS_DIR, f"hist_{part_id:04d}.json"), "w") as f:
        json.dump({k: dict(v) for k, v in hist.items()}, f)
    n_done = b + len(block)
    rate = n_done / (time.time() - t0)
    print(f"  {n_done:,}/{len(todo):,} conversations  ({rate:.1f}/s)", flush=True)

# ---------------------------------------------------------------- combine and summarize
parts = sorted(glob.glob(os.path.join(PARTS_DIR, "part_*.parquet")))
counts = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
counts = counts.drop_duplicates("conversation_hash")
count_cols = [c for c in counts.columns if c != "conversation_hash"]
counts[count_cols] = counts[count_cols].fillna(0).astype(int)
counts.to_parquet(os.path.join(OUT_DIR, "presidio_counts.parquet"), index=False)

hist_total = defaultdict(Counter)
for h in sorted(glob.glob(os.path.join(PARTS_DIR, "hist_*.json"))):
    for ent, bins in json.load(open(h)).items():
        hist_total[ent].update(bins)

n = len(counts)
summary = {"conversations": n, "by_entity": {}}
for ent in ENTITIES:
    col, col50 = f"n_{ent}", f"n50_{ent}"
    if col not in counts:
        continue
    summary["by_entity"][ent] = {
        "total_detections": int(counts[col].sum()),
        "conversations_with_any": int((counts[col] > 0).sum()),
        "pct_conversations": round(100 * (counts[col] > 0).mean(), 3),
        "pct_conversations_score_ge_0.5": round(100 * (counts[col50] > 0).mean(), 3) if col50 in counts else 0.0,
        "score_histogram": dict(sorted(hist_total[ent].items())),
    }
any_cols = [c for c in counts.columns if c.startswith("n_")]
summary["pct_with_any_detection"] = round(100 * (counts[any_cols].sum(axis=1) > 0).mean(), 3) if any_cols else 0.0

with open(os.path.join(OUT_DIR, "presidio_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)

from importlib.metadata import version as pkg_version  # noqa: E402
try:
    model_version = analyzer.nlp_engine.nlp["en"].meta.get("version")
except Exception:
    model_version = "unknown"
config = {"spacy_model": MODEL, "spacy_version": spacy.__version__,
          "spacy_model_version": model_version,
          "presidio_analyzer_version": pkg_version("presidio-analyzer"),
          "gpu": bool(gpu), "entities_used": ENTITIES, "entities_unavailable": missing,
          "score_threshold": 0.0, "turns": "user only", "max_chars_per_piece": MAX_CHARS,
          "sample_file": os.path.basename(SAMPLE), "conversations": n}
with open(os.path.join(OUT_DIR, "presidio_run_config.json"), "w") as f:
    json.dump(config, f, indent=2)

print(json.dumps({k: v for k, v in summary.items() if k != "by_entity"}, indent=2))
print("Top entity types by % of conversations:")
for ent, s in sorted(summary["by_entity"].items(), key=lambda x: -x[1]["pct_conversations"])[:10]:
    print(f"  {ent:20s} {s['pct_conversations']:6.2f}%")