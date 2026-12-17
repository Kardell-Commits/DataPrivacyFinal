"""
Step 4–5: run the LLM labeler (detector B2(iii)) on the real sample.

Writes LABELS ONLY (categories and flags, never text) to aggregates/:
  llm_labels.jsonl        one JSON object per conversation (codebook schema + bookkeeping fields)
  llm_run_config.json     model, revision, prompt fingerprint, settings, counts

Resumable: progress is saved in parts under aggregates/llm_parts/.
Set LIMIT=50 for the test run (Step 4), and delete aggregates/llm_parts/ before the full run.
Set DRY_RUN=1 to test the pipeline without a GPU (fake labels; never use for results).
"""
import glob
import json
import os
import time

import pandas as pd

from labeler_common import (CODEBOOK_VERSION, load_generation_schema, make_backend, merge_labels,
                            parse_label, prompt_fingerprint, user_text_pieces)

SAMPLE = os.environ.get("SAMPLE_FILE",
                        "/scratch/svf3ct/Data_Privacy/real_sample/us_english_sample_seed42.parquet")
OUT_DIR = os.environ.get("OUT", "/scratch/svf3ct/Data_Privacy/aggregates")
SCHEMA = os.environ.get("SCHEMA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "label_schema.json"))
MODEL = os.environ.get("MODEL", "Qwen/Qwen3-32B")
REVISION = os.environ.get("REVISION") or None
MAX_MODEL_LEN = int(os.environ.get("MAX_MODEL_LEN", 16384))
PIECE_TOKENS = int(os.environ.get("PIECE_TOKENS", 10000))    # user-text tokens per piece
MAX_PIECES = int(os.environ.get("MAX_PIECES", 8))             # pieces per conversation (~80k tokens)
MAX_OUT = int(os.environ.get("MAX_OUT", 1024))
GEN_MAX_ITEMS = int(os.environ.get("GEN_MAX_ITEMS", 0))   # >0 caps list length during decoding
BLOCK = int(os.environ.get("BLOCK", 250))                     # conversations per saved part
LIMIT = int(os.environ.get("LIMIT", 0))
DRY_RUN = os.environ.get("DRY_RUN", "0") == "1"

PARTS = os.path.join(OUT_DIR, "llm_parts")
os.makedirs(PARTS, exist_ok=True)

full_schema, gen_schema = load_generation_schema(SCHEMA, GEN_MAX_ITEMS)
backend = make_backend(DRY_RUN, MODEL, REVISION, MAX_MODEL_LEN, gen_schema, MAX_OUT)

df = pd.read_parquet(SAMPLE, columns=["conversation_hash", "conversation"])
if LIMIT:
    df = df.head(LIMIT)

done = set()
for p in glob.glob(os.path.join(PARTS, "part_*.jsonl")):
    with open(p) as f:
        done.update(json.loads(line)["conversation_hash"] for line in f)
todo = df[~df["conversation_hash"].isin(done)].reset_index(drop=True)
print(f"Model: {MODEL}  dry_run={DRY_RUN}  prompt={prompt_fingerprint()}", flush=True)
print(f"Conversations: {len(df):,}  done: {len(done):,}  to do: {len(todo):,}", flush=True)

t0 = time.time()
for b in range(0, len(todo), BLOCK):
    block = todo.iloc[b:b + BLOCK]

    # Build all pieces for this block
    texts, owners, conv_info = [], [], []
    for conv_hash, turns in zip(block["conversation_hash"], block["conversation"]):
        pieces, truncated = user_text_pieces(turns, backend.count_tokens, PIECE_TOKENS, MAX_PIECES)
        conv_info.append({"conversation_hash": conv_hash, "n_pieces": len(pieces), "truncated": truncated})
        for piece in pieces:
            texts.append(piece)
            owners.append(len(conv_info) - 1)

    raw = []
    if texts:
        try:
            raw = backend.label(texts)
        except Exception as e:  # one bad request must not stop the run: retry one at a time
            print(f"  batch failed ({type(e).__name__}: {str(e)[:120]}); retrying items individually", flush=True)
            raw = []
            for t in texts:
                try:
                    raw.append(backend.label([t])[0])
                except Exception as e2:
                    print(f"  item failed: {type(e2).__name__}: {str(e2)[:120]}", flush=True)
                    raw.append(None)

    per_conv = [[] for _ in conv_info]
    errors = [[] for _ in conv_info]
    for owner, out in zip(owners, raw):
        label, err = parse_label(out, full_schema, conv_info[owner]["conversation_hash"])
        per_conv[owner].append(label)
        if err:
            errors[owner].append(err)

    part_id = len(glob.glob(os.path.join(PARTS, "part_*.jsonl")))
    with open(os.path.join(PARTS, f"part_{part_id:04d}.jsonl"), "w") as f:
        for info, labels, errs in zip(conv_info, per_conv, errors):
            merged = merge_labels(labels)
            if info["n_pieces"] == 0:   # no user text at all
                merged = {"context": "professional_task", "task_type": "other", "non_english_content": False,
                          "identifiers": [], "sensitive": []}
            record = {"conversation_hash": info["conversation_hash"],
                      **(merged or {}),
                      "n_pieces": info["n_pieces"], "truncated": info["truncated"],
                      "n_errors": len(errs), "failed": merged is None}
            f.write(json.dumps(record) + "\n")

    n_done = b + len(block)
    print(f"  {n_done:,}/{len(todo):,} conversations  ({n_done / (time.time() - t0):.2f}/s)", flush=True)

# ----------------------------------------------------------------------------- combine
records = {}
for p in sorted(glob.glob(os.path.join(PARTS, "part_*.jsonl"))):
    with open(p) as f:
        for line in f:
            r = json.loads(line)
            records.setdefault(r["conversation_hash"], r)

out_path = os.path.join(OUT_DIR, "llm_labels.jsonl" if not DRY_RUN else "llm_labels_DRYRUN.jsonl")
with open(out_path, "w") as f:
    for r in records.values():
        f.write(json.dumps(r) + "\n")

n = len(records)
failed = sum(r["failed"] for r in records.values())
truncated = sum(r["truncated"] for r in records.values())
multi = sum(r["n_pieces"] > 1 for r in records.values())
try:
    import vllm
    vllm_version = vllm.__version__
except Exception:  # noqa: BLE001
    vllm_version = None

config = {"codebook_version": CODEBOOK_VERSION, "prompt_fingerprint": prompt_fingerprint(),
          "model": MODEL, "revision": REVISION, "vllm_version": vllm_version, "dry_run": DRY_RUN,
          "temperature": 0.0, "max_model_len": MAX_MODEL_LEN, "piece_tokens": PIECE_TOKENS,
          "max_pieces": MAX_PIECES, "max_output_tokens": MAX_OUT, "gen_max_items": GEN_MAX_ITEMS, "turns": "user only",
          "structured_output": "label_schema.json (guided JSON)",
          "conversations": n, "failed": failed, "split_into_pieces": multi, "truncated": truncated,
          "sample_file": os.path.basename(SAMPLE)}
with open(os.path.join(OUT_DIR, "llm_run_config.json" if not DRY_RUN else "llm_run_config_DRYRUN.json"), "w") as f:
    json.dump(config, f, indent=2)

print(json.dumps(config, indent=2))
