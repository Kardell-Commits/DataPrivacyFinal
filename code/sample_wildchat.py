import glob
import hashlib
import json
import os

import pyarrow.dataset as ds

DATA_DIR   = os.environ.get("WILDCHAT_DIR", "/scratch/svf3ct/WildChat4_8M")
SAMPLE_DIR = os.environ.get("SAMPLE", "/scratch/svf3ct/Data_Privacy/real_sample")
OUT_DIR    = os.environ.get("OUT", "/scratch/svf3ct/Data_Privacy/aggregates")
NUM_SAMPLE = int(os.environ.get("N", 10_000))
SEED       = os.environ.get("SEED", "42")

os.makedirs(SAMPLE_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

files = glob.glob(f"{DATA_DIR}/**/*.parquet", recursive=True)
if not files:
    raise SystemExit(f"No parquet files found in {DATA_DIR}; check the data directory")

dataset = ds.dataset(files, format="parquet")
total_rows = dataset.count_rows()
print(f"Files: {len(files)}  Total conversations: {total_rows:,}")

# Pass 1: IDs of English, US conversations (small columns only)
us_english = (ds.field("language") == "English") & (ds.field("country") == "United States")
ids = dataset.to_table(columns=["conversation_hash"], filter=us_english) \
             .column("conversation_hash").to_pylist()
ids = sorted(set(i for i in ids if i))
print(f"US English conversations: {len(ids):,}")
if not ids:
    raise SystemExit("No matching conversations; check the language/country values")

# Reproducible random sample: rank IDs by a seeded hash
def rank(h):
    return hashlib.sha256(f"{SEED}:{h}".encode()).hexdigest()

sample_ids = sorted(ids, key=rank)[:NUM_SAMPLE]

# Pass 2: full rows for the sampled IDs only
keep_cols = ["conversation_hash", "conversation", "timestamp", "model",
             "state", "country", "language", "hashed_ip", "header",
             "redacted", "toxic", "turn"]
keep_cols = [c for c in keep_cols if c in dataset.schema.names]
sample = dataset.to_table(columns=keep_cols,
                          filter=ds.field("conversation_hash").isin(sample_ids))

# Drop duplicate hashes, if any, keeping the first
df = sample.to_pandas().drop_duplicates("conversation_hash")
sample_path = f"{SAMPLE_DIR}/us_english_sample_seed{SEED}.parquet"
df.to_parquet(sample_path, index=False)

# Aggregate-only record of the sampling step (no conversation content)
with open(f"{OUT_DIR}/sampling_summary.json", "w") as f:
    json.dump({"total_conversations": total_rows,
               "us_english_conversations": len(ids),
               "sample_size": len(df),
               "seed": SEED}, f, indent=2)

print(f"Saved {len(df):,} conversations to {sample_path}")
