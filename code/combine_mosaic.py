"""Pool the mosaic conditions (_mosaic, _mosaic2, ...) into _mosaicall for one combined attack and analysis."""
import json
import os

import pandas as pd

SYN = os.environ.get("SYN", "/scratch/svf3ct/Data_Privacy/synthetic")
PARTS = os.environ.get("PARTS", "_mosaic _mosaic2").split()
conv = pd.concat([pd.read_parquet(os.path.join(SYN, f"conversations{p}.parquet")) for p in PARTS], ignore_index=True)
assert conv["conversation_hash"].is_unique, "conversation ids collide across mosaic parts"
conv.to_parquet(os.path.join(SYN, "conversations_mosaicall.parquet"), index=False)
n = 0
with open(os.path.join(SYN, "disclosure_plans_mosaicall.jsonl"), "w") as f:
    for p in PARTS:
        for line in open(os.path.join(SYN, f"disclosure_plans{p}.jsonl")):
            f.write(line)
            n += 1
print(f"pooled {conv['persona_id'].nunique()} personas, {len(conv)} conversations, {n} plans from {PARTS}")
