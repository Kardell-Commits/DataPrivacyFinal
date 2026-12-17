import json, os, random
import pandas as pd
from labeler_common import VLLMBackend, load_generation_schema, parse_label, user_text_pieces

OUT = "/scratch/svf3ct/Data_Privacy/aggregates/A2iii_llm"
SAMPLE = "/scratch/svf3ct/Data_Privacy/real_sample/us_english_sample_seed42.parquet"
recs = [json.loads(l) for l in open(f"{OUT}/llm_labels.jsonl")]
bad = [r["conversation_hash"] for r in recs if r["failed"] or r["n_errors"] > 0]
random.seed(0); pick = set(random.sample(bad, 6))

full, gen = load_generation_schema("label_schema.json")
be = VLLMBackend("Qwen/Qwen3-32B", "9216db5781bf21249d130ec9da846c4624c16137", 16384, gen, max_tokens=2048)
df = pd.read_parquet(SAMPLE, columns=["conversation_hash", "conversation"])
for h, turns in zip(df["conversation_hash"], df["conversation"]):
    if h not in pick: continue
    pieces, _ = user_text_pieces(turns, be.count_tokens, 10000, 8)
    for i, raw in enumerate(be.label(pieces)):
        lab, err = parse_label(raw, full, h)
        n_out = be.count_tokens(raw)
        try: n_items = len(json.loads(raw).get("identifiers", []))
        except Exception: n_items = "unparseable"
        cats = [x["category"] for x in json.loads(raw)["identifiers"]][:60] if n_items != "unparseable" else []
        print(f"\n{h[:8]} piece {i+1}/{len(pieces)}: in={be.count_tokens(pieces[i])} out_tokens={n_out} "
              f"identifiers={n_items} error={err}")
        print("  output ends with:", raw[-200:].replace("\n", " "))
        if cats: print("  categories:", cats)
