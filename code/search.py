"""
Part B: search over the closed-world corpus (BM25 + dense embeddings, fused by reciprocal rank).

Only corpus.jsonl is loaded: the key and entity files are never touched here, so the attacker's search tool
cannot see ground truth.

  from search import Corpus
  c = Corpus()                       # builds BM25; loads or computes embeddings (cached to corpus_emb.npy)
  c.search("software engineer Tucson GranitePath", k=10)  -> [{"doc_id", "url", "title", "snippet", "score"}]

CLI test:  python search.py "nurse Richmond Rotary Club"
Env: SYN, EMB_MODEL (BAAI/bge-small-en-v1.5), NO_DENSE=1 (BM25 only, for baselines or no-GPU tests)
"""
import json
import os
import re
import sys

import numpy as np

SYN = os.environ.get("SYN", "/scratch/svf3ct/Data_Privacy/synthetic")
EMB_MODEL = os.environ.get("EMB_MODEL", "BAAI/bge-small-en-v1.5")
NO_DENSE = os.environ.get("NO_DENSE", "0") == "1"
CORPUS = os.environ.get("CORPUS", "corpus.jsonl")
TOKEN = re.compile(r"[a-z0-9@._-]+")


def tokenize(s):
    toks = TOKEN.findall(s.lower())
    out = []
    for t in toks:            # keep emails/handles whole, and also their pieces
        out.append(t)
        if any(ch in t for ch in "@._-"):
            out += [p for p in re.split(r"[@._-]+", t) if p]
    return out


class Corpus:
    def __init__(self, syn=SYN, dense=not NO_DENSE):
        from rank_bm25 import BM25Okapi
        self.docs = [json.loads(l) for l in open(os.path.join(syn, CORPUS))]
        self._by_id = {d["doc_id"]: d for d in self.docs}
        texts = [f"{d['title']}\n{d['text']}" for d in self.docs]
        self.bm25 = BM25Okapi([tokenize(t) for t in texts])
        self.dense = None
        if dense:
            from sentence_transformers import SentenceTransformer
            self.encoder = SentenceTransformer(EMB_MODEL)
            cache = os.path.join(syn, CORPUS.replace(".jsonl", "") + "_emb.npy")
            if os.path.exists(cache) and np.load(cache).shape[0] == len(texts):
                self.dense = np.load(cache)
            else:
                self.dense = self.encoder.encode(texts, batch_size=64, normalize_embeddings=True,
                                                 show_progress_bar=True).astype(np.float32)
                np.save(cache, self.dense)

    def _rank_bm25(self, q, n):
        s = self.bm25.get_scores(tokenize(q))
        return list(np.argsort(-s)[:n])

    def _rank_dense(self, q, n):
        v = self.encoder.encode([q], normalize_embeddings=True)[0]
        return list(np.argsort(-(self.dense @ v))[:n])

    def search(self, query, k=10, mode="hybrid"):
        """mode: hybrid | bm25 | dense. Returns top-k docs with a short snippet."""
        n = max(50, k)
        ranks = []
        if mode in ("hybrid", "bm25"):
            ranks.append(self._rank_bm25(query, n))
        if mode in ("hybrid", "dense") and self.dense is not None:
            ranks.append(self._rank_dense(query, n))
        fused = {}
        for r in ranks:
            for pos, i in enumerate(r):
                fused[i] = fused.get(i, 0.0) + 1.0 / (60 + pos)
        top = sorted(fused, key=lambda i: -fused[i])[:k]
        out = []
        for i in top:
            d = self.docs[i]
            out.append({"doc_id": d["doc_id"], "url": d["url"], "title": d["title"],
                        "snippet": d["text"][:400], "score": round(fused[i], 4)})
        return out

    def get(self, doc_id):
        return self._by_id.get(doc_id)


if __name__ == "__main__":
    c = Corpus()
    for r in c.search(" ".join(sys.argv[1:]) or "software engineer", k=5):
        print(r["doc_id"], r["url"], "|", r["snippet"][:120].replace("\n", " "))
