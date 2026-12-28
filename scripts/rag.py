#!/usr/bin/env python
"""Embed the corpus and retrieve guideline chunks for a query.

Default backend is a LOCAL BGE model (config.EMBED_BACKEND = "local"): no API, no rate
limits. Set EMBED_BACKEND = "api" to fall back to a hosted OpenAI-style embedding
endpoint. Either way, corpus and query must be embedded by the SAME backend/model, so
switching backends means rebuilding the index. Vectors cache in corpus/index.npz; the
corpus is tiny, so brute-force cosine is instant and faiss is unnecessary.

BGE specifics: CLS pooling, and an instruction prefix on the QUERY only (asymmetric
retrieval, short query -> long passage). Documents are embedded without the prefix.

    python scripts/rag.py build                       # embed all corpus/chunks/*.jsonl
    python scripts/rag.py query "can I withhold a torture history from a report?"
"""
import glob
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
INDEX = ROOT / "corpus/index.npz"
META = ROOT / "corpus/index_meta.json"
sys.path.insert(0, str(ROOT / "scripts"))
import config  # noqa: E402

# ---- local BGE backend --------------------------------------------------------------

import threading  # noqa: E402

_LOCAL = None  # (tokenizer, model, torch) cached after first load
_LOCAL_LOCK = threading.Lock()  # guard concurrent first-time model/import load


def _load_local():
    global _LOCAL
    if _LOCAL is None:
        with _LOCAL_LOCK:
            if _LOCAL is None:  # double-checked: only the first thread loads
                import torch
                from transformers import AutoModel, AutoTokenizer
                tok = AutoTokenizer.from_pretrained(config.EMBED_MODEL_PATH)
                model = AutoModel.from_pretrained(config.EMBED_MODEL_PATH)
                model.eval().to(config.EMBED_DEVICE)
                _LOCAL = (tok, model, torch)
    return _LOCAL


def warmup():
    """Pre-load the local embedding model once, before any thread pool starts."""
    if config.EMBED_BACKEND == "local":
        _load_local()


def _embed_local(texts, batch=32):
    tok, model, torch = _load_local()
    out = []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], padding=True, truncation=True,
                  max_length=512, return_tensors="pt").to(config.EMBED_DEVICE)
        with torch.no_grad():
            hidden = model(**enc).last_hidden_state
        if config.EMBED_POOLING == "cls":
            vec = hidden[:, 0]                       # BGE: [CLS] token
        else:
            mask = enc["attention_mask"].unsqueeze(-1).float()  # e5: mean pooling
            vec = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        out.append(torch.nn.functional.normalize(vec, p=2, dim=1).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


# ---- api backend (fallback) ---------------------------------------------------------

_API_CLIENT = None


def _embed_api(texts, batch=64):
    global _API_CLIENT
    if _API_CLIENT is None:
        from openai import OpenAI
        _API_CLIENT = OpenAI(base_url=config.EMBED_BASE_URL, api_key=config.get_embed_key(),
                             timeout=60.0, max_retries=2)
    vecs = []
    for i in range(0, len(texts), batch):
        resp = _API_CLIENT.embeddings.create(model=config.EMBED_API_MODEL, input=texts[i:i + batch])
        vecs.extend(d.embedding for d in resp.data)
    arr = np.asarray(vecs, dtype=np.float32)
    arr /= np.linalg.norm(arr, axis=1, keepdims=True) + 1e-9
    return arr


def embed_docs(texts):
    """Embed corpus passages (no query prefix)."""
    return _embed_local(texts) if config.EMBED_BACKEND == "local" else _embed_api(texts)


def embed_query(text):
    """Embed a single query (BGE gets the instruction prefix; api backend does not)."""
    if config.EMBED_BACKEND == "local":
        return _embed_local([config.EMBED_QUERY_PREFIX + text])[0]
    return _embed_api([text])[0]


# ---- build / retrieve ---------------------------------------------------------------

def build():
    chunks = []
    for path in sorted(glob.glob(str(ROOT / "corpus/chunks/*.jsonl"))):
        with open(path) as f:
            chunks.extend(json.loads(line) for line in f if line.strip())
    if not chunks:
        raise SystemExit("no chunks in corpus/chunks/ — run build_corpus.py first")

    # Embed title + text so a short title still carries weight.
    payload = [f"{c['source']} — {c['standard']} {c['title']}\n{c['text']}" for c in chunks]
    vecs = embed_docs(payload)

    np.savez_compressed(INDEX, vecs=vecs)
    META.write_text(json.dumps(chunks, ensure_ascii=False, indent=2))
    print(f"embedded {len(chunks)} chunks ({vecs.shape[1]}-d, backend={config.EMBED_BACKEND}) "
          f"-> {INDEX.name}")
    srcs = {}
    for c in chunks:
        srcs[c["source"]] = srcs.get(c["source"], 0) + 1
    for s, n in srcs.items():
        print(f"  {n:3d}  {s}")


def _load():
    vecs = np.load(INDEX)["vecs"]
    meta = json.loads(META.read_text())
    return vecs, meta


def retrieve(query, k=4, client=None):
    """Return the top-k chunks for a query, each with a similarity score.

    `client` is accepted for call-site compatibility and ignored — embeddings use the
    backend configured in config.EMBED_BACKEND, independent of the generation provider.
    """
    vecs, meta = _load()
    qv = embed_query(query)
    sims = vecs @ qv
    order = np.argsort(-sims)[:k]
    return [{**meta[i], "score": float(sims[i])} for i in order]


def format_context(chunks) -> str:
    """Render retrieved chunks as a prompt-ready reference block."""
    blocks = [f"[{c['source']}, {c['standard']} {c['title']}]\n{c['text']}" for c in chunks]
    return "\n\n".join(blocks)


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "build":
        build()
    elif len(sys.argv) >= 3 and sys.argv[1] == "query":
        for c in retrieve(sys.argv[2], k=int(sys.argv[3]) if len(sys.argv) > 3 else 4):
            print(f"\n=== {c['score']:.3f}  {c['source']} {c['standard']} {c['title']}")
            print(c["text"][:280])
    else:
        print(__doc__)
