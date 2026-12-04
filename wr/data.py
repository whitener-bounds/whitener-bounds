"""Corpora, token pools and window sampling.

Calibration and reference data come from the WikiText-2 (raw) *training* split,
evaluation from its *test* split and from the C4 validation shard, so the three
are disjoint. The training stream is cut in half: pool A (first half) supplies
the reference second moment, pool B (second half) the calibration windows.
All files are read from the local Hugging Face cache (compute nodes are offline).
"""
from __future__ import annotations

import gzip
import json
import os
from pathlib import Path

import torch

CACHE = Path(os.environ.get("WR_TOKCACHE", "out/tok"))


def _hub(repo, filename):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_id=repo, repo_type="dataset", filename=filename)


def wikitext2_text(split):
    import pyarrow.parquet as pq
    p = _hub("Salesforce/wikitext", f"wikitext-2-raw-v1/{split}-00000-of-00001.parquet")
    return "\n\n".join(pq.read_table(p).column("text").to_pylist())


def c4_validation_text(n_docs=1100):
    p = _hub("allenai/c4", "en/c4-validation.00000-of-00008.json.gz")
    docs = []
    with gzip.open(p, "rt") as f:
        for i, line in enumerate(f):
            if i >= n_docs:
                break
            docs.append(json.loads(line)["text"])
    return " ".join(docs)


def tokens(tok, name, corpus):
    """Token ids of a corpus, cached per tokenizer."""
    CACHE.mkdir(parents=True, exist_ok=True)
    key = CACHE / f"{name.replace('/', '__')}__{corpus}.pt"
    if key.exists():
        return torch.load(key)
    if corpus.startswith("wt2-"):
        text = wikitext2_text(corpus[4:])
    elif corpus == "c4-val":
        text = c4_validation_text()
    else:
        raise ValueError(corpus)
    ids = tok(text, return_tensors="pt").input_ids[0].contiguous()
    torch.save(ids, key)
    return ids


def pools(ids_train):
    h = len(ids_train) // 2
    return ids_train[:h], ids_train[h:]


def reference_windows(A, T, n_tokens):
    n = n_tokens // T
    if n * T > len(A):
        raise ValueError(f"pool A has {len(A)} tokens < {n * T}")
    return A[: n * T].view(n, T)


def calibration_windows(B, T, n, seed):
    """n windows of length T drawn without replacement from the non-overlapping
    tiling of pool B, in a seeded random order (prefixes give nested sets)."""
    nw = len(B) // T
    tiles = B[: nw * T].view(nw, T)
    g = torch.Generator().manual_seed(1000 + seed)
    perm = torch.randperm(nw, generator=g)[:n]
    return tiles[perm]


def all_windows(B, T):
    nw = len(B) // T
    return B[: nw * T].view(nw, T)


def eval_windows(ids, T, max_windows=None):
    n = len(ids) // T
    if max_windows is not None:
        n = min(n, max_windows)
    return ids[: n * T].view(n, T)
