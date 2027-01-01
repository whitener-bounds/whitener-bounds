"""Texts, tokens and windows.

The reference and the calibration sets come from the training split of WikiText-2 (raw), and the
evaluation data from its test split and from the first shard of the C4 validation split, so the
three are disjoint. The tokenized training text is cut into two halves: the first gives the
reference, the second the calibration windows. All files are read from the local Hugging Face cache.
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


def halves(ids):
    h = len(ids) // 2
    return ids[:h], ids[h:]


def reference_windows(first, T, n_tokens):
    n = n_tokens // T
    if n * T > len(first):
        raise ValueError(f"the first half has {len(first)} tokens < {n * T}")
    return first[: n * T].view(n, T)


def calibration_windows(second, T, n, seed):
    """n windows of T consecutive tokens, drawn without replacement from the second half in a random but
    fixed order, so that larger sets contain the smaller ones."""
    tiles = all_windows(second, T)
    nw = len(tiles)
    g = torch.Generator().manual_seed(1000 + seed)
    perm = torch.randperm(nw, generator=g)[:n]
    return tiles[perm]


def all_windows(ids, T):
    nw = len(ids) // T
    return ids[: nw * T].view(nw, T)


def eval_windows(ids, T, max_windows=None):
    n = len(ids) // T
    if max_windows is not None:
        n = min(n, max_windows)
    return ids[: n * T].view(n, T)
