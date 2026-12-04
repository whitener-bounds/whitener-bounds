"""Vision transformer support: ViT-B/16 (timm) on ImageNet-1k.

One image is one 'window' of 197 tokens (196 patches + class token). The
reference and calibration pools are disjoint seeded samples of the training
split; accuracy is measured on 10 validation images per class.
"""
from __future__ import annotations

import os
from pathlib import Path

import torch

# ImageNet-1k with one folder per class: $IMAGENET/train/<class>/ and $IMAGENET/val/<class>/
ROOT = Path(os.environ.get("IMAGENET", "imagenet"))
TOKENS = 197
NAMES = {"vit-b16": "vit_base_patch16_224.augreg_in21k_ft_in1k"}


def load(name, device="cuda"):
    import timm
    m = timm.create_model(NAMES[name], pretrained=True).to(device).eval()
    return m, NAMES[name]


def _transform(model_name):
    import timm
    m = timm.create_model(model_name, pretrained=False)
    cfg = timm.data.resolve_model_data_config(m)
    return timm.data.create_transform(**cfg, is_training=False)


def _list(split):
    cache = Path("out/tok") / f"imagenet_{split}_files.txt"
    if cache.exists():
        lines = cache.read_text().splitlines()
        return [(l.split("\t")[0], int(l.split("\t")[1])) for l in lines]
    classes = sorted(os.listdir(ROOT / split))
    files = []
    for ci, c in enumerate(classes):
        for f in sorted(os.listdir(ROOT / split / c)):
            files.append((str(ROOT / split / c / f), ci))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text("\n".join(f"{p}\t{c}" for p, c in files))
    return files


class _DS(torch.utils.data.Dataset):
    def __init__(self, items, tf):
        self.items, self.tf = items, tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        from PIL import Image
        p, c = self.items[i]
        with Image.open(p) as im:
            return self.tf(im.convert("RGB")), c


def _tensor(items, model_name, workers=8):
    dl = torch.utils.data.DataLoader(_DS(items, _transform(model_name)), batch_size=64,
                                     num_workers=workers, shuffle=False)
    xs, ys = [], []
    for x, y in dl:
        xs.append(x)
        ys.append(y)
    return torch.cat(xs), torch.cat(ys)


def pools(n_ref, n_cal, seed, model_name=NAMES["vit-b16"]):
    """Reference images (fixed) and calibration images (seeded), disjoint."""
    files = _list("train")
    g = torch.Generator().manual_seed(7)
    perm = torch.randperm(len(files), generator=g)
    ref_idx = perm[:n_ref]
    rest = perm[n_ref:]
    g2 = torch.Generator().manual_seed(1000 + seed)
    cal_idx = rest[torch.randperm(len(rest), generator=g2)[:n_cal]]
    xr, _ = _tensor([files[i] for i in ref_idx.tolist()], model_name)
    xc, _ = _tensor([files[i] for i in cal_idx.tolist()], model_name)
    return xr, xc, {"n_train_files": len(files)}


def val_set(per_class=10, model_name=NAMES["vit-b16"]):
    files = _list("val")
    by = {}
    for p, c in files:
        by.setdefault(c, []).append((p, c))
    items = [it for c in sorted(by) for it in by[c][:per_class]]
    return _tensor(items, model_name)


@torch.no_grad()
def accuracy(model, x, y, bs=256):
    dev = next(model.parameters()).device
    correct = 0
    for i in range(0, len(x), bs):
        logits = model(x[i:i + bs].to(dev))
        correct += int((logits.argmax(-1).cpu() == y[i:i + bs]).sum())
    return correct / len(x)
