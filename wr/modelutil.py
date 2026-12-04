"""Model loading, block/linear-layer discovery, weight orientation, and helpers
for early-stopped and block-wise forward passes."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

MODELS = {
    # name: (hf id, dtype, eval context)
    "gpt2": ("gpt2", torch.float32, 1024),
    "opt-1.3b": ("facebook/opt-1.3b", torch.float16, 2048),
    "llama2-7b": ("meta-llama/Llama-2-7b-hf", torch.float16, 2048),
    "llama3.1-8b": ("meta-llama/Llama-3.1-8B", torch.bfloat16, 2048),
    "mistral-7b": ("mistralai/Mistral-7B-v0.1", torch.bfloat16, 2048),
    "qwen2.5-7b": ("Qwen/Qwen2.5-7B", torch.bfloat16, 2048),
}


def load(name, device="cuda"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    hf, dtype, ctx = MODELS[name]
    tok = AutoTokenizer.from_pretrained(hf, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(hf, dtype=dtype, attn_implementation="sdpa")
    model.to(device).eval()
    model.config.use_cache = False
    return tok, model, ctx


def blocks_of(model):
    for path in ("transformer.h", "model.decoder.layers", "model.layers", "blocks"):
        obj = model
        try:
            for a in path.split("."):
                obj = getattr(obj, a)
            return obj
        except AttributeError:
            continue
    raise RuntimeError("cannot locate blocks")


def groups_of(block):
    """Linear layers of a block grouped by shared input, in forward order:
    [(group, [(name, module), ...]), ...]. The first module is the
    representative used by the layer-wise analysis."""
    if hasattr(block, "attn") and hasattr(block.attn, "c_attn"):        # GPT-2
        return [("attn_in", [("c_attn", block.attn.c_attn)]),
                ("attn_out", [("attn.c_proj", block.attn.c_proj)]),
                ("mlp_in", [("c_fc", block.mlp.c_fc)]),
                ("mlp_out", [("mlp.c_proj", block.mlp.c_proj)])]
    if hasattr(block, "attn") and hasattr(block.attn, "qkv"):           # timm ViT
        return [("attn_in", [("qkv", block.attn.qkv)]),
                ("attn_out", [("attn.proj", block.attn.proj)]),
                ("mlp_in", [("fc1", block.mlp.fc1)]),
                ("mlp_out", [("fc2", block.mlp.fc2)])]
    if hasattr(block, "fc1"):                                           # OPT
        a = block.self_attn
        return [("attn_in", [("q_proj", a.q_proj), ("k_proj", a.k_proj), ("v_proj", a.v_proj)]),
                ("attn_out", [("out_proj", a.out_proj)]),
                ("mlp_in", [("fc1", block.fc1)]),
                ("mlp_out", [("fc2", block.fc2)])]
    a, m = block.self_attn, block.mlp                                    # Llama / Mistral / Qwen2
    return [("attn_in", [("q_proj", a.q_proj), ("k_proj", a.k_proj), ("v_proj", a.v_proj)]),
            ("attn_out", [("o_proj", a.o_proj)]),
            ("mlp_in", [("up_proj", m.up_proj), ("gate_proj", m.gate_proj)]),
            ("mlp_out", [("down_proj", m.down_proj)])]


def is_conv1d(mod):
    return type(mod).__name__ == "Conv1D"


def get_W(mod):
    """Weight as d_in x d_out, float64, on the module's device."""
    w = mod.weight.detach()
    return (w if is_conv1d(mod) else w.T).to(torch.float64).contiguous()


def set_W(mod, M):
    with torch.no_grad():
        mod.weight.copy_((M if is_conv1d(mod) else M.T).to(mod.weight.dtype))


class Stop(Exception):
    pass


def stop_after(block):
    def hook(m, i, o):
        raise Stop
    return block.register_forward_hook(hook)


def forward_upto(model, ids, stop_block=None):
    h = stop_after(stop_block) if stop_block is not None else None
    try:
        model(ids)
    except Stop:
        pass
    finally:
        if h is not None:
            h.remove()


# ---------------------------------------------------------------------------
# block-wise processing: capture the inputs (and kwargs) of block 0
# ---------------------------------------------------------------------------
class _Catch(torch.nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.store = []

    def forward(self, *args, **kwargs):
        self.store.append((args[0].detach(), {k: v for k, v in kwargs.items()}))
        raise Stop


def capture_block0_inputs(model, windows, bs):
    """Run the embedding stage on every batch of windows and return a list of
    (hidden_states, kwargs) for block 0."""
    blocks = blocks_of(model)
    cat = _Catch(blocks[0])
    blocks[0] = cat
    try:
        for i in range(0, len(windows), bs):
            try:
                model(windows[i:i + bs].to(next(model.parameters()).device))
            except Stop:
                pass
    finally:
        blocks[0] = cat.inner
    return cat.store


def run_block(block, h, kw):
    out = block(h, **kw)
    return out[0] if isinstance(out, (tuple, list)) else out


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------
@torch.no_grad()
def perplexity(model, windows, bs=8):
    """exp(mean token NLL). A batch whose loss is not finite in the model's half
    precision (activation overflow) is re-evaluated window by window in float32;
    the half -> float32 -> half round trip leaves the weights unchanged.
    perplexity.fp32_windows records how many windows needed this."""
    dev = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    nll, n = 0.0, 0
    perplexity.fp32_windows = 0

    def batch_nll(x):
        logits = model(x).logits[:, :-1].float()
        tgt = x[:, 1:]
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="sum").item()

    for i in range(0, len(windows), bs):
        x = windows[i:i + bs].to(dev)
        v = batch_nll(x)
        if not math.isfinite(v) and dtype != torch.float32:
            model.float()
            v = sum(batch_nll(x[j:j + 1]) for j in range(len(x)))
            model.to(dtype)
            perplexity.fp32_windows += len(x)
        nll += v
        n += x[:, 1:].numel()
    return math.exp(nll / n) if math.isfinite(nll) else float("nan")


@torch.no_grad()
def hidden_states(model, windows, bs=4):
    dev = next(model.parameters()).device
    outs = None
    for i in range(0, len(windows), bs):
        hs = model(windows[i:i + bs].to(dev), output_hidden_states=True).hidden_states
        hs = [h.float().cpu() for h in hs]
        outs = hs if outs is None else [torch.cat([a, b], 0) for a, b in zip(outs, hs)]
    return outs
