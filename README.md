# How Accurate Must the Whitener Be?

Code and result summaries for the paper

> Van Tien Pham. **How Accurate Must the Whitener Be? Transfer Bounds for Activation-Aware
> Low-Rank Compression of Neural Networks.** *Neurocomputing* (2026), 135823.
> [https://doi.org/10.1016/j.neucom.2026.135823](https://doi.org/10.1016/j.neucom.2026.135823)

Project page: [whitener-bounds.github.io](https://whitener-bounds.github.io/)

Activation-aware low-rank compression replaces each weight matrix by two thin factors chosen to
preserve the layer's outputs on calibration data. Many methods (plain SVD, ASVD, SVD-LLM and
CARE, for example) compute these factors with one classical estimator, reduced-rank regression,
and differ in the whitener, a stand-in for the activation second moment: the identity, a
diagonal matrix or a sample second moment, often damped. The paper studies how errors in the
whitener transfer to the compressed layer. In short:

- The compressed layer's error is at most the optimal error times a constant set by the
  generalized eigenvalues of the whitener and the true second moment. This multiplicative bound
  needs no spectral gap, conditioning or invertibility, and it is sharp.
- The factors themselves obey no such bound: a nearly exact whitener can give entirely wrong
  factors and a near-optimal output.
- In the models studied, most input directions carry almost no activation energy, so the
  constant is large even for accurate whiteners. An interpolated bound between the
  multiplicative bound and an additive one is never worse than either and always finite.
- For damped whiteners, the multiplicative bound applied to the damped objective separates a
  variance term, governed by an effective dimension, from an explicit bias. The calibration
  data needed then scale with this dimension, not the width, even for dependent tokens.
- On six language models of up to 8B parameters and a vision transformer, every bound holds in
  all 13,968 cases. On GPT-2, the average layer error ranks the whiteners nearly as perplexity
  does, and activation drift explains the main exception.

This repository contains the experiments, the JSON summaries of every run behind the paper,
and the scripts that turn them into its tables, figures and the numbers its text quotes.

## Contents

| Path | What it holds |
|---|---|
| `wr/` | the library: the estimator in projection form, the reference quantities and every bound, in double precision (`linalg.py`); calibration data (`data.py`); model hooks (`modelutil.py`); ViT-B/16 on ImageNet (`vision.py`) |
| `scripts/` | the experiments (GPU); each run writes one JSON summary to `results/` |
| `results/` | the summaries of every run behind the paper (14 MB) |
| `analysis/` | turns `results/` into `tex/` (Python standard library only) |
| `tex/` | the LaTeX tables, the pgfplots sources of Figs. 1 and 2 and `numbers.tex`, one macro per number quoted in the text, as the paper inputs them |
| `slurm/` | the Slurm job runner and `campaign.sh`, which lists every run of the paper with its arguments |
| `tests/` | the linear algebra checked against direct computations |

## Reproducing the paper from the results (CPU)

```bash
git clone https://github.com/whitener-bounds/whitener-bounds.git
cd whitener-bounds
make tables     # results/ -> tex/ (a few seconds, Python 3 standard library only)
make check      # the same, then verify that tex/ is byte-identical to the committed files
```

The files in `tex/` use the paper's LaTeX macros (`\erank`, `\Ms`, ...), so they compile
inside the paper's preamble rather than on their own.

## Running the experiments (GPU)

Requirements: Linux, Python 3.10–3.12, [uv](https://docs.astral.sh/uv/) (or pip), and a
CUDA GPU, with 80 GB for the 7–8B models.

```bash
uv sync --extra dev        # or: pip install -e ".[dev]"
make test                  # the linear algebra against direct computations
```

`pyproject.toml` pins PyTorch 2.6 and transformers 4.57.6, the versions the experiments ran
with. Models come from the Hugging Face Hub: `gpt2`, `facebook/opt-1.3b`,
`meta-llama/Llama-2-7b-hf`, `meta-llama/Llama-3.1-8B`, `mistralai/Mistral-7B-v0.1` and
`Qwen/Qwen2.5-7B` (the Llama models are gated: accept their licenses on the Hub and log in
with `huggingface-cli login`), and ViT-B/16 from timm
(`vit_base_patch16_224.augreg_in21k_ft_in1k`). Calibration and evaluation data are
WikiText-2 (raw) and the first shard of the C4 validation split, downloaded from the Hub, and
ImageNet-1k for the vision transformer, read from the folder in the `IMAGENET` environment
variable (`$IMAGENET/train/<class>/` and `$IMAGENET/val/<class>/`).

| Script | What it measures | In the paper |
|---|---|---|
| `scripts/layerwise.py` | second moments of 12 layers per model; every surrogate against the reference; all bounds; token dependence; the ridge rules | Sections 9.2–9.6, Fig. 1 |
| `scripts/numerics.py` | the same estimator evaluated by seven algorithms | Section 9.7 |
| `scripts/downstream.py` | end-to-end compression of GPT-2 and Llama-2-7B, with independent or sequential calibration | Section 9.8, Fig. 2 |
| `scripts/sensitivity.py` | downstream sensitivities, one matrix compressed at a time | Fig. 2(d) |
| `scripts/vit_down.py` | end-to-end compression of ViT-B/16 on ImageNet | Section 9, *A vision transformer* |
| `scripts/latency.py`, `scripts/latency_compiled.py` | inference cost of the factorization | Section 9, *Inference cost* |

For example:

```bash
uv run python scripts/layerwise.py --model llama2-7b --seed 0 --iid
uv run python scripts/downstream.py --model gpt2 --pipeline sequential --frac 0.25 --seed 0 \
    --c4 --surrogates identity,diag@262144,sub@1024,sub@16384,cv@4096,ref
```

A surrogate is named by its kind and a number of calibration tokens `m`: `identity`,
`diag@m` (diagonal of the sample second moment), `asvd@m` (the ASVD scaling), `sub@m` (sample
second moment), `sub@m+rL` (the same with a ridge `lambda = L * tr(Sigma_m)/d`), `ref` (the
reference second moment); `auto@m`, `cert@m` and `cv@m` choose the ridge from the calibration
data by the three rules of the paper (plug-in bound, certificate, split-half
cross-validation); `sub@m!gels` and `sub@m!pinv` evaluate the estimator through an inverse
(QR) or a pseudo-inverse, for comparison.

Each run overwrites its own summary in `results/` (`git diff --stat results/` shows what
changed), and `make check` then compares the tables, figures and numbers with the paper's.
On a Slurm cluster, `slurm/campaign.sh` submits every run of the paper through
`slurm/run.slurm`:

```bash
BIG=<partitions with 80 GB GPUs> SMALL=<partitions with 40 GB GPUs> bash slurm/campaign.sh all
```

## Citation

```bibtex
@article{pham2026whitener,
  author  = {Pham, Van Tien},
  title   = {How Accurate Must the Whitener Be? {T}ransfer Bounds for Activation-Aware
             Low-Rank Compression of Neural Networks},
  journal = {Neurocomputing},
  year    = {2026},
  pages   = {135823},
  doi     = {10.1016/j.neucom.2026.135823}
}
```

## License

Apache License 2.0 (`LICENSE`).
