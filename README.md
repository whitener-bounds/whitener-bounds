# How Accurate Must the Whitener Be?

Code and result summaries for the paper

> Van Tien Pham. **How Accurate Must the Whitener Be? Transfer Bounds for Activation-Aware
> Low-Rank Compression of Neural Networks.** *Neurocomputing* (2026) 135823.
> [doi:10.1016/j.neucom.2026.135823](https://doi.org/10.1016/j.neucom.2026.135823)

Project page: [whitener-bounds.github.io](https://whitener-bounds.github.io/)

Video: [the paper in nine minutes](https://youtu.be/u5AE7ke6FMo)
([slides](https://whitener-bounds.github.io/assets/whitener-bounds-slides.pdf))

<a href="https://youtu.be/u5AE7ke6FMo"><img src="https://whitener-bounds.github.io/assets/img/video.jpg" width="560" alt="Play the video on YouTube: How accurate must the whitener be?"></a>

Low-rank compression reduces the size of a neural network by replacing each weight matrix by two
thin factors. Activation-aware methods choose these factors to preserve the outputs of each layer
on calibration data. Many of these methods (SVD-LLM and CARE, for example) use one classical
formula and differ in the *whitener*, a matrix that stands in for the second moment of the layer's
inputs. Common whiteners are the identity (plain SVD), a diagonal matrix and a sample second
moment. The paper studies how errors in the whitener transfer to the compressed layer and to the
whole network:

- The output error of a compressed layer is at most `rho` times the smallest possible error, where
  `rho` measures how far the whitener is from the true second moment. The bound requires no
  assumption about the weight matrix or the rank.
- The output error of a compressed network is at most a weighted sum of its layer errors, measured
  on the inputs that the layers receive in this network.
- In six language models of up to 8B parameters and a vision transformer, most input directions
  carry almost no energy, and `rho` is large unless the whitener is accurate in these directions
  too.
- With enough calibration data, the sample second moment gives better results than the identity
  and diagonal whiteners. On GPT-2, the average layer error ranks the whiteners in nearly the same
  order as perplexity on WikiText-2.
- For the language models, sequential calibration, in which each layer is calibrated in the partly
  compressed network, helps most under strong compression.

This repository contains the experiments, the JSON summaries of their runs, and the scripts that
turn these summaries into the tables, the figures and the numbers quoted in the text.

## Contents

| Path | What it holds |
|---|---|
| `wr/` | the library: the compressed layer of Eq. (4), its error and the discrepancy `rho`, in double precision (`linalg.py`); texts and calibration windows (`data.py`); language models (`modelutil.py`); ViT-B/16 on ImageNet (`vision.py`); factorized layers for the timings (`factorized.py`) |
| `scripts/` | the experiments (GPU); each run writes one JSON summary to `results/` |
| `results/` | the summaries of the runs |
| `analysis/` | turns `results/` into `tex/` (Python standard library only) |
| `tex/` | the tables and figures of the paper in LaTeX, and a list of the numbers quoted in the text |
| `slurm/` | the Slurm job runner and `campaign.sh`, which lists the runs with their arguments |
| `tests/` | the linear algebra checked against direct computations |

| In the paper | In `tex/` |
|---|---|
| Table 3, effective ranks | `tab_models.tex` |
| Table 4, whiteners on one layer | `tab_layer.tex` |
| Tables 5 and 6, perplexity of GPT-2 and Llama-2-7B | `tab_networks.tex`, `tab_c4.tex` |
| Table 7, accuracy of ViT-B/16 | `tab_vit.tex` |
| Table 8, inference cost | `tab_latency.tex` |
| Figures 1, 2 and 3 | `fig_layers.tex`, `fig_diagonal.tex`, `fig_drift.tex` |
| Numbers quoted in the text, by section | [`numbers.md`](tex/numbers.md) |

## Reproducing the paper from the results (CPU)

```bash
git clone https://github.com/whitener-bounds/whitener-bounds.git
cd whitener-bounds
make tables     # results/ -> tex/ (a few seconds, Python 3 standard library only)
make check      # the same, then verify that tex/ is byte-identical to the committed files
make figures    # compile the figures to PDF files in build/ (needs pdflatex)
```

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
| `scripts/layerwise.py` | second moments of 12 layers per model; every whitener against the reference; consecutive and independent calibration tokens | Sections 6.2–6.4, Tables 3 and 4, Fig. 1 |
| `scripts/networks.py` | GPT-2 and Llama-2-7B compressed as whole networks, with independent or sequential calibration | Section 6.5, Tables 5 and 6, Figs. 2 and 3 |
| `scripts/vision_transformer.py` | the same for ViT-B/16 on ImageNet | Section 6.5, Table 7 |
| `scripts/numerics.py` | the compressed layer computed with and without an inverse | Section 6.6 |
| `scripts/latency.py`, `scripts/decoding.py` | inference cost of the factorization | Section 6.7, Table 8 |

For example:

```bash
uv run python scripts/layerwise.py --model gpt2 --independent
uv run python scripts/networks.py --model gpt2 --calibration sequential --frac 0.25 --seed 0 \
    --c4 --ref-tokens 1048576 --whiteners identity,diag@262144,asvd@262144,sub@16384,ref
```

A whitener is named by its kind and a number of calibration tokens `m`: `identity` (plain SVD),
`diag@m` (diagonal of the sample second moment), `asvd@m` (the ASVD whitener), `sub@m` (sample
second moment) and `ref` (the reference). `sub@m!gels` and `sub@m!pinv` compute the layer with a
least-squares solve and with a pseudo-inverse, for the comparison of Section 6.6.

Each run writes its own summary in `results/`, and continues it if the file exists.
`make check` then compares the tables, figures and numbers with those of the paper. On a Slurm
cluster, `slurm/campaign.sh` submits the runs through `slurm/run.slurm`:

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
  pages   = {135823},
  year    = {2026},
  doi     = {10.1016/j.neucom.2026.135823}
}
```

## License

Apache License 2.0 (`LICENSE`).
