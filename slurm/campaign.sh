#!/usr/bin/env bash
# Submit every run of the paper. Run on the cluster from the project root:
#   BIG=<partitions> SMALL=<partitions> bash slurm/campaign.sh [layerwise|downstream|vit|misc|all]
# BIG and SMALL are comma-separated Slurm partitions: BIG with 80 GB GPUs (the 7-8B models),
# SMALL with 40 GB or more. The memory requests below are for the job's CPU RAM.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
BIG=${BIG:?set BIG to the partitions with 80 GB GPUs}
SMALL=${SMALL:-$BIG}
sub() {  # name partitions time mem script args...
  local name=$1 parts=$2 t=$3 mem=$4; shift 4
  sbatch --job-name="$name" -p "$parts" --time="$t" --mem="$mem" --gres=gpu:1 --cpus-per-task=8 \
    slurm/run.slurm "$@" | awk -v n="$name" '{print n": "$0}'
}
what=${1:-all}

if [[ $what == layerwise || $what == all ]]; then
  sub lw-qwen   $BIG   1-00:00:00 300G scripts/layerwise.py --model qwen2.5-7b --seed 0
  sub lw-llama2 $BIG   0-20:00:00 250G scripts/layerwise.py --model llama2-7b --seed 0 --iid
  sub lw-llama3 $BIG   0-20:00:00 250G scripts/layerwise.py --model llama3.1-8b --seed 0
  sub lw-mistral $BIG  0-20:00:00 250G scripts/layerwise.py --model mistral-7b --seed 0
  sub lw-opt    $SMALL 0-08:00:00 160G scripts/layerwise.py --model opt-1.3b --seed 0 --iid
  sub lw-gpt2-0 $SMALL 0-04:00:00 96G  scripts/layerwise.py --model gpt2 --seed 0 --iid --save-grams
  sub lw-gpt2-1 $SMALL 0-04:00:00 96G  scripts/layerwise.py --model gpt2 --seed 1
  sub lw-gpt2-2 $SMALL 0-04:00:00 96G  scripts/layerwise.py --model gpt2 --seed 2
fi

GPT2_S0="identity,diag@262144,asvd@262144,sub@1024,sub@4096,sub@16384,sub@65536,sub@262144,\
sub@1024+r1e-4,sub@1024+r1e-2,sub@4096+r1e-4,sub@4096+r1e-2,sub@16384+r1e-4,sub@16384+r1e-2,\
auto@4096,cert@4096,cv@4096,auto@16384,cert@16384,cv@16384,ref,ref+r1e-4,sub@1024!gels,sub@1024!pinv,sub@4096!gels"
GPT2_SN="diag@262144,asvd@262144,sub@1024,sub@4096,sub@16384,sub@65536,sub@262144,\
sub@1024+r1e-4,sub@1024+r1e-2,sub@4096+r1e-4,sub@4096+r1e-2,sub@16384+r1e-4,sub@16384+r1e-2,\
auto@4096,cert@4096,cv@4096,auto@16384,cert@16384,cv@16384"
LLAMA="identity,diag@262144,asvd@262144,sub@4096,sub@16384,sub@65536,sub@262144,\
sub@4096+r1e-4,sub@16384+r1e-4,sub@16384+r1e-2,sub@65536+r1e-4,cert@16384,cv@16384,sub@4096!gels"

if [[ $what == downstream || $what == all ]]; then
  for pipe in sequential independent; do
    for keep in 0.8 0.6; do
      sub d-l2-${pipe:0:3}-$keep $BIG 1-00:00:00 250G scripts/downstream.py --model llama2-7b \
        --pipeline $pipe --keep $keep --seed 0 --c4 --bs-eval 4 --depth-windows 4 --surrogates "$LLAMA"
    done
  done
  for pipe in sequential independent; do
    for frac in 0.5 0.25; do
      sub d-g2-${pipe:0:3}-$frac-0 $SMALL 0-08:00:00 96G scripts/downstream.py --model gpt2 --pipeline $pipe \
        --frac $frac --seed 0 --c4 --ref-tokens 1048576 --surrogates "$GPT2_S0"
      for seed in 1 2; do
        sub d-g2-${pipe:0:3}-$frac-$seed $SMALL 0-08:00:00 96G scripts/downstream.py --model gpt2 \
          --pipeline $pipe --frac $frac --seed $seed --c4 --ref-tokens 1048576 --surrogates "$GPT2_SN"
      done
    done
  done
fi

if [[ $what == vit || $what == all ]]; then
  sub lw-vit $SMALL 0-08:00:00 128G scripts/layerwise.py --model vit-b16 --seed 0 \
    --ref-tokens $((4096*197)) --cal-windows 1024 --m-windows 4,16,64,256,1024
  for pipe in sequential independent; do
    for frac in 0.5 0.25; do
      sub v-${pipe:0:3}-$frac $SMALL 0-06:00:00 128G scripts/vit_down.py --pipeline $pipe --frac $frac --seed 0
    done
  done
fi

if [[ $what == misc || $what == all ]]; then
  sub num-gpt2  $SMALL 0-02:00:00 96G  scripts/numerics.py --model gpt2 --layers 5:mlp_in,5:mlp_out
  sub num-llama $BIG   0-06:00:00 200G scripts/numerics.py --model llama2-7b --layers 31:attn_in,31:mlp_out \
    --ref-tokens 262144 --ms 1024,4096,16384,65536
  sub sens-gpt2 $SMALL 0-02:00:00 96G  scripts/sensitivity.py --model gpt2 --fracs 0.5,0.25
  sub latency   $BIG 0-02:00:00 128G scripts/latency.py            # the paper's timings: A100-SXM4-80GB
  sub latcomp   $BIG 0-01:30:00 128G scripts/latency_compiled.py
fi
