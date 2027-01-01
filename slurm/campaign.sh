#!/usr/bin/env bash
# Submit every run behind the paper. Run on the cluster from the project root:
#   BIG=<partitions> SMALL=<partitions> bash slurm/campaign.sh [layerwise|networks|vision|misc|all]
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
  sub layers-qwen    $BIG   1-00:00:00 300G scripts/layerwise.py --model qwen2.5-7b
  sub layers-llama2  $BIG   0-20:00:00 250G scripts/layerwise.py --model llama2-7b --independent
  sub layers-llama3  $BIG   0-20:00:00 250G scripts/layerwise.py --model llama3.1-8b
  sub layers-mistral $BIG   0-20:00:00 250G scripts/layerwise.py --model mistral-7b
  sub layers-opt     $SMALL 0-08:00:00 160G scripts/layerwise.py --model opt-1.3b --independent
  sub layers-gpt2    $SMALL 0-04:00:00 96G  scripts/layerwise.py --model gpt2 --independent
  sub layers-vit     $SMALL 0-08:00:00 128G scripts/layerwise.py --model vit-b16 --ref-tokens $((4096*197)) \
    --cal-windows 4,16,64,256,1024
fi

# plain SVD and the reference do not depend on the calibration set: one run is enough
SAMPLES="diag@262144,asvd@262144,sub@1024,sub@4096,sub@16384,sub@65536,sub@262144"
if [[ $what == networks || $what == all ]]; then
  for c in sequential independent; do
    for keep in 0.8 0.6; do
      sub llama2-${c:0:3}-$keep $BIG 1-00:00:00 250G scripts/networks.py --model llama2-7b --calibration $c \
        --keep $keep --c4 --bs-eval 4 --hidden-windows 4 \
        --whiteners "identity,${SAMPLES/sub@1024,/}$([[ $c == independent ]] && echo ',sub@4096!gels')"
    done
    for frac in 0.5 0.25; do
      for seed in 0 1 2; do
        w=$SAMPLES
        [[ $seed == 0 ]] && w="identity,$SAMPLES,ref"
        [[ $seed == 0 && $c == independent && $frac == 0.5 ]] && w="$w,sub@1024!gels,sub@1024!pinv"
        sub gpt2-${c:0:3}-$frac-$seed $SMALL 0-08:00:00 96G scripts/networks.py --model gpt2 --calibration $c \
          --frac $frac --seed $seed --c4 --ref-tokens 1048576 --whiteners "$w"
      done
    done
  done
fi

if [[ $what == vision || $what == all ]]; then
  for c in sequential independent; do
    for frac in 0.5 0.25; do
      sub vit-${c:0:3}-$frac $SMALL 0-06:00:00 128G scripts/vision_transformer.py --calibration $c --frac $frac
    done
  done
fi

if [[ $what == misc || $what == all ]]; then
  sub numerics-gpt2   $SMALL 0-02:00:00 96G  scripts/numerics.py --model gpt2 --layers 5:mlp_in,5:mlp_out
  sub numerics-llama2 $BIG   0-06:00:00 200G scripts/numerics.py --model llama2-7b --layers 31:attn_in,31:mlp_out
  sub latency  $BIG 0-02:00:00 128G scripts/latency.py     # the timings of the paper: A100-SXM4-80GB
  sub decoding $BIG 0-01:30:00 128G scripts/decoding.py
fi
