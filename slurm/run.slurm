#!/bin/bash
# Generic Slurm runner: one GPU job running one experiment script.
#
#   sbatch --job-name=NAME -p <PARTITIONS> --time=0-08:00:00 slurm/run.slurm \
#     scripts/<script>.py <args...>
#
# Everything after the script name is handed to the interpreter untouched, and
# the full command is echoed into the log so a job records what produced it.
# Resource flags are set on the sbatch command line (slurm/campaign.sh), not
# here, so one file serves every experiment; anything passed to sbatch overrides
# the #SBATCH defaults below.
#
# Submit from the project root, where logs/ must already exist: Slurm opens
# --output below *before* this script runs, so a missing directory kills the job
# with no log to explain it (slurm/campaign.sh creates it).

#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=0-08:00:00

set -euo pipefail

# $SLURM_SUBMIT_DIR, not a hardcoded path: the job must run from wherever it was
# submitted, or relative paths resolve against the wrong root.
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

# Compute nodes often have no internet access. Offline mode makes a cache miss
# fail at once and name the missing file, instead of timing out on the Hub.
# Fill the Hugging Face cache beforehand on a machine with internet access (for
# example `huggingface-cli download gpt2`), or submit with HF_HUB_OFFLINE=0.
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"

echo "job       : ${SLURM_JOB_NAME:-?} (${SLURM_JOB_ID:-?})"
echo "node      : $(hostname)"
echo "partition : ${SLURM_JOB_PARTITION:-?}"
echo "submitted : $SLURM_SUBMIT_DIR"
echo "started   : $(date -Is)"
echo "git       : $(git rev-parse --short=12 HEAD 2>/dev/null || echo 'not a git checkout')"
echo "command   : uv run --no-sync $*"
echo

# Record what the job actually got: when a run behaves differently from an
# identical one, the GPU or driver of the assigned node is the usual reason.
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
echo

# --no-sync runs in the environment as installed by `uv sync`, without
# re-resolving it at every job.
uv run --no-sync "$@"

echo
echo "finished  : $(date -Is)"
