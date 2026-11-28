#!/usr/bin/env bash
# Add the emulated head-L1 elevation map (map_l1) to built FailBench shards,
# on MIG slices of the Hopper cluster. Submit from the repo root:
#
#   sbatch --array=0-3 failbench/cluster/relabel_l1.sbatch
#
# Task i of N (N = array size) takes every N-th shard from i. OUT must be a
# fresh dir (shard dirs already in it are skipped, so a rerun resumes).
#
# Settings (environment variables, with defaults):
#   SRC     built shards, default samples_driven_v5
#   OUT     output dir, default ${SRC}_l1
#   BEHIND  elevation_grid's behind (m), default 1.6
#   INDEX, COUNT  override the array split (smoke: COUNT=200 runs one shard)
#SBATCH --partition=gpuq
#SBATCH --qos=gpu
#SBATCH --job-name=failbench_relabel_l1
#SBATCH --output=/scratch/%u/logs/failbench_relabel_l1-%A_%a.out
#SBATCH --error=/scratch/%u/logs/failbench_relabel_l1-%A_%a.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:3g.40gb:1
#SBATCH --mem=48G
#SBATCH --export=ALL
#SBATCH --time=02:00:00
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(git rev-parse --show-toplevel)}"
source go2_him/cluster/env.sh

FAILBENCH_ROOT="${FAILBENCH_ROOT:-/scratch/$USER/failbench}"
SRC="${SRC:-samples_driven_v5}"
OUT="${OUT:-${SRC}_l1}"
INDEX="${INDEX:-${SLURM_ARRAY_TASK_ID:-0}}"
COUNT="${COUNT:-${SLURM_ARRAY_TASK_COUNT:-1}}"

echo "[failbench] $(date) host=$(hostname) job=${SLURM_JOB_ID:-local} task=$INDEX/$COUNT"
PYTORCH_ALLOC_CONF=expandable_segments:True uv run python -m failbench.data.relabel_l1 \
  --src "$FAILBENCH_ROOT/$SRC" --out "$FAILBENCH_ROOT/$OUT" \
  --index "$INDEX" --count "$COUNT" --behind "${BEHIND:-1.6}"
echo "[failbench] $(date) done"
