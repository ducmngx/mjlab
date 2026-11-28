#!/usr/bin/env bash
# Add the robot's odometry to raw shards generated with ODOMETRY=1
# (failbench/data/relabel_odom.py), then build them (--odometry), on a CPU
# node of the Hopper cluster, one terrain seed per array task. Submit from the
# repo root with the generation's array and dirs:
#
#   sbatch --array=300-339 --export=ALL,RAW=/scratch/$USER/failbench/raw_home,SAMPLES=/scratch/$USER/failbench/samples_home failbench/cluster/relabel_odom.sbatch
#
# The estimator takes about 1.4 CPU s per trial: 4096 trials in ~3 min on 32
# cores. The odometry inputs (~1 GB per shard) are deleted once replayed.
#
# Settings (environment variables, with defaults):
#   RAW, SAMPLES  as in generate.sbatch (SAMPLES must be a fresh dir)
#   TERRAIN       default home
#   SEED          $SLURM_ARRAY_TASK_ID, else 0
#   BUILD_EXTRA   build.py arguments, default "--horizon-s 3.0" (driven data)
#SBATCH --partition=normal
#SBATCH --job-name=failbench_relabel_odom
#SBATCH --output=/scratch/%u/logs/failbench_relabel_odom-%A_%a.out
#SBATCH --error=/scratch/%u/logs/failbench_relabel_odom-%A_%a.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --export=ALL
#SBATCH --time=02:00:00
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(git rev-parse --show-toplevel)}"
source go2_him/cluster/env.sh

FAILBENCH_ROOT="${FAILBENCH_ROOT:-/scratch/$USER/failbench}"
RAW="${RAW:-$FAILBENCH_ROOT/raw_home}"
SAMPLES="${SAMPLES:-$FAILBENCH_ROOT/samples_home}"
TERRAIN="${TERRAIN:-home}"
SEED="${SEED:-${SLURM_ARRAY_TASK_ID:-0}}"
read -r -a build_extra <<< "${BUILD_EXTRA:---horizon-s 3.0}"

shopt -s nullglob
raw=()
for f in "$RAW/${TERRAIN}_s${SEED}_r"*.npz; do
  [[ "$f" == *_odom*.npz ]] || raw+=("$f")
done
echo "[failbench] $(date) host=$(hostname) job=${SLURM_JOB_ID:-local} seed=$SEED raw=${raw[*]}"
uv run python -m failbench.data.relabel_odom --raw "${raw[@]}" --delete-inputs
CUDA_VISIBLE_DEVICES= uv run python -m failbench.data.build --raw "${raw[@]}" \
  --output-dir "$SAMPLES" --odometry --device cpu "${build_extra[@]}"
echo "[failbench] $(date) done"
