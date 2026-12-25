#!/bin/bash
# Post-hoc Official 50k IN-1K Val + Clean Gen Gap + 5 Corruptions + OOD (V2/A/R)
# + Frozen Linear-Probe Transfer (CIFAR-100, Pets, Flowers-102) on 1xA100 (~2-3 min/ckpt).
# IMPORTANT: Run `--download-only` on the login node once before submitting so GPU nodes do zero downloads.
#SBATCH -p gpuA100x4,gpuA100x4-preempt,gpuA40x4
#SBATCH --exclude=gpuc02
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=14
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH -o logs/eval_ood_%j.out
#SBATCH -e logs/eval_ood_%j.err

set -euo pipefail

REPO_DIR="${REPO_DIR:-$SLURM_SUBMIT_DIR}"
RUN_ROOT="${RUN_ROOT:-$REPO_DIR/runs}"
DATA_DIR="${DATA_DIR:-/work/nvme/bjue/lfernandezsarmiento/imagenet_fast}"
CACHE_DIR="${CACHE_DIR:-$REPO_DIR/ood_eval_cache}"
OUT_JSON="${OUT_JSON:-$REPO_DIR/results/ood_and_generalization_eval.json}"

if [[ -x "/sw/rh9.4/user/python/conda-env/pytorch-2.12.1-cu130/bin/python" ]]; then
    PY="/sw/rh9.4/user/python/conda-env/pytorch-2.12.1-cu130/bin/python"
elif [[ -x "/sw/user/python/miniforge3-pytorch-2.12.0/bin/python" ]]; then
    PY="/sw/user/python/miniforge3-pytorch-2.12.0/bin/python"
else
    PY="$(command -v python3)"
fi

cd "$REPO_DIR"
mkdir -p logs results

EXTRA_ARGS=()
if [[ -n "${EVAL_TARGETS:-}" ]]; then
    EXTRA_ARGS+=(--targets "$EVAL_TARGETS")
else
    EXTRA_ARGS+=(--all-completed)
fi

export PYTHONUNBUFFERED=1
"$PY" eval_ood_and_generalization.py \
    --data-dir "$DATA_DIR" \
    --run-root "$RUN_ROOT" \
    --cache-dir "$CACHE_DIR" \
    --out-json "$OUT_JSON" \
    "${EXTRA_ARGS[@]}"
