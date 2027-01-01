#!/bin/bash
# One-command launcher for NCSA DeltaAI (2xGH200) or Delta (2xA100) collaborators.
# Auto-detects cluster & GPU account!
# Usage:
#   WANDB_API_KEY="<key>" bash launch_collaborator_delta.sh
#   ACCOUNT=xxxx-dtai-gh N_JOBS=12 TIME_LIMIT=08:00:00 WANDB_API_KEY="<key>" bash launch_collaborator_delta.sh
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_DIR"
mkdir -p logs runs/locks

# 1. Detect cluster (DeltaAI GH200 vs Delta A100)
HOST="$(hostname -f 2>/dev/null || hostname)"
if [[ "$HOST" == *dtai* ]] || sinfo -h -o "%P" 2>/dev/null | grep -q "^ghx4"; then
    CLUSTER="deltaai"
    SBATCH_FILE="collaborator_deltaai_2gpu.sbatch"
    ACCT_PATTERN="dtai-gh$"
    HW_DESC="2xGH200 (ghx4, 1.0x billing, ~2x faster than A100)"
    PREFIX="resched-gh"
else
    CLUSTER="delta"
    SBATCH_FILE="collaborator_delta_2gpu.sbatch"
    ACCT_PATTERN="delta-gpu$"
    HW_DESC="2xA40/A100 (gpuA40x4-preempt 0.25x, gpuA100x4-preempt 0.50x, fallback gpuA40x4/gpuA100x4, excl. gpuc02)"
    PREFIX="resched-2g"
fi

# 2. Auto-detect Slurm GPU account if not provided
if [[ -z "${ACCOUNT:-}" ]]; then
    ACCOUNT=$(sacctmgr -n -P show assoc user="$USER" format=account 2>/dev/null | grep -E "$ACCT_PATTERN" | head -n1 || true)
fi
if [[ -z "${ACCOUNT:-}" ]]; then
    echo "ERROR: Could not auto-detect your ${CLUSTER} GPU account."
    echo "Run 'accounts' to see your account name, then re-run:"
    echo "  ACCOUNT=<your-account> bash launch_collaborator_delta.sh"
    exit 1
fi

DATA_DIR="${DATA_DIR:-/work/nvme/bjue/lfernandezsarmiento/imagenet_fast}"
RUN_ROOT="${RUN_ROOT:-$REPO_DIR/runs}"
N_JOBS="${N_JOBS:-12}"
TIME_LIMIT="${TIME_LIMIT:-08:00:00}"
export WANDB_ENTITY="${WANDB_ENTITY:-llama2cmu}"
export WANDB_PROJECT="${WANDB_PROJECT:-imagenet1k-deits-residual-gates}"

if [[ ! -f "$DATA_DIR/READY.json" ]]; then
    echo "WARNING: $DATA_DIR/READY.json is not readable from your account right now."
    echo "Run setup_imagenet_data.sh once to pack ImageNet (~15 min):"
    echo "  SRC=/path/to/imagenet DATA_DIR=/work/nvme/<acct>/\$USER/imagenet_fast bash setup_imagenet_data.sh"
    echo "  # OR from HuggingFace:"
    echo "  HF_TOKEN=hf_... DATA_DIR=/work/nvme/<acct>/\$USER/imagenet_fast bash setup_imagenet_data.sh"
    echo "Then launch with:"
    echo "  DATA_DIR=/work/nvme/<acct>/\$USER/imagenet_fast WANDB_API_KEY=\"<key>\" bash launch_collaborator_delta.sh"
    exit 1
fi

echo "Submitting ${N_JOBS} cooperative jobs on ${CLUSTER} (wall=${TIME_LIMIT} each)"
echo "  Hardware : ${HW_DESC}"
echo "  Account  : ${ACCOUNT}"
echo "  Data     : ${DATA_DIR}"
echo "  Run root : ${RUN_ROOT}"
if [[ -n "${WANDB_API_KEY:-}" ]] || grep -q "api.wandb.ai" "$HOME/.netrc" 2>/dev/null; then
    echo "  W&B      : ENABLED -> ${WANDB_ENTITY}/${WANDB_PROJECT}"
else
    echo "  W&B      : disabled (pass WANDB_API_KEY=... to stream live to ${WANDB_ENTITY}/${WANDB_PROJECT})"
fi

PART_ARGS=()
if [[ -n "${PARTITIONS:-}" ]]; then
    PART_ARGS=(-p "$PARTITIONS")
fi

for i in $(seq -w 1 "$N_JOBS"); do
    sbatch \
        -A "$ACCOUNT" \
        -J "${PREFIX}-${i}" \
        --time="$TIME_LIMIT" \
        "${PART_ARGS[@]}" \
        --export="ALL,REPO_DIR=${REPO_DIR},RUN_ROOT=${RUN_ROOT},DATA_DIR=${DATA_DIR},WANDB_ENTITY=${WANDB_ENTITY},WANDB_PROJECT=${WANDB_PROJECT}" \
        "$SBATCH_FILE"
done

echo ""
echo "Done! Check status with:"
echo "  squeue -u \$USER"
echo "  ls -la ${RUN_ROOT}"
