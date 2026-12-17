#!/bin/bash
# One-command launcher for NCSA Delta collaborators (2xA100 cooperative pool).
# Usage:
#   bash launch_collaborator_delta.sh                  # auto-detects GPU account, submits 12 x 8h jobs
#   ACCOUNT=xxxx-delta-gpu N_JOBS=10 bash launch_collaborator_delta.sh
#   DATA_DIR=/path/to/imagenet_fast N_JOBS=8 TIME_LIMIT=06:00:00 bash launch_collaborator_delta.sh
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_DIR"
mkdir -p logs runs/locks

# 1. Auto-detect Delta GPU Slurm account if not provided
if [[ -z "${ACCOUNT:-}" ]]; then
    ACCOUNT=$(sacctmgr -n -P show assoc user="$USER" format=account 2>/dev/null | grep -E "delta-gpu$" | head -n1 || true)
fi
if [[ -z "${ACCOUNT:-}" ]]; then
    echo "ERROR: Could not auto-detect your Delta GPU account."
    echo "Run 'accounts' to see your *-delta-gpu account, then re-run:"
    echo "  ACCOUNT=<your-account>-delta-gpu bash launch_collaborator_delta.sh"
    exit 1
fi

DATA_DIR="${DATA_DIR:-/work/nvme/bjue/lfernandezsarmiento/imagenet_fast}"
RUN_ROOT="${RUN_ROOT:-$REPO_DIR/runs}"
N_JOBS="${N_JOBS:-12}"
TIME_LIMIT="${TIME_LIMIT:-08:00:00}"

if [[ ! -f "$DATA_DIR/READY.json" ]]; then
    echo "WARNING: $DATA_DIR/READY.json is not readable from your account right now."
    echo "Either ask Lucas to grant read access / add you to bjue, OR pack ImageNet first:"
    echo "  python3 pack_nvme.py --src /path/to/imagenet_imagefolder --out \$SCRATCH/imagenet_fast"
    echo "  DATA_DIR=\$SCRATCH/imagenet_fast ACCOUNT=$ACCOUNT bash launch_collaborator_delta.sh"
    exit 1
fi

echo "Submitting ${N_JOBS} cooperative 2xA100 jobs (wall=${TIME_LIMIT} each)"
echo "  Account  : ${ACCOUNT}"
echo "  Data     : ${DATA_DIR}"
echo "  Run root : ${RUN_ROOT}"
echo "  Partition: gpuA100x4 (1.0x), gpuA100x4-preempt (0.5x) [excluding gpuc02]"

for i in $(seq -w 1 "$N_JOBS"); do
    sbatch \
        -A "$ACCOUNT" \
        -J "resched-2g-${i}" \
        --time="$TIME_LIMIT" \
        --export="ALL,REPO_DIR=${REPO_DIR},RUN_ROOT=${RUN_ROOT},DATA_DIR=${DATA_DIR}" \
        collaborator_delta_2gpu.sbatch
done

echo ""
echo "Done! Check status with:"
echo "  squeue -u \$USER"
echo "  ls -la ${RUN_ROOT}"
