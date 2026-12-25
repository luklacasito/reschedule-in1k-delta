#!/bin/bash
# Cooperative 2xGH200 DDP worker on NCSA DeltaAI (ghx4) for ImageNet-1K DeiT-S (L=36 & L=24).
# Exact 512 global batch (256/GPU), 128 Grace CPUs (32 workers/rank), torch.compile, BF16, fused AdamW.
# ~2x faster than Delta 2xA100 at 1.0x billing.
#SBATCH -p ghx4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=128
#SBATCH --mem=240G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH -o logs/collab_gh200_%x_%j.out
#SBATCH -e logs/collab_gh200_%x_%j.err

set -euo pipefail

REPO_DIR="${REPO_DIR:-$SLURM_SUBMIT_DIR}"
RUN_ROOT="${RUN_ROOT:-$REPO_DIR/runs}"
DATA_DIR="${DATA_DIR:-/work/nvme/bjue/lfernandezsarmiento/imagenet_fast}"

# Auto-resolve DeltaAI's pre-installed PyTorch 2.12 ARM/GH200 environment (no conda install needed)
if [[ -x "/sw/user/python/miniforge3-pytorch-2.12.0/bin/torchrun" ]]; then
    TORCHRUN="/sw/user/python/miniforge3-pytorch-2.12.0/bin/torchrun"
    PY="/sw/user/python/miniforge3-pytorch-2.12.0/bin/python"
elif [[ -x "/sw/rh9.4/user/python/conda-env/pytorch-2.12.1-cu130/bin/torchrun" ]]; then
    TORCHRUN="/sw/rh9.4/user/python/conda-env/pytorch-2.12.1-cu130/bin/torchrun"
    PY="/sw/rh9.4/user/python/conda-env/pytorch-2.12.1-cu130/bin/python"
else
    TORCHRUN="$(command -v torchrun)"
    PY="$(command -v python3)"
fi

cd "$REPO_DIR"
mkdir -p "$REPO_DIR/logs" "$RUN_ROOT/locks" "$RUN_ROOT/pool_reroute-s0"
touch "$RUN_ROOT/pool_reroute-s0/complete.json.bak"
rm -f "$RUN_ROOT/pool_reroute-s0/complete.json"

if [[ ! -f "$DATA_DIR/READY.json" ]]; then
    echo "ERROR: $DATA_DIR/READY.json not found or not readable."
    echo "Set DATA_DIR to your packed ImageNet-1K directory (see README.md)."
    exit 1
fi

# High-ROI queue (with automatic W&B claim check skipping anything already started/finished on Lucas's account):
# Tier 0 (12): Core skip+varwidth depth-scaling curve (L=12, L=24 iso160 & 100ep, L=36 iso160, n=3: s0 first then s1/s2)
# Tier 1 (17): L=36 strong baselines (LayerScale, LayerScale+DP0.3, Uniform+DP0.3, 22-block iso-param) + L=24 s2 + controls
# Tier 2 (6):  L=64 depth scaling (s0: gamma_cap, skip375_varwidth_iso160, uniform, unit_uniform, skip375_iso160, layerscale)
# Tier 3 (8):  L=36 n=3 core 4 arms (unit_uniform, uniform, gamma_cap, skip375_iso160 s1/s2)
# Tier 4 (4):  L=12 n=3 essentials (skip25_iso133 s2, layerscale s0, unit_depth9_iso133 s1/s2)
# Tier 5 (10): 300-ep DeiT-S (s0) + ViT-B/16 86.6M (s0), including skip25_varwidth
export COLLAB_TARGETS="${COLLAB_TARGETS:-skip25_varwidth_iso133:0:133,d24_skip375_varwidth_iso160:0:160,d24_skip375_varwidth:0:100,d36_skip375_varwidth_iso160:0:160,skip25_varwidth_iso133:1:133,d24_skip375_varwidth_iso160:1:160,d24_skip375_varwidth:1:100,d36_skip375_varwidth_iso160:1:160,skip25_varwidth_iso133:2:133,d24_skip375_varwidth_iso160:2:160,d24_skip375_varwidth:2:100,d36_skip375_varwidth_iso160:2:160,d36_layerscale:0:100,d36_layerscale_dp03:0:100,d36_uniform_dp03:0:100,d36_uniform_depth22_iso160:0:160,d24_unit_uniform:2:100,d24_uniform:2:100,d24_gamma_cap:2:100,d24_gamma_cap_rev:2:100,d24_skip375_iso160:2:160,d24_uniform_depth15_iso160:0:160,d24_unit_depth15_iso160:1:160,d24_unit_depth15_iso160:2:160,d24_layerscale:1:100,d24_layerscale:2:100,d24_mlp_only_taper:0:100,d24_gamma_w_rev_g:0:100,d24_rev_w_gamma_g:0:100,d64_gamma_cap:0:100,d64_skip375_varwidth_iso160:0:160,d64_uniform:0:100,d64_unit_uniform:0:100,d64_skip375_iso160:0:160,d64_layerscale:0:100,d36_unit_uniform:1:100,d36_uniform:1:100,d36_gamma_cap:1:100,d36_skip375_iso160:1:160,d36_unit_uniform:2:100,d36_uniform:2:100,d36_gamma_cap:2:100,d36_skip375_iso160:2:160,skip25_iso133:2:133,layerscale:0:100,unit_depth9_iso133:1:133,unit_depth9_iso133:2:133,ep300_unit_uniform:0:300,ep300_uniform:0:300,ep300_gamma_cap:0:300,ep300_skip25_iso400:0:400,ep300_skip25_varwidth_iso400:0:400,vitb_unit_uniform:0:100,vitb_uniform:0:100,vitb_gamma_cap:0:100,vitb_skip25_iso133:0:133,vitb_skip25_varwidth_iso133:0:133}"

# Stream to Lucas's W&B project if WANDB_API_KEY (or ~/.netrc) is present; otherwise disable cleanly
unset WANDB_SERVICE WANDB_RUN_ID WANDB_RESUME
export WANDB_ENTITY="${WANDB_ENTITY:-llama2cmu}"
export WANDB_PROJECT="${WANDB_PROJECT:-imagenet1k-deits-residual-gates}"
if [[ -z "${WANDB_API_KEY:-}" ]] && ! grep -q "api.wandb.ai" "$HOME/.netrc" 2>/dev/null; then
    export WANDB_MODE=disabled
fi

SM_TAG=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d ". " || echo "sm90")
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 CXX=g++ CC=gcc
export TORCHINDUCTOR_CACHE_DIR="/tmp/inductor_arm_${SM_TAG}_${SLURM_JOB_ID}"
export TRITON_CACHE_DIR="/tmp/triton_arm_${SM_TAG}_${SLURM_JOB_ID}"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"

NOW=$(date +%s)
END_TIME="${SLURM_JOB_END_TIME:-$((NOW + 28800))}"
MAX_WALL=$((END_TIME - NOW - 300))
(( MAX_WALL < 600 )) && MAX_WALL=600
RDZV_PORT=$((29500 + (SLURM_JOB_ID % 10000)))

echo "[collab-gh200] host=$(hostname) gpus=$(nvidia-smi --query-gpu=name --format=csv,noheader | paste -sd, -) job=${SLURM_JOB_ID} MAX_WALL=${MAX_WALL}s DATA=${DATA_DIR} RUN_ROOT=${RUN_ROOT}"

"$TORCHRUN" \
    --standalone \
    --nnodes=1 \
    --nproc_per_node=2 \
    --master_port="$RDZV_PORT" \
    train_ddp.py \
    --arm pool_reroute \
    --seed 0 \
    --epochs 100 \
    --data-dir "$DATA_DIR" \
    --run-root "$RUN_ROOT" \
    --batch-size 512 \
    --lr 5e-4 \
    --weight-decay 0.05 \
    --num-workers 32 \
    --max-wall-sec "$MAX_WALL"
