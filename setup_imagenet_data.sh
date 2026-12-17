#!/bin/bash
# Self-contained ImageNet-1K packer for NCSA Delta / DeltaAI collaborators.
# Packs ImageNet into flat binary shards (~150 GB) needed by train_ddp.py.
#
# Usage:
#   # Option A: From an existing ImageFolder (containing train/ and val/ subdirs):
#   SRC=/path/to/imagenet DATA_DIR=/work/nvme/<acct>/$USER/imagenet_fast bash setup_imagenet_data.sh
#
#   # Option B: Download & pack directly from HuggingFace (ILSVRC/imagenet-1k):
#   HF_TOKEN=hf_... DATA_DIR=/work/nvme/<acct>/$USER/imagenet_fast bash setup_imagenet_data.sh
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_DIR"

# Resolve pre-installed Python on Delta / DeltaAI
if [[ -x "/sw/user/python/miniforge3-pytorch-2.12.0/bin/python" ]]; then
    PY="/sw/user/python/miniforge3-pytorch-2.12.0/bin/python"
elif [[ -x "/sw/rh9.4/user/python/conda-env/pytorch-2.12.1-cu130/bin/python" ]]; then
    PY="/sw/rh9.4/user/python/conda-env/pytorch-2.12.1-cu130/bin/python"
else
    PY="$(command -v python3)"
fi

# 1. If Lucas's pre-packed dataset is already readable, no packing needed!
SHARED_DATA="/work/nvme/bjue/lfernandezsarmiento/imagenet_fast"
if [[ -z "${DATA_DIR:-}" ]] && [[ -f "$SHARED_DATA/READY.json" ]]; then
    echo "Shared pre-packed ImageNet is already readable at: $SHARED_DATA"
    echo "You can launch training directly:"
    echo "  WANDB_API_KEY=\"<key>\" bash launch_collaborator_delta.sh"
    exit 0
fi

# 2. Pick a default output directory (~150 GB needed; prefer /work/nvme or /scratch)
if [[ -z "${DATA_DIR:-}" ]]; then
    ACCT=$(sacctmgr -n -P show assoc user="$USER" format=account 2>/dev/null | grep -E "(dtai-gh|delta-gpu)$" | head -n1 | cut -d- -f1 || true)
    if [[ -n "$ACCT" ]] && [[ -d "/work/nvme/$ACCT" ]]; then
        DATA_DIR="/work/nvme/$ACCT/$USER/imagenet_fast"
    elif [[ -n "$ACCT" ]] && [[ -d "/work/hdd/$ACCT" ]]; then
        DATA_DIR="/work/hdd/$ACCT/$USER/imagenet_fast"
    else
        DATA_DIR="$REPO_DIR/imagenet_fast"
    fi
fi

if [[ -f "$DATA_DIR/READY.json" ]]; then
    echo "ImageNet already packed and ready at: $DATA_DIR"
    echo "Launch training with:"
    echo "  DATA_DIR=$DATA_DIR WANDB_API_KEY=\"<key>\" bash launch_collaborator_delta.sh"
    exit 0
fi

mkdir -p "$DATA_DIR"

if [[ -n "${SRC:-}" ]]; then
    echo "[setup] Packing ImageFolder $SRC -> $DATA_DIR (~15 min)..."
    "$PY" pack_nvme.py --src "$SRC" --dst "$DATA_DIR"
elif [[ -n "${HF_TOKEN:-}" ]]; then
    echo "[setup] Downloading & packing ILSVRC/imagenet-1k from HuggingFace -> $DATA_DIR..."
    "$PY" -c "import datasets" 2>/dev/null || "$PY" -m pip install --user -q datasets pillow
    "$PY" pack_imagenet_hf.py --dst "$DATA_DIR"
else
    echo "Could not read $SHARED_DATA/READY.json, and neither SRC nor HF_TOKEN was provided."
    echo ""
    echo "Run ONE of these:"
    echo "  1) From an existing ImageNet ImageFolder (train/ + val/):"
    echo "     SRC=/path/to/imagenet DATA_DIR=$DATA_DIR bash setup_imagenet_data.sh"
    echo ""
    echo "  2) Directly from HuggingFace (requires free access to ILSVRC/imagenet-1k):"
    echo "     HF_TOKEN=hf_... DATA_DIR=$DATA_DIR bash setup_imagenet_data.sh"
    exit 1
fi

echo ""
echo "DONE! Now launch training with:"
echo "  DATA_DIR=$DATA_DIR WANDB_API_KEY=\"<key>\" bash launch_collaborator_delta.sh"
