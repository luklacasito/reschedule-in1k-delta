# ImageNet-1K DeiT-S (L=36 & L=24) — NCSA Delta Collaborator Guide

This package runs the remaining **ImageNet-1K DeiT-S** `L=36` (seed 0) and `L=24` (seeds 1 & 2) runs on **2×A100 GPUs** (`gpuA100x4` / `gpuA100x4-preempt`, `1.0×` / `0.5×` billing) using cooperative `flock`-locked pool workers.

## Quick Start (on Delta login node)

```bash
git clone https://github.com/luklacasito/reschedule-in1k-delta.git
cd reschedule-in1k-delta
bash launch_collaborator_delta.sh
```

That automatically:
1. Detects your `*-delta-gpu` Slurm account (or pass `ACCOUNT=xxxx-delta-gpu`).
2. Submits `12` cooperative `8h` 2×A100 jobs (`N_JOBS=12`, customizable).
3. Uses Delta's pre-installed PyTorch 2.12 CUDA 13 environment (`/sw/rh9.4/user/python/conda-env/pytorch-2.12.1-cu130`) — **no `pip`/`conda` install needed**.
4. Coordinates via file locks so no two jobs run the same `(arm, seed)`, automatically resumes after preemption/timeout, and immediately starts the next target when one finishes.

## Default Target Queue (Non-Overlapping with Lucas's Active Runs)

1. **`L=36` core (`s0`):** `d36_unit_uniform`, `d36_gamma_cap`, `d36_gamma_cap_rev`, `d36_skip375_iso160` (`160` ep), `d36_skip375_rev`
2. **`L=24` `n=3` (`s1` & `s2`):** `d24_unit_uniform`, `d24_uniform`, `d24_gamma_cap`, `d24_gamma_cap_rev`, `d24_skip375_iso160` (`160` ep)

## Optional Settings

- **Specify account / job count / walltime:**
  ```bash
  ACCOUNT=xxxx-delta-gpu N_JOBS=10 TIME_LIMIT=08:00:00 bash launch_collaborator_delta.sh
  ```
- **Stream live metrics to W&B (optional):**
  ```bash
  export WANDB_API_KEY="<key>"
  bash launch_collaborator_delta.sh
  ```
- **If `/work/nvme/bjue/lfernandezsarmiento/imagenet_fast` is not readable from your account:**
  Pack any ImageNet-1K ImageFolder (`train/` + `val/`) once into your scratch directory (~15 min):
  ```bash
  /sw/rh9.4/user/python/conda-env/pytorch-2.12.1-cu130/bin/python pack_nvme.py \
      --src /path/to/imagenet --out /scratch/$ACCOUNT/$USER/imagenet_fast
  DATA_DIR=/scratch/$ACCOUNT/$USER/imagenet_fast bash launch_collaborator_delta.sh
  ```

## Check Progress & Share Results Back

```bash
# Queue status
squeue -u $USER

# Live epoch progress across all runs
python3 -c '
import json, glob
for p in sorted(glob.glob("runs/*/history.json")):
    h = json.load(open(p))
    if h:
        r = h[-1]
        print(f"{p.split(\"/\")[1]:28s} ep={r[\"epoch\"]:3d} top1={r[\"val_top1\"]:.2f}% ce={r[\"val_ce\"]:.4f}")
'

# Package lightweight results (histories + complete.json) to send back
tar -czf in1k_results_$(date +%Y%m%d).tar.gz runs/*/history.json runs/*/complete.json
```
