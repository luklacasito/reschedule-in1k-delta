# ImageNet-1K DeiT-S (L=36 & L=24) — NCSA Delta Collaborator Guide

This package runs the remaining **ImageNet-1K DeiT-S** `L=36` (seed 0) and `L=24` (seeds 1 & 2) runs on **2×A100 GPUs** (`gpuA100x4` / `gpuA100x4-preempt`, `1.0×` / `0.5×` billing) using cooperative `flock`-locked pool workers.

## Quick Start (on DeltaAI GH200 or Delta A100 login node)

```bash
git clone https://github.com/luklacasito/reschedule-in1k-delta.git
cd reschedule-in1k-delta
WANDB_API_KEY="<key-from-lucas>" bash launch_collaborator_delta.sh
```

That automatically:
1. Detects **DeltaAI (`ghx4`, 2×GH200 — preferred, ~2× faster at 1.0× billing)** vs. **Delta (`gpuA100x4`/`gpuA100x4-preempt`, 2×A100)** and auto-detects your GPU Slurm account.
2. Submits `12` cooperative `8h` 2-GPU jobs (`N_JOBS=12`, customizable).
3. Uses the pre-installed PyTorch 2.12 environment — **no `pip`/`conda` install needed**.
4. Streams every epoch live to `https://wandb.ai/llama2cmu/imagenet1k-deits-residual-gates` (if `WANDB_API_KEY` is passed; otherwise saves locally to `runs/*/history.json`).
5. Coordinates via file locks so no two jobs run the same `(arm, seed)`, automatically resumes after preemption/timeout, and immediately starts the next target when one finishes.

## Default Target Queue (Non-Overlapping with Lucas's Active Runs)

All targets are automatically coordinated via W&B (`llama2cmu/imagenet1k-deits-residual-gates`) + local `flock` locks, so anything already started or finished on another account is skipped automatically:

1. **Tier 1 — Remaining `L=24` `n=3` + 15-block shallow baselines + LayerScale + theory/precedent controls:**
   - `d24_skip375_iso160` (`s2`), `d24_uniform_depth15_iso160` (`s0`), `d24_unit_depth15_iso160` (`s1, s2`), `d24_layerscale` (`s1, s2`), `d24_skip375_rev` (`s1, s2`), `d24_skip375` (`s1, s2`), `d24_mlp_only_taper` (`s0`), `d24_gamma_w_rev_g` (`s0`), `d24_rev_w_gamma_g` (`s0`)
2. **Tier 2 — `L=64` ImageNet-1K depth scaling (`n=3` seeds: `s0, s1, s2`, auto-checkpointed on ≤60 GB GPUs, native on GH200):**
   - `d64_gamma_cap`, `d64_uniform`, `d64_unit_uniform`, `d64_skip375_iso160` (`160` ep), `d64_layerscale`, `d64_gamma_cap_rev` (`s0–s2`), plus `d64_unit_depth40_iso160` (`s0`)
3. **Tier 3 — Remaining `L=36` `n=3` + LayerScale + 22-block shallow control:**
   - `d36_layerscale` (`s0, s1, s2`), `d36_unit_depth22_iso160` (`s0, s1, s2`), plus `s1` & `s2` for `d36_unit_uniform`, `d36_uniform`, `d36_gamma_cap`, `d36_gamma_cap_rev`, `d36_skip375_iso160`, `d36_skip375_rev`
3. **Tier 3 — Remaining `L=12` `n=3` seeds + LayerScale + 9-block shallow controls:**
   - `skip25_iso133` (`s2`), `skip25` (`s2`), `skip25_rev` (`s1, s2`), `gamma_cap_rev` (`s1, s2`), `layerscale` (`s0, s1, s2`), `unit_depth9_iso133` (`s1, s2`), `unif_depth9` (`s1, s2`)
4. **Tier 4 — Standard 300-epoch DeiT-S horizon (`L=12`, `s0`):**
   - `ep300_unit_uniform`, `ep300_uniform`, `ep300_gamma_cap`, `ep300_gamma_cap_rev`, `ep300_skip25_iso400` (`400` ep = exact `1.00×` iso-FLOP), `ep300_layerscale`
5. **Tier 5 — ViT-B/16 scale-up (`86.6M` params, `d=768`, `12` heads, `L=12`, `s0`):**
   - `vitb_unit_uniform`, `vitb_uniform`, `vitb_gamma_cap`, `vitb_gamma_cap_rev`, `vitb_skip25_iso133`, `vitb_skip25_rev`, `vitb_layerscale`

*(If you already cloned this repo before, just run `git pull` before launching — e.g. `N_JOBS=16 WANDB_API_KEY="<key>" bash launch_collaborator_delta.sh`.)*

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
  Run `setup_imagenet_data.sh` once (~15 min) from either a local ImageNet ImageFolder (`train/` + `val/`) or directly from HuggingFace (`ILSVRC/imagenet-1k`):
  ```bash
  # Option A: existing ImageFolder
  SRC=/path/to/imagenet bash setup_imagenet_data.sh

  # Option B: download & pack directly from HuggingFace
  HF_TOKEN=hf_... bash setup_imagenet_data.sh

  # Then launch with the printed DATA_DIR:
  DATA_DIR=/path/to/your/imagenet_fast WANDB_API_KEY="<key-from-lucas>" bash launch_collaborator_delta.sh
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
