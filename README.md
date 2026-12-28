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

## Default Target Queue (Authoritative 53-Run Priority List)

`COLLAB_TARGETS` in `collaborator_delta_2gpu.sbatch` / `collaborator_deltaai_2gpu.sbatch` is the single source of truth (ignoring `AGED_REROUTE_TARGETS` in `train_ddp.py`). Workers run in exact priority order from Tier 0 down and skip anything already started/completed via `flock` + W&B:

0. **Tier 0 — Core Combined Schedule (`skip + varwidth`, `n=3` iso-FLOP + `s0` 100-ep, 10 runs — highest priority, `s0` first then `s1, s2`):**
   - `skip25_varwidth_iso133` (`L=12`, 133 ep, `s0..s2`), `d24_skip375_varwidth_iso160` (`L=24`, 160 ep, `s0..s2`), `d24_skip375_varwidth` (`L=24`, 100 ep, `s0` only), `d36_skip375_varwidth_iso160` (`L=36`, 160 ep, `s0..s2`)
1. **Tier 1 — `L=36` strong baselines + `L=24` `n=3` & controls (17 runs):**
   - `d36_layerscale`, `d36_layerscale_dp03`, `d36_uniform_dp03`, `d36_uniform_depth22_iso160` (`s0`)
   - `d24_unit_uniform`, `d24_uniform`, `d24_gamma_cap`, `d24_gamma_cap_rev`, `d24_skip375_iso160` (`s2`)
   - `d24_uniform_depth15_iso160` (`s0`), `d24_unit_depth15_iso160` (`s1, s2`), `d24_layerscale` (`s1, s2`), `d24_mlp_only_taper` (`s0`), `d24_gamma_w_rev_g` (`s0`), `d24_rev_w_gamma_g` (`s0`)
2. **Tier 2 — `L=64` ImageNet-1K depth scaling (`s0` only, 6 arms, auto-checkpointed on <=60 GB GPUs):**
   - `d64_gamma_cap`, `d64_skip375_varwidth_iso160` (160 ep), `d64_uniform`, `d64_unit_uniform`, `d64_skip375_iso160` (160 ep), `d64_layerscale`
3. **Tier 3 — Remaining `L=36` core 4 arms (`n=3`, 8 runs):**
   - `s1` & `s2` for `d36_unit_uniform`, `d36_uniform`, `d36_gamma_cap`, `d36_skip375_iso160`
4. **Tier 4 — Remaining `L=12` essentials (3 runs):**
   - `layerscale` (`s0`), `unit_depth9_iso133` (`s1, s2`)
5. **Tier 5 — 300-epoch DeiT-S + ViT-B/16 (`86.6M`) (`s0`, 7 runs):**
   - `ep300_unit_uniform`, `ep300_gamma_cap`, `ep300_skip25_iso400`, `ep300_skip25_varwidth_iso400`
   - `vitb_unit_uniform`, `vitb_skip25_iso133`, `vitb_skip25_varwidth_iso133`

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

# Package lightweight results (histories + complete.json + gate Hessians + OOD eval) to send back
tar -czf in1k_results_$(date +%Y%m%d).tar.gz runs/*/history.json runs/*/complete.json runs/*/diag_history.json runs/*/hessian_*.json runs/*/hessian_*.npz results/ood_and_generalization_eval.json 2>/dev/null || tar -czf in1k_results_$(date +%Y%m%d).tar.gz runs/*/history.json runs/*/complete.json
```

## Post-Hoc Official Val, OOD (V2/A/R), Corruptions, & Transfer Eval (~2-3 min/ckpt on 1 GPU)

```bash
# 1. Once on the login node (downloads CIFAR-100, Pets, Flowers-102, IN-V2/A/R caches so GPU nodes do zero downloads):
/sw/rh9.4/user/python/conda-env/pytorch-2.12.1-cu130/bin/python eval_ood_and_generalization.py --download-only --cache-dir ood_eval_cache

# 2. Submit 1-GPU eval over every completed checkpoint in runs/ (incremental: skips already-evaluated runs):
sbatch --account=<YOUR-ACCOUNT> --export=ALL,DATA_DIR=/path/to/your/imagenet_fast eval_ood_delta.sbatch
```
