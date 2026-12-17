"""Pack staged ImageNet-1K ImageFolder into flat NVMe binary shards for zero-metadata-overhead I/O.

Writes:
  OUT_DIR/train.bin        (concatenated raw JPEG bytes, 1,281,167 images)
  OUT_DIR/train_index.npz  (offsets int64[N+1], labels int16[N], val_indices int64[50000], names_sha256)
  OUT_DIR/val.bin          (concatenated raw JPEG bytes, 50,000 official test images)
  OUT_DIR/val_index.npz    (offsets int64[M+1], labels int16[M], names_sha256)
  OUT_DIR/READY.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np


def pack_split(src_split: Path, bin_path: Path, idx_path: Path, make_val_holdout: bool = False):
    t0 = time.time()
    class_dirs = sorted(p for p in src_split.iterdir() if p.is_dir())
    assert len(class_dirs) == 1000, f"Expected 1000 classes in {src_split}, found {len(class_dirs)}"

    samples = []
    groups = [[] for _ in range(1000)]
    digest = hashlib.sha256()
    for cid, cdir in enumerate(class_dirs):
        files = sorted(p for p in cdir.iterdir() if p.is_file())
        for f in files:
            idx = len(samples)
            samples.append((f, cid))
            groups[cid].append(idx)
            digest.update((f"{cdir.name}/{f.name}\n").encode())

    n = len(samples)
    print(f"[pack] {src_split.name}: {n} files across 1000 classes (listing took {time.time()-t0:.1f}s)", flush=True)

    offsets = np.zeros(n + 1, dtype=np.int64)
    labels = np.empty(n, dtype=np.int16)
    tmp_bin = bin_path.with_suffix(".bin.tmp")
    pos = 0
    with open(tmp_bin, "wb", buffering=16 * 1024 * 1024) as out_f:
        for i, (fpath, cid) in enumerate(samples):
            raw = fpath.read_bytes()
            out_f.write(raw)
            pos += len(raw)
            offsets[i + 1] = pos
            labels[i] = cid
            if (i + 1) % 200000 == 0 or i + 1 == n:
                gb = pos / 1e9
                dt = time.time() - t0
                print(f"[pack] {src_split.name}: {i+1}/{n} ({gb:.2f} GB, {dt:.1f}s)", flush=True)
    tmp_bin.replace(bin_path)

    payload = {
        "starts": offsets[:-1],
        "lengths": np.diff(offsets),
        "offsets": offsets,
        "labels": labels,
        "names_sha256": np.array(digest.hexdigest()),
    }
    if make_val_holdout:
        assert n == 1281167, f"Expected 1,281,167 ILSVRC2012 train images, got {n}"
        rng = np.random.default_rng(20260925)
        held = np.sort(np.concatenate([rng.choice(g, size=50, replace=False) for g in groups])).astype(np.int64)
        assert len(held) == 50000
        payload["val_indices"] = held

    tmp_idx = idx_path.with_suffix(".tmp.npz")
    np.savez(tmp_idx, **payload)
    tmp_idx.replace(idx_path)
    return {"count": n, "bytes": int(pos), "names_sha256": digest.hexdigest(), "sec": round(time.time() - t0, 1)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, default=Path("/work/hdd/bjue/lfernandezsarmiento/imagenet"))
    p.add_argument("--dst", type=Path, default=Path("/work/nvme/bjue/lfernandezsarmiento/imagenet_fast"))
    args = p.parse_args()
    args.dst.mkdir(parents=True, exist_ok=True)

    ready = args.dst / "READY.json"
    if ready.exists():
        print(f"[pack] Already ready: {ready.read_text()}")
        return

    val_info = pack_split(args.src / "val", args.dst / "val.bin", args.dst / "val_index.npz", make_val_holdout=False)
    train_info = pack_split(args.src / "train", args.dst / "train.bin", args.dst / "train_index.npz", make_val_holdout=True)
    meta = {"train": train_info, "val": val_info, "split_seed": 20260925}
    ready.write_text(json.dumps(meta, indent=2))
    print("[pack] READY:", json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
