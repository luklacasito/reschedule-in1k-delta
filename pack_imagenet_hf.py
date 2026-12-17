"""Pack ImageNet-1K directly from HuggingFace (ILSVRC/imagenet-1k) into flat NVMe binary shards.

Produces the EXACT same format & 50k holdout split (seed 20260925) as pack_nvme.py:
  DST/train.bin, DST/train_index.npz, DST/val.bin, DST/val_index.npz, DST/READY.json

Usage:
  HF_TOKEN=hf_... python3 pack_imagenet_hf.py --dst /path/to/imagenet_fast
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import time

import numpy as np


def _to_jpeg_bytes(img_obj) -> bytes:
    if isinstance(img_obj, dict) and img_obj.get("bytes"):
        return img_obj["bytes"]
    if isinstance(img_obj, (bytes, bytearray)):
        return bytes(img_obj)
    buf = io.BytesIO()
    img_obj.convert("RGB").save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def pack_hf_split(split_name: str, bin_path: Path, idx_path: Path, make_val_holdout: bool):
    from datasets import Image, load_dataset

    t0 = time.time()
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or True
    ds = load_dataset("ILSVRC/imagenet-1k", split=split_name, token=token)
    # Keep raw JPEG bytes without decoding/re-encoding!
    ds = ds.cast_column("image", Image(decode=False))
    n = len(ds)
    print(f"[pack-hf] {split_name}: {n} images loaded (took {time.time()-t0:.1f}s)", flush=True)

    offsets = np.zeros(n + 1, dtype=np.int64)
    labels = np.empty(n, dtype=np.int16)
    groups = [[] for _ in range(1000)]
    digest = hashlib.sha256()

    tmp_bin = bin_path.with_suffix(".bin.tmp")
    pos = 0
    with open(tmp_bin, "wb", buffering=16 * 1024 * 1024) as out_f:
        for i, row in enumerate(ds):
            cid = int(row["label"])
            raw = _to_jpeg_bytes(row["image"])
            out_f.write(raw)
            pos += len(raw)
            offsets[i + 1] = pos
            labels[i] = cid
            groups[cid].append(i)
            fname = row["image"].get("path") or f"{cid:04d}_{i:07d}.JPEG"
            digest.update((f"{cid:04d}/{fname}\n").encode())
            if (i + 1) % 200000 == 0 or i + 1 == n:
                print(f"[pack-hf] {split_name}: {i+1}/{n} ({pos/1e9:.2f} GB, {time.time()-t0:.1f}s)", flush=True)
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
    p.add_argument("--dst", type=Path, required=True)
    args = p.parse_args()
    args.dst.mkdir(parents=True, exist_ok=True)

    ready = args.dst / "READY.json"
    if ready.exists():
        print(f"[pack-hf] Already ready: {ready.read_text()}")
        return

    val_info = pack_hf_split("validation", args.dst / "val.bin", args.dst / "val_index.npz", make_val_holdout=False)
    train_info = pack_hf_split("train", args.dst / "train.bin", args.dst / "train_index.npz", make_val_holdout=True)
    meta = {"train": train_info, "val": val_info, "split_seed": 20260925, "source": "hf:ILSVRC/imagenet-1k"}
    ready.write_text(json.dumps(meta, indent=2))
    print("[pack-hf] READY:", json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
