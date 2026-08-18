"""FID between a reference image folder and a generated image folder.

Run in the `mobileo` env (it has torchmetrics); the MiniCPM training env `mobileov2`
does not. Prints a single `FID = <value>` line so callers can parse it.

The reference side is expensive and never changes, so its accumulated Inception
statistics are cached with --ref-cache and reused. Caching torchmetrics' own
accumulator state (rather than a re-implementation) keeps every number produced here
identical to a plain folder-vs-folder run.

Usage:
    python eval/fid.py <ref_dir> <gen_dir> [n_gen] [--ref-cache PATH] [--ref-n N]
"""
import argparse
import glob
import os

import numpy as np
import torch
from PIL import Image
from torchmetrics.image.fid import FrechetInceptionDistance

ap = argparse.ArgumentParser()
ap.add_argument("ref_dir")
ap.add_argument("gen_dir")
ap.add_argument("n_gen", nargs="?", type=int, default=None,
                help="limit on generated images (default: all)")
ap.add_argument("--ref-cache", default=None,
                help="path to cache the reference Inception statistics")
ap.add_argument("--ref-n", type=int, default=None,
                help="limit on reference images (default: all)")
a = ap.parse_args()

dev = "cuda:0" if torch.cuda.is_available() else "cpu"
fid = FrechetInceptionDistance(feature=2048, normalize=False).to(dev)

# the three tensors torchmetrics accumulates for one side of the distance
REAL_KEYS = ("real_features_sum", "real_features_cov_sum", "real_features_num_samples")


def load(d, limit=None):
    fs = sorted(glob.glob(os.path.join(d, "*.png")) + glob.glob(os.path.join(d, "*.jpg")))
    return fs[:limit] if limit else fs


def feed(files, real):
    B = 50
    for i in range(0, len(files), B):
        batch = []
        for f in files[i:i + B]:
            im = Image.open(f).convert("RGB").resize((299, 299), Image.BICUBIC)
            batch.append(torch.from_numpy(np.array(im)).permute(2, 0, 1))
        fid.update(torch.stack(batch).to(dev, torch.uint8), real=real)


# ---- reference side: load from cache, else compute and cache -------------------
if a.ref_cache and os.path.exists(a.ref_cache):
    st = torch.load(a.ref_cache, map_location=dev)
    for k in REAL_KEYS:
        setattr(fid, k, st[k].to(dev))
    n_ref = int(st["real_features_num_samples"].item())
    print(f"ref stats from cache: {n_ref} images ({a.ref_cache})")
else:
    rf = load(a.ref_dir, a.ref_n)
    feed(rf, True)
    n_ref = len(rf)
    print(f"ref computed: {n_ref} images")
    if a.ref_cache:
        os.makedirs(os.path.dirname(a.ref_cache) or ".", exist_ok=True)
        torch.save({k: getattr(fid, k).cpu() for k in REAL_KEYS}, a.ref_cache)
        print(f"cached ref stats -> {a.ref_cache}")

# ---- generated side ------------------------------------------------------------
gf = load(a.gen_dir, a.n_gen)
feed(gf, False)
print(f"ref={n_ref} gen={len(gf)}")
print(f"FID = {fid.compute().item():.3f}")
