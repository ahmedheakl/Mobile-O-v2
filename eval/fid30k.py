"""30k-scale FID with cached Inception features. Run in the `mobileo` env.

The earlier 2048-image protocol was not usable: real-vs-real on it scored 26.8 when the
true answer is 0, so more than half of any reported number was estimator bias. Bias falls
as ~c/n, so the fix is sample count. This caches features per folder so the expensive part
is paid once per image set.

Modes:
  split  <dir>          FID between two disjoint halves of one folder (true value = 0)
  compare <ref> <gen>   FID between two folders

Feature caches are .npy files keyed by the folder path, stored next to --cache-dir.
"""
import argparse
import glob
import hashlib
import os
import random

import numpy as np
import torch
from PIL import Image
from scipy import linalg

Image.MAX_IMAGE_PIXELS = None
EXT = ("png", "jpg", "jpeg", "webp")

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["split", "compare"])
ap.add_argument("dir1")
ap.add_argument("dir2", nargs="?", default=None)
ap.add_argument("--n", type=int, default=None, help="images per side")
ap.add_argument("--cache-dir", default="/data/fast4/hf_cache/mobileo_fid/feat_cache")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

dev = "cuda:0" if torch.cuda.is_available() else "cpu"
os.makedirs(a.cache_dir, exist_ok=True)


def listing(d):
    out = []
    for e in EXT:
        out += glob.glob(os.path.join(d, f"**/*.{e}"), recursive=True)
    return sorted(out)


_model = None


def inception():
    global _model
    if _model is None:
        from torchmetrics.image.fid import FrechetInceptionDistance
        _model = FrechetInceptionDistance(feature=2048, normalize=False).to(dev).inception
        _model.eval()
    return _model


@torch.no_grad()
def features(d):
    fs = listing(d)
    # Key on content, not just path+count: sweeps reuse the same output dir names with the
    # same file count, so a path+count key silently returns a previous run's features.
    newest = max((os.path.getmtime(f) for f in fs), default=0.0)
    total = sum(os.path.getsize(f) for f in fs)
    key = hashlib.md5(
        (os.path.abspath(d) + f"|{len(fs)}|{newest:.0f}|{total}").encode()).hexdigest()[:16]
    cache = os.path.join(a.cache_dir, f"{key}.npy")
    if os.path.exists(cache):
        F = np.load(cache)
        print(f"  {d}: {F.shape[0]} feats (cached)", flush=True)
        return F
    m = inception()
    out = []
    B = 64
    for i in range(0, len(fs), B):
        batch = []
        for f in fs[i:i + B]:
            try:
                im = Image.open(f).convert("RGB").resize((299, 299), Image.BICUBIC)
            except Exception:
                continue
            batch.append(torch.from_numpy(np.array(im)).permute(2, 0, 1))
        if not batch:
            continue
        out.append(m(torch.stack(batch).to(dev, torch.uint8)).cpu())
        if i % (B * 100) == 0:
            print(f"    {i}/{len(fs)}", flush=True)
    F = torch.cat(out).double().numpy()
    np.save(cache, F)
    print(f"  {d}: {F.shape[0]} feats (computed -> {cache})", flush=True)
    return F


def frechet(f1, f2):
    mu1, mu2 = f1.mean(0), f2.mean(0)
    s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    diff = mu1 - mu2
    cm, _ = linalg.sqrtm(s1.dot(s2), disp=False)
    if np.iscomplexobj(cm):
        cm = cm.real
    return float(diff.dot(diff) + np.trace(s1) + np.trace(s2) - 2 * np.trace(cm))


if a.mode == "split":
    F = features(a.dir1)
    idx = list(range(F.shape[0]))
    random.Random(a.seed).shuffle(idx)
    half = a.n or len(idx) // 2
    half = min(half, len(idx) // 2)
    print(f"split: {half} vs {half} (true FID = 0)")
    print(f"FID = {frechet(F[idx[:half]], F[idx[half:2 * half]]):.3f}")
else:
    F1, F2 = features(a.dir1), features(a.dir2)
    if a.n:
        i1 = list(range(F1.shape[0])); random.Random(a.seed).shuffle(i1)
        i2 = list(range(F2.shape[0])); random.Random(a.seed).shuffle(i2)
        F1, F2 = F1[i1[:a.n]], F2[i2[:a.n]]
    print(f"compare: ref={F1.shape[0]} gen={F2.shape[0]}")
    print(f"FID = {frechet(F1, F2):.3f}")
