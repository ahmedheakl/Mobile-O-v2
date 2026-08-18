"""Standard FID via clean-fid (the community reference implementation).

Run in the `metrics` env, which has clean-fid installed.

Two modes:
  compare : FID between two image folders
  split   : FID between two disjoint halves of ONE folder. The true value is 0, so
            whatever it reports is the estimator's bias floor at that sample count.
            Use it to confirm a protocol has enough samples to be meaningful.

Why this exists: an earlier ad-hoc FID at 2048 generated images reported ~47 for a model,
but real-vs-real on the same protocol scored 26.8 -- more than half the number was pure
small-sample bias. At 30k images that floor drops to roughly zero, which is why the
standard protocols all use ~30k.
"""
import argparse
import glob
import os
import random
import shutil
import sys
import tempfile

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["compare", "split"])
ap.add_argument("dir1")
ap.add_argument("dir2", nargs="?", default=None)
ap.add_argument("--n", type=int, default=None, help="images per side (default: all)")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

from cleanfid import fid as cfid

EXT = ("png", "jpg", "jpeg", "webp")


def listing(d):
    out = []
    for e in EXT:
        out += glob.glob(os.path.join(d, f"**/*.{e}"), recursive=True)
    return sorted(out)


def link_subset(files, dst):
    os.makedirs(dst, exist_ok=True)
    for i, f in enumerate(files):
        os.symlink(os.path.abspath(f), os.path.join(dst, f"{i:07d}{os.path.splitext(f)[1]}"))
    return dst


tmp = tempfile.mkdtemp(prefix="fidstd_")
try:
    if a.mode == "split":
        fs = listing(a.dir1)
        random.Random(a.seed).shuffle(fs)
        half = (a.n or len(fs) // 2)
        if 2 * half > len(fs):
            half = len(fs) // 2
        d1 = link_subset(fs[:half], os.path.join(tmp, "a"))
        d2 = link_subset(fs[half:2 * half], os.path.join(tmp, "b"))
        print(f"split of {a.dir1}: {half} vs {half} (true FID = 0)", flush=True)
    else:
        f1, f2 = listing(a.dir1), listing(a.dir2)
        if a.n:
            random.Random(a.seed).shuffle(f1)
            random.Random(a.seed).shuffle(f2)
            f1, f2 = f1[:a.n], f2[:a.n]
        d1 = link_subset(f1, os.path.join(tmp, "a"))
        d2 = link_subset(f2, os.path.join(tmp, "b"))
        print(f"compare: {len(f1)} vs {len(f2)}", flush=True)

    score = cfid.compute_fid(d1, d2, mode="clean", num_workers=8, batch_size=64)
    print(f"FID = {score:.3f}")
finally:
    shutil.rmtree(tmp, ignore_errors=True)
