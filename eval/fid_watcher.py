"""Watch a training run's checkpoints and score full FID on a spare GPU.

Generating 2048 images costs ~8 min. Doing that inside the training loop would burn
~30% of training time, so this runs as a separate process on an idle GPU instead:
it waits for each new checkpoint-N, generates the fixed prompt set, computes FID
against cached reference statistics, and appends {"step": N, "fid": x} to a JSONL.

The training process tails that JSONL and pushes the values to wandb, so the wandb
curve shows the same full-size FID reported in RESULTS-minicpm.md at zero training cost.

Generation runs in the `mobileov2` env (needs transformers 5.x for MiniCPM); FID runs
in the `mobileo` env (needs torchmetrics). Hence the two --*-python flags.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import time

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt-dir", required=True, help="training output_dir holding checkpoint-*")
ap.add_argument("--out-jsonl", required=True, help="where to append {step, fid} records")
ap.add_argument("--ref-dir", default="/data/fast4/hf_cache/mjhq30k/imgs")
ap.add_argument("--prompts", default="/data/fast4/hf_cache/mjhq30k/prompts.jsonl")
ap.add_argument("--work-dir", default="/data/fast4/hf_cache/mjhq30k/_watch")
ap.add_argument("--gen-script", default=None, help="path to gen_minicpm.py")
ap.add_argument("--fid-script", default="eval/fid30k.py")
ap.add_argument("--metric", default="fid_mjhq30k", help="wandb metric name")
ap.add_argument("--n", type=int, default=30000)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--steps", type=int, default=20)
ap.add_argument("--cfg", type=float, default=1.5)
ap.add_argument("--gpu", default="2")
ap.add_argument("--gen-python", default="/data/fast4/conda/envs/mobileov2/bin/python")
ap.add_argument("--fid-python", default="/data/fast4/conda/envs/mobileo/bin/python")
ap.add_argument("--poll", type=int, default=60)
ap.add_argument("--keep-images", action="store_true")
a = ap.parse_args()

os.makedirs(os.path.dirname(a.out_jsonl) or ".", exist_ok=True)
os.makedirs(a.work_dir, exist_ok=True)
env = dict(os.environ, CUDA_VISIBLE_DEVICES=a.gpu)


def done_steps():
    if not os.path.exists(a.out_jsonl):
        return set()
    out = set()
    with open(a.out_jsonl) as f:
        for line in f:
            try:
                out.add(int(json.loads(line)["step"]))
            except Exception:
                pass
    return out


def checkpoints():
    if not os.path.isdir(a.ckpt_dir):
        return []
    out = []
    for d in os.listdir(a.ckpt_dir):
        m = re.fullmatch(r"checkpoint-(\d+)", d)
        if m and os.path.exists(os.path.join(a.ckpt_dir, d, "model.safetensors")):
            out.append((int(m.group(1)), os.path.join(a.ckpt_dir, d)))
    return sorted(out)


def score(step, path):
    outdir = os.path.join(a.work_dir, f"step{step}")
    shutil.rmtree(outdir, ignore_errors=True)
    os.makedirs(outdir, exist_ok=True)
    try:
        g = subprocess.run(
            [a.gen_python, a.gen_script, "--ckpt", path, "--prompts", a.prompts,
             "--outdir", outdir, "--n", str(a.n), "--bs", str(a.bs),
             "--steps", str(a.steps), "--cfg", str(a.cfg)],
            env=env, capture_output=True, text=True, timeout=7200)
        n_made = len(os.listdir(outdir))
        if n_made < a.n:
            print(f"[watcher] step {step}: only {n_made}/{a.n} images generated\n"
                  f"{g.stdout[-800:]}\n{g.stderr[-800:]}", flush=True)
            if n_made == 0:
                return None

        cmd = [a.fid_python, a.fid_script, "compare", a.ref_dir, outdir]
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=14400)
        m = re.search(r"FID = ([0-9.]+)", r.stdout)
        if not m:
            print(f"[watcher] step {step}: FID parse failed\n"
                  f"{r.stdout[-800:]}\n{r.stderr[-800:]}", flush=True)
            return None
        return float(m.group(1))
    finally:
        if not a.keep_images:
            shutil.rmtree(outdir, ignore_errors=True)


print(f"[watcher] watching {a.ckpt_dir} on GPU {a.gpu}, n={a.n} -> {a.out_jsonl}", flush=True)
while True:
    todo = [(s, p) for s, p in checkpoints() if s not in done_steps()]
    if not todo:
        time.sleep(a.poll)
        continue
    step, path = todo[-1]          # newest first; older ones get picked up if time allows
    t0 = time.time()
    val = score(step, path)
    rec = {"step": step, "fid": val, "n": a.n, "metric": a.metric}
    with open(a.out_jsonl, "a") as f:
        f.write(json.dumps(rec) + "\n")
    if val is not None:
        print(f"[watcher] step {step}: {a.metric}({a.n}) = {val:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
