"""GenEval image generation for the MiniCPM-V-4.6 Mobile-O checkpoint.

Mirrors eval/geneval/generate.py (same output layout: <outdir>/<index>/samples/*.png plus
metadata.jsonl) but loads the MiniCPM SFT model and overlays the trained dit/connector
weights, the way the FID generator does.

Run in the `mobileov2` env (transformers 5.x for MiniCPM).
"""
import argparse
import json
import os
import types

import torch

import sys
sys.path.insert(0, "/data/fast0/users/ahmed_heakl/Mobile-O")

from safetensors.torch import load_file
from transformers import AutoProcessor

from mobileo.model import mobileoMiniSFTForCausalLM
from mobileo.train.sample_callback import sample_images

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--base", default="checkpoints/MiniCPM-V-4.6")
ap.add_argument("--outdir", default="eval/geneval/gen_images")
ap.add_argument("--prompts", default="eval/geneval/geneval_prompt.jsonl")
ap.add_argument("--n_samples", type=int, default=4)
ap.add_argument("--steps", type=int, default=20)
ap.add_argument("--cfg", type=float, default=1.0)
ap.add_argument("--shift", type=float, default=3.0)
ap.add_argument("--vlm_layers", type=int, default=1)
ap.add_argument("--index", type=int, default=0)
ap.add_argument("--n_chunks", type=int, default=1)
a = ap.parse_args()

torch.set_grad_enabled(False)

model = mobileoMiniSFTForCausalLM.from_pretrained(a.base, torch_dtype=torch.bfloat16)
model.get_model().initialize_vision_modules(model_args=types.SimpleNamespace(
    diffusion_name_or_path="Efficient-Large-Model/Sana_600M_512px_diffusers",
    vlm_num_layers=a.vlm_layers, is_train=True, freeze_dit=False))

sd = {}
for f in sorted(os.listdir(a.ckpt)):
    if f.endswith(".safetensors"):
        sd.update(load_file(os.path.join(a.ckpt, f)))
tgt = {k: v for k, v in sd.items() if ".dit." in k or "diffusion_connector" in k}
assert tgt, f"no dit/connector weights in {a.ckpt}"
model.load_state_dict(tgt, strict=False)
print(f"overlaid {len(tgt)} trained tensors from {a.ckpt}", flush=True)

model = model.to("cuda", torch.bfloat16).eval()
tok = AutoProcessor.from_pretrained(a.base).tokenizer

metadatas = [json.loads(l) for l in open(a.prompts) if l.strip()]
metadatas = metadatas[a.index::a.n_chunks]
print(f"chunk {a.index}/{a.n_chunks}: {len(metadatas)} prompts", flush=True)

for i, meta in enumerate(metadatas):
    outpath = os.path.join(a.outdir, f"{meta['index']}")
    sample_path = os.path.join(outpath, "samples")
    os.makedirs(sample_path, exist_ok=True)
    with open(os.path.join(outpath, "metadata.jsonl"), "w") as fp:
        json.dump(meta, fp)

    if len(os.listdir(sample_path)) >= a.n_samples:
        continue

    # one batch of n_samples for this prompt, matching generate.py's 4 samples per prompt
    imgs = sample_images(model, tok, [meta["prompt"]] * a.n_samples,
                         a.steps, a.cfg, a.shift)
    for k, im in enumerate(imgs):
        im.save(os.path.join(sample_path, f"{k:05}.png"))
    if i % 20 == 0:
        print(f"  {i}/{len(metadatas)}", flush=True)

print("Done.")
