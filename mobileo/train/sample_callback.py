"""Log generated image samples to wandb during training.

The diffusion loss alone hides quality collapse, so every run pushes real samples
to wandb on a fixed prompt set at a regular step interval.
"""

import copy
import os

import torch
from transformers import TrainerCallback

GENERATION_SYSTEM_PROMPT = (
    "Describe the image by detailing the color, quantity, text, shape, size, texture, "
    "spatial relationships of the objects and background: "
)

DEFAULT_PROMPTS = [
    "a red apple sitting on a wooden table",
    "a photo of a golden retriever puppy running on grass",
    "a blue coffee mug next to an open book",
    "a city street at night with neon signs reflecting on wet pavement",
]


def _build_ids(tokenizer, prompt, max_len=256):
    text = (
        f"<|im_start|>system\n{GENERATION_SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\nPlease generate image based on the following caption: {prompt}"
        f"<|im_end|>\n<|im_start|>assistant\n<|im_end|>\n"
    )
    return tokenizer.encode(text, add_special_tokens=False)[:max_len]


@torch.no_grad()
def sample_images(model, tokenizer, prompts, num_steps=20, guidance_scale=1.5, shift=None):
    """Mirrors mobileo_inference.mobileoForInferenceLM.sample_images, the path
    eval/geneval/generate.py uses. Two details matter and are easy to get wrong:

    1. The CFG null branch is built by zeroing the LLM hidden states *before* the
       connector, so the null embedding still passes through the connector's LayerNorm
       and lands inside its output distribution. Zeroing the connector *output* instead
       feeds literal zeros into cross-attention, which is far out of distribution and
       inflates the latents until the VAE saturates to solid black.
    2. guidance_scale is 1.5, not 4.5.
    """
    from diffusers.pipelines.pipeline_utils import numpy_to_pil
    from diffusers.utils.torch_utils import randn_tensor

    inner = model.get_model()
    device = next(inner.dit.parameters()).device

    ids = [torch.tensor(_build_ids(tokenizer, p)) for p in prompts]
    input_ids = torch.nn.utils.rnn.pad_sequence(
        ids, batch_first=True, padding_value=tokenizer.pad_token_id).to(device)
    attn = input_ids.ne(tokenizer.pad_token_id)

    out = inner.language_model(
        inputs_embeds=inner.get_input_embeddings()(input_ids),
        attention_mask=attn,
        output_hidden_states=True,
    )
    hidden = out.hidden_states
    cond_attn = attn
    if guidance_scale != 1.0:
        hidden = tuple(torch.cat([torch.zeros_like(h), h], dim=0) for h in hidden)
        cond_attn = torch.cat([attn, attn], dim=0)
    encoder_hidden_states = inner.diffusion_connector(hidden, attention_mask=cond_attn).float()

    dit, vae = inner.dit, inner.vae
    # private scheduler copy: set_timesteps() mutates timesteps/sigmas in place, and the
    # training forward reads inner.noise_scheduler.timesteps for its 1000-step schedule.
    sched = copy.deepcopy(inner.noise_scheduler)
    latents = randn_tensor(
        shape=(len(prompts), dit.config.in_channels,
               dit.config.sample_size, dit.config.sample_size),
        generator=torch.Generator(device="cpu").manual_seed(0),
        device=torch.device("cpu"), dtype=torch.float32,
    ).to(device)

    # SANA's released scheduler config carries flow_shift=3.0, but FlowMatchEuler reads
    # `shift` (1.0 here) and ignores it, so we sample on a schedule the pretrained DiT was
    # never tuned for. Allow overriding it.
    # NB: must be set_shift(), not register_to_config(shift=...). set_timesteps() reads
    # `self.shift` (a property backed by _shift), so updating only the config silently
    # leaves the sigma schedule unchanged and the sweep becomes a no-op.
    if shift is not None:
        sched.set_shift(float(shift))
    sched.set_timesteps(num_steps)
    for t in sched.timesteps:
        inp = torch.cat([latents] * 2) if guidance_scale != 1.0 else latents
        if hasattr(sched, "scale_model_input"):
            inp = sched.scale_model_input(inp, t)
        pred = dit(
            hidden_states=inp.to(dit.dtype),
            encoder_hidden_states=encoder_hidden_states.to(dit.dtype),
            timestep=t.unsqueeze(0).expand(inp.shape[0]).to(device),
            encoder_attention_mask=None,
        ).sample.float()
        if guidance_scale != 1.0:
            uncond, text = pred.chunk(2)
            pred = uncond + guidance_scale * (text - uncond)
        latents = sched.step(pred, t, latents).prev_sample

    lat = latents / vae.config.scaling_factor
    if getattr(vae.config, "shift_factor", None) is not None:
        lat = lat + vae.config.shift_factor
    samples = vae.decode(lat.to(vae.dtype)).sample
    samples = (samples / 2 + 0.5).clamp(0, 1)
    return numpy_to_pil(samples.cpu().permute(0, 2, 3, 1).float().numpy())


class WandbImageSampleCallback(TrainerCallback):
    """Push generated samples to wandb every `every` steps (rank 0 only)."""

    def __init__(self, tokenizer, prompts=None, every=500, num_steps=20, guidance_scale=1.5):
        self.tokenizer = tokenizer
        self.prompts = prompts or DEFAULT_PROMPTS
        self.every = every
        self.num_steps = num_steps
        self.guidance_scale = guidance_scale

    def _log(self, model, step):
        import wandb

        if wandb.run is None:
            return
        inner = getattr(model, "module", model)
        was_training = inner.training
        inner.eval()
        torch.cuda.empty_cache()  # sampling runs alongside a near-full training allocation
        try:
            imgs = sample_images(inner, self.tokenizer, self.prompts,
                                 self.num_steps, self.guidance_scale)
            wandb.log(
                {"samples": [wandb.Image(im, caption=p)
                             for im, p in zip(imgs, self.prompts)]},
                step=step,
            )
            print(f"[samples] logged {len(imgs)} images to wandb at step {step}", flush=True)
        except Exception as e:  # never let sampling kill a training run
            print(f"[samples] FAILED at step {step}: {type(e).__name__}: {e}", flush=True)
        finally:
            torch.cuda.empty_cache()
            if was_training:
                inner.train()

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        if state.is_world_process_zero and model is not None:
            self._log(model, state.global_step)

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if not state.is_world_process_zero or model is None:
            return
        if state.global_step > 0 and state.global_step % self.every == 0:
            self._log(model, state.global_step)


class WandbFIDCallback(TrainerCallback):
    """Publish full-size FID to wandb without spending any training time on it.

    A full 2048-image FID costs ~8 min of generation. Computing that inside the training
    loop every 500 steps would burn ~30% of the run, and shrinking it to a few hundred
    images makes the number meaningless (FID is strongly biased at small n: the same
    images score 109 at n=512 and 54 at n=2048).

    So the work happens in `eval/fid_watcher.py` on a spare GPU, which appends
    {"step": N, "fid": x} to a JSONL. This callback only tails that file and forwards
    new values to wandb, which costs nothing.
    """

    def __init__(self, jsonl_path, poll_every=50):
        self.jsonl_path = jsonl_path
        self.poll_every = poll_every
        self._seen = set()

    def _publish(self):
        import json

        import wandb

        if wandb.run is None or not os.path.exists(self.jsonl_path):
            return
        try:
            with open(self.jsonl_path) as f:
                lines = f.readlines()
        except OSError:
            return
        for line in lines:
            try:
                r = json.loads(line)
            except Exception:
                continue
            step, val = r.get("step"), r.get("fid")
            if step is None or step in self._seen:
                continue
            self._seen.add(step)
            if val is None:
                continue
            # the watcher names the metric, so switching benchmark/protocol starts a new
            # wandb series instead of silently continuing an incomparable one
            metric = r.get("metric", "fid")
            wandb.log({metric: val, f"{metric}_n": r.get("n", 0)}, step=int(step))
            print(f"[fid] published step {step}: {metric} = {val:.3f} "
                  f"(n={r.get('n')})", flush=True)

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if not state.is_world_process_zero:
            return
        if state.global_step > 0 and state.global_step % self.poll_every == 0:
            self._publish()

    def on_train_end(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            self._publish()


# --------------------------------------------------------------------------------------
# In-loop GenEval / DPG-Bench evaluation.
#
# No watcher process and no spare GPU: every rank trains, and when the eval step comes
# round every rank generates its own shard of the prompt set from the weights already in
# memory (so nothing is reloaded from disk), then rank 0 drives the two official scorers
# across all GPUs while the other ranks wait on a barrier.
#
# The scorers cannot be imported here -- GenEval needs mmdet 2.11 and DPG needs
# modelscope + transformers 4.44, neither of which can coexist with the training env --
# so they are run as subprocesses against their own interpreters.
#
# Because ranks sit at a barrier for the whole scoring pass (~20 min), the run needs
# --ddp_timeout well above the 1800 s default or NCCL will abort the job mid-eval.
# --------------------------------------------------------------------------------------

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GENEVAL_PROMPTS = os.path.join(ROOT, "eval/geneval/geneval_prompt.jsonl")
DPG_PROMPT_DIR = os.path.join(ROOT, "eval/dpg_bench/prompts")
DPG_CSV = os.path.join(ROOT, "eval/dpg_bench/dpg_bench.csv")
DETECTOR = os.path.join(ROOT, "eval/geneval/OBJECT_DETECTOR_MODEL_FOLDER")


def _dist():
    import torch.distributed as dist
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size(), dist
    return 0, 1, None


@torch.no_grad()
def _gen_geneval_shard(model, tok, outdir, rank, world, n_steps, cfg, shift, n=4):
    """This rank's slice of the 553 GenEval prompts, in the layout evaluate_images.py wants."""
    import json
    metas = [json.loads(l) for l in open(GENEVAL_PROMPTS) if l.strip()]
    assert len(metas) == 553, f"expected 553 GenEval prompts, found {len(metas)}"
    mine = metas[rank::world]
    for meta in mine:
        d = os.path.join(outdir, str(meta["index"]))
        sp = os.path.join(d, "samples")
        os.makedirs(sp, exist_ok=True)
        with open(os.path.join(d, "metadata.jsonl"), "w") as f:
            json.dump(meta, f)
        for k, im in enumerate(sample_images(model, tok, [meta["prompt"]] * n,
                                             n_steps, cfg, shift)):
            im.save(os.path.join(sp, f"{k:05}.png"))
    return len(mine)


@torch.no_grad()
def _gen_dpg_shard(model, tok, outdir, rank, world, n_steps, cfg, shift, res):
    """This rank's slice of the 1065 DPG prompts, 4 images gridded 2x2 per the ELLA README.

    Tile order must match crop_tuples_list in compute_dpg_bench.py: (0,0) (res,0) / (0,res).
    """
    from PIL import Image
    names = sorted(f for f in os.listdir(DPG_PROMPT_DIR) if f.endswith(".txt"))
    assert len(names) == 1065, f"expected 1065 DPG prompts, found {len(names)}"
    os.makedirs(outdir, exist_ok=True)
    mine = names[rank::world]
    for name in mine:
        prompt = open(os.path.join(DPG_PROMPT_DIR, name)).read().strip()
        assert prompt, f"empty DPG prompt file {name}"
        imgs = sample_images(model, tok, [prompt] * 4, n_steps, cfg, shift)
        assert len(imgs) == 4, f"got {len(imgs)} images, expected 4"
        grid = Image.new("RGB", (2 * res, 2 * res))
        for k, im in enumerate(imgs):
            if im.size != (res, res):
                im = im.resize((res, res), Image.BICUBIC)
            grid.paste(im, ((k % 2) * res, (k // 2) * res))
        grid.save(os.path.join(outdir, f"{name[:-4]}.png"))
    return len(mine)


def _clean_env():
    """Environment for a scorer subprocess, with torchrun's rendezvous variables stripped.

    rank 0 inherits RANK/WORLD_SIZE/MASTER_ADDR/MASTER_PORT/TORCHELASTIC_* from torchrun.
    `accelerate launch` reads exactly those, so without this the DPG scorer would try to
    join the *training* process group instead of forming its own and hang.
    """
    drop = ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "GROUP_RANK",
            "GROUP_WORLD_SIZE", "ROLE_RANK", "ROLE_NAME", "ROLE_WORLD_SIZE",
            "MASTER_ADDR", "MASTER_PORT", "CROSS_RANK", "CROSS_WORLD_SIZE")
    env = {k: v for k, v in os.environ.items()
           if k not in drop and not k.startswith(("TORCHELASTIC_", "ACCELERATE_"))}
    return env


def _score_geneval(imgdir, work, step, python_bin):
    """Official GenEval scorer (mask2former, `geneval` env). Returns (overall, summary)."""
    import re
    import subprocess
    res = os.path.join(work, f"geneval_step{step}_results.jsonl")
    log = os.path.join(work, f"geneval_step{step}.eval.log")
    with open(log, "w") as f:
        r = subprocess.run(
            [python_bin, "eval/geneval/evaluation/evaluate_images.py", imgdir,
             "--outfile", res, "--model-path", DETECTOR, "--model-config",
             f"{DETECTOR}/mask2former/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.py"],
            cwd=ROOT, env=_clean_env(), stdout=f, stderr=subprocess.STDOUT, timeout=14400)
    assert r.returncode == 0, f"GenEval scorer failed ({r.returncode}), see {log}"
    out = subprocess.run([python_bin, "eval/geneval/evaluation/summary_scores.py", res],
                         cwd=ROOT, env=_clean_env(), capture_output=True, text=True)
    m = re.search(r"Overall score \(avg\. over tasks\): ([0-9.]+)", out.stdout)
    assert m, f"could not parse GenEval score:\n{out.stdout}\n{out.stderr}"
    return float(m.group(1)), out.stdout


def _score_dpg(imgdir, work, step, python_bin, nproc, res_px):
    """Official ELLA scorer under accelerate across all GPUs. Returns (score, n_scored).

    partiprompts97 always fails: prepare_dpg_data() does `if i == 0: continue` after pandas
    has already eaten the header, dropping proposition 1 of the first row while propositions
    2,3,4,5,12-15 declare it as a dependency -> KeyError: 1. Every official DPG number is
    therefore over 1064 images. Allow exactly that file; any other skip is a real failure.
    """
    import re
    import subprocess
    out_txt = os.path.join(work, f"dpg_step{step}_results.txt")
    log = os.path.join(work, f"dpg_step{step}.eval.log")
    acc = os.path.join(os.path.dirname(python_bin), "accelerate")
    with open(log, "w") as f:
        r = subprocess.run(
            [acc, "launch", "--num_machines", "1", "--num_processes", str(nproc)]
            + (["--multi_gpu"] if nproc > 1 else [])
            + ["--mixed_precision", "fp16", "--main_process_port", "29677",
               "eval/dpg_bench/compute_dpg_bench.py", "--image-root-path", imgdir,
               "--resolution", str(res_px), "--pic-num", "4", "--vqa-model", "mplug",
               "--csv", DPG_CSV, "--res-path", out_txt],
            cwd=ROOT, env=_clean_env(),   # MODELSCOPE_CACHE comes from the launcher
            stdout=f, stderr=subprocess.STDOUT, timeout=28800)
    assert r.returncode == 0, f"DPG scorer failed ({r.returncode}), see {log}"
    txt = open(log).read()
    failed = set(re.findall(r"Failed filename: (\S+)", txt))
    assert failed <= {"partiprompts97.png"}, \
        f"DPG skipped unexpected images {sorted(failed - {'partiprompts97.png'})}, see {log}"
    m = re.search(r"DPG-Bench score: ([0-9.]+)", txt)
    assert m, f"could not parse DPG score, see {log}"
    return float(m.group(1)), 1065 - len(failed)


class InLoopBenchmarkCallback(TrainerCallback):
    """Run GenEval and DPG-Bench inside the training loop every `every` steps."""

    def __init__(self, tokenizer, every, work_dir, geneval_python, dpg_python,
                 num_steps=20, guidance_scale=1.0, shift=3.0, resolution=512,
                 run_geneval=True, run_dpg=True, keep_images=False):
        self.tok = tokenizer
        self.every = every
        self.work = work_dir
        self.geneval_python = geneval_python
        self.dpg_python = dpg_python
        self.num_steps = num_steps
        self.guidance_scale = guidance_scale
        self.shift = shift
        self.resolution = resolution
        self.run_geneval = run_geneval
        self.run_dpg = run_dpg
        self.keep_images = keep_images

    def _generate(self, inner, step, rank, world, dist):
        """Every rank generates its shard; returns the two image dirs once all are done."""
        gdir = os.path.join(self.work, f"geneval_step{step}")
        ddir = os.path.join(self.work, f"dpg_step{step}")
        if self.run_geneval:
            n = _gen_geneval_shard(inner, self.tok, gdir, rank, world,
                                   self.num_steps, self.guidance_scale, self.shift)
            print(f"[bench] step {step} rank {rank}: {n} GenEval prompts", flush=True)
        if self.run_dpg:
            n = _gen_dpg_shard(inner, self.tok, ddir, rank, world, self.num_steps,
                               self.guidance_scale, self.shift, self.resolution)
            print(f"[bench] step {step} rank {rank}: {n} DPG prompts", flush=True)
        if dist is not None:
            dist.barrier()
        return gdir, ddir

    def _score_and_log(self, gdir, ddir, step, world):
        import wandb
        metrics = {}
        if self.run_geneval:
            n_p = len([d for d in os.listdir(gdir) if d.isdigit()])
            n_i = sum(len(os.listdir(os.path.join(gdir, d, "samples")))
                      for d in os.listdir(gdir) if d.isdigit())
            print(f"[bench] step {step}: GenEval {n_i} images / {n_p} prompts", flush=True)
            assert n_p == 553 and n_i == 2212, f"GenEval got {n_i} images / {n_p} prompts"
            v, summary = _score_geneval(gdir, self.work, step, self.geneval_python)
            metrics["geneval"] = v
            print(f"[bench] step {step}: geneval = {v:.5f}\n{summary}", flush=True)
        if self.run_dpg:
            n_i = len([f for f in os.listdir(ddir) if f.endswith(".png")])
            print(f"[bench] step {step}: DPG {n_i} grids", flush=True)
            assert n_i == 1065, f"DPG got {n_i} grids, expected 1065"
            v, n = _score_dpg(ddir, self.work, step, self.dpg_python, world, self.resolution)
            metrics["dpg"] = v
            print(f"[bench] step {step}: dpg = {v:.5f} (n={n})", flush=True)
        if wandb.run is not None and metrics:
            wandb.log(metrics, step=step)
        return metrics

    def on_step_end(self, args, state, control, model=None, **kwargs):
        step = state.global_step
        if model is None or step <= 0 or self.every <= 0 or step % self.every != 0:
            return
        import shutil
        import time
        rank, world, dist = _dist()
        os.makedirs(self.work, exist_ok=True)
        inner = getattr(model, "module", model)
        was_training = inner.training
        inner.eval()
        torch.cuda.empty_cache()   # scoring subprocesses need room next to the training alloc
        t0 = time.time()
        try:
            gdir, ddir = self._generate(inner, step, rank, world, dist)
            if rank == 0:
                self._score_and_log(gdir, ddir, step, world)
                if not self.keep_images:
                    shutil.rmtree(gdir, ignore_errors=True)
                    shutil.rmtree(ddir, ignore_errors=True)
            if dist is not None:
                dist.barrier()
        finally:
            torch.cuda.empty_cache()
            if was_training:
                inner.train()
        if rank == 0:
            print(f"[bench] step {step}: evaluation took {time.time() - t0:.0f}s", flush=True)
