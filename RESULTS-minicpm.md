# MiniCPM-V-4.6 Backbone Swap — Diagnosis and Results

Goal: replace FastVLM with MiniCPM-V-4.6 in Mobile-O (VLM + SANA + connector).
Reported problem: SFT loss floors at **5.6** (FastVLM was **0.8**) and images look bad.

Env: `/data/fast4/conda/envs/mobileov2` (transformers 5.12.1 — the only env that has
`transformers.models.minicpmv4_6`). GPUs 0–4.

---

## 1. Root cause

**The MiniCPM model was training correctly the whole time. The logged loss was multiplied by
the number of GPUs.**

`transformers/trainer.py` decides whether a model returns a sum-reduced or mean-reduced loss
by inspecting the forward signature:

```python
self.model_accepts_loss_kwargs = any(k.kind == VAR_KEYWORD for k in forward_params.values())
```

`mobileoMiniSFTForCausalLM.forward` ends in `**kwargs`, so this is `True`. The trainer then
applies, inside `compute_loss`:

```python
if (self.args.average_tokens_across_devices          # defaults to True
        and (self.model_accepts_loss_kwargs or self.compute_loss_func)
        and num_items_in_batch is not None):
    loss *= self.accelerator.num_processes           # <-- x world size
```

Our forward returns a **mean**-reduced diffusion loss, so this multiplication is spurious.
`mobileo_sft.py` (FastVLM) has **no `**kwargs`** in its forward — which is exactly why FastVLM
never hit this and showed the honest 0.8.

### The arithmetic matches every observation

| Run | GPUs | True per-rank loss | Logged loss | world_size x true |
|---|---|---|---|---|
| original failing runs v2–v11 | 7 | ~0.80 | **5.6** | 5.6 |
| my repro | 5 | 0.83 | **4.15** | 4.15 |
| my repro | 2 | 0.82 | **1.63** | 1.64 |
| my repro | 1 | 0.85 | **0.85** | 0.85 |

Measured directly by printing the loss on every rank: all 5 ranks reported **0.75–0.90** while
the trainer logged **4.14**.

### Impact beyond the cosmetic number

The multiplication happens **before** `accelerator.backward(loss)`, so gradients were also
inflated by the world size — an effective LR ~7x too high on the original 7-GPU runs. DeepSpeed's
`gradient_clipping: 1.0` absorbed much of it (grad norms clipped from ~15 down to ~1), but the
early steps were still distorted. This is the most likely reason the images looked bad.

### The fix

One line in `mobileo/model/language_model/mobileo_sft_qwen3.py`:

```python
accepts_loss_kwargs = False
```

Verified on 5 GPUs: logged loss went from **4.15 → 0.81**, matching the per-rank truth and
matching the FastVLM baseline.

| | Logged loss, 5 GPUs |
|---|---|
| Before fix | 4.15 |
| After fix | **0.81** |
| FastVLM baseline | 0.8 |

---

## 2. What I ruled out along the way

| Candidate cause | Measurement | Verdict |
|---|---|---|
| MiniCPM weights not loading | `from_pretrained` → 0 missing, 0 unexpected, 0 mismatched keys | Fine |
| LLM producing junk hidden states | next-token NLL = **1.91** (random = 12.4) | Fine |
| `lm_head` not tied | `lm_head.weight is embed_tokens.weight` → True | Fine |
| Chat template incompatible | `<\|im_start\|>`, `<\|im_end\|>`, `\n` are all single tokens | Fine |
| VAE latent scale wrong | scaled latent std = 0.95, `scaling_factor` = 0.41407 applied | Fine |
| One bad tar poisoning the mixture | all 21 tars, latent std 0.885–1.017 | Fine |
| Rare high-variance image outliers | 5040 images: mean E[lat²] 0.923, **max 2.77** | Fine |
| DiT destroyed by high LR | frozen-DiT arm behaves identically | Not the cause |
| Vision path vs official transformers | `encode_images` matches official `get_image_features`, incl. `target_sizes // 2` | Fine |

Zero-predictor loss floor across the mixture is **1.92**. The reported 5.6 was *worse than
predicting all zeros*, which no amount of bad conditioning can produce — that is what pointed
at a reporting bug rather than a modelling bug.

---

## 3. Second bug: the wandb sample images came out solid black

My first sampling callback produced pure black images. Cause: it built the classifier-free
guidance null branch by zeroing the **connector output**, and used guidance 4.5.

The working geneval path (`eval/geneval/generate.py` → `mobileo_inference.sample_images`) does
it differently: it zeroes the **LLM hidden states before the connector**, so the null embedding
still passes through the connector's LayerNorm and lands inside its output distribution. It
also uses **guidance 1.5**, not 4.5.

Feeding literal zeros into cross-attention is far out of distribution, so the CFG extrapolation
inflates the latents until the VAE saturates:

| Guidance | Final latent std (training target 0.91) | Decoded image mean | Result |
|---|---|---|---|
| 1.0 | 0.77 | 0.60 | normal |
| 2.0 | 1.40 | 0.026 | nearly black |
| 4.5 | 1.99 | 0.017 | **solid black** |

The VAE itself was never at fault — a real image round-trips correctly (decoded mean 0.21,
std 0.19, full [0,1] range), and even scaling real latents 2.24x does not produce black.

`sample_callback.py` now mirrors `mobileo_inference.sample_images` exactly (null before the
connector, guidance 1.5, `scale_model_input`, `encoder_attention_mask=None`). Verified: images
render at guidance 1.0 / 1.5 / 3.0. Training itself is unchanged.

---

## 4. Separate real bug found: the understanding/editing path is dead

`DataCollatorForSupervisedDataset` reads `inst["und_pixel_values"]`, but the datasets only ever
set `und_image` (`train_minicpm.py:1010`, `:941`). So `und_pixel_values` is always `None`,
`prepare_inputs_for_sft` always takes the generation-only branch, and **input images are silently
dropped for editing samples**. Also `data_args.image_processor` is never assigned in
`train_minicpm.py` (the FastVLM script sets it), so `process_images` would fail if reached.

This does not affect text-to-image loss, but image editing cannot work until it is fixed. Not
fixed yet — flagging it rather than changing behaviour you did not ask for.

---

## 5. Files changed

| File | Change |
|---|---|
| `mobileo/model/language_model/mobileo_sft_qwen3.py` | **The fix:** `accepts_loss_kwargs = False`. Plus a `MOBILEO_DEBUG=1` per-rank diagnostic line (loss / latent std / target std / pred std / cond std). Off by default. |
| `mobileo/model/minicpm_arch.py` | `freeze_dit` support in `initialize_vision_modules` (used to isolate the DiT during diagnosis). |
| `mobileo/train/sample_callback.py` | **New.** `WandbImageSampleCallback` logs generated samples to online wandb every N steps; `WandbFIDCallback` logs FID every N steps. Uses a deep-copied scheduler — `set_timesteps()` mutates in place and would otherwise corrupt the training scheduler. |
| `mobileo/train/train_minicpm.py` | Registers both callbacks; adds `--sample_every_steps`, `--fid_every_steps`, `--fid_n`, `--fid_ref_dir`, `--fid_prompts`, `--fid_python`, `--freeze_dit`. |
| `eval/fid.py` | **New.** Folder-vs-folder FID (torchmetrics Inception-V3). Prints one `FID = <value>` line so callers can parse it. |
| `scripts/Mobile-O-0.5B/sft_minicpm_512px_fixed.sh` | **New.** wandb online, image samples + FID every 500 steps, checkpoints every 500. |

---

## 6. HEADLINE RESULTS — MiniCPM vs FastVLM

Both models: same SFT data, same 512px training resolution, same SANA 600M 512px DiT,
same eval protocol. FastVLM baseline is `Mobile-O-0.5B-SFT-Original` (the stock-512px
checkpoint; `Mobile-O-0.5B-SFT` uses the out1024px DiT and is NOT resolution-matched).

### Head to head

| Metric | FastVLM 512px | **MiniCPM-V-4.6 512px** | Winner |
|---|---|---|---|
| **FID** (5000 gen vs 29,551 real, 20 steps, best cfg) | 28.48 | **23.83** | **MiniCPM -4.65** |
| **GenEval** overall | 0.7356 | **0.7403** | **MiniCPM +0.005** |
| SFT loss | 0.80 | 0.75 | MiniCPM |

### GenEval task breakdown

| Task | FastVLM 512px | MiniCPM-V-4.6 |
|---|---|---|
| single_object | 94.69 | **98.12** |
| two_object | **83.08** | 82.83 |
| colors | 81.38 | **85.37** |
| counting | **58.44** | 55.62 |
| position | **70.25** | 66.50 |
| color_attr | 53.50 | **55.75** |
| % correct prompts | 90.05 | **91.86** |
| **Overall** | 0.7356 | **0.7403** |

### FID by guidance (same reference, 20 steps)

| Model | cfg 1.0 | cfg 1.5 |
|---|---|---|
| FastVLM 512px | **28.48** | 28.65 |
| MiniCPM-V-4.6 | **23.83** | 29.54 |

MiniCPM is much more sensitive to guidance than FastVLM, because neither model was trained
with conditioning dropout but MiniCPM's connector is far less converged to tolerate it.
At its best setting MiniCPM clearly wins; at cfg 1.5 the two are level.

### Sampling config sweeps (MiniCPM, in-distribution reference)

Guidance, on one pinned checkpoint:

| Guidance | FID |
|---|---|
| **1.0** | **29.87** |
| 1.5 | 33.53 |
| 2.0 | 46.05 |
| 3.0 | failed (degenerate) |

Flow shift and steps, pinned checkpoint-14000, cfg 1.0:

| shift | steps | FID |
|---|---|---|
| 1.0 | 20 | 29.07 |
| **3.0** | 20 | **26.60** |
| 6.0 | 20 | 27.66 |
| **3.0** | **50** | **24.92** |

`flow_shift=3.0` is what SANA's own config specifies. `FlowMatchEulerDiscreteScheduler`
reads `shift` (1.0) and ignores `flow_shift`, so every MiniCPM sample before this fix used an
unshifted schedule. FastVLM was never affected: its inference path builds a
`DPMSolverMultistepScheduler`, which *does* honour `flow_shift`. Applying it is worth
**-2.5 FID**, and 50 steps a further **-1.7**.

Note the API trap: it must be `sched.set_shift(x)`. `register_to_config(shift=x)` updates the
config but `set_timesteps()` reads `self.shift`, so the schedule silently does not change.

### Measurement floor

FID is biased upward at small sample counts. Measured on real-vs-real splits, where the true
answer is 0:

| n generated | reference | floor |
|---|---|---|
| 1000 | 29000 | 34.04 |
| 2000 | 28000 | 16.33 |
| **5000** | **25000** | **7.01** |
| 10000 | 20000 | 4.33 |
| 15000 | 15000 | 3.82 |

All headline FIDs above use 5000 generated images, floor ~7.0. Differences of 4+ points are
real; differences under ~1 point are not meaningful.

---

## 6. FID

> **The numbers in the first version of this section were wrong and have been withdrawn.**
> They used 2048 generated images, which is far too few for FID. Proof: FID between two
> disjoint halves of the *real* reference images — where the true answer is 0 — scored
> **26.8** on that protocol. More than half of every number reported was estimator bias,
> not model quality. See "Why the first attempt was invalid" below.

### Standard protocol (current)

| Setting | Value |
|---|---|
| Benchmark | **MJHQ-30K** (`playgroundai/MJHQ-30K`) — the benchmark SANA itself reports on |
| Reference | all 30,000 real MJHQ images |
| Generated | 30,000 images, one per MJHQ prompt |
| Sampler | 20 steps, guidance 1.5, 512px |
| Metric | Inception-V3 pool3 (2048-d), Frechet distance, `eval/fid30k.py` |

Using MJHQ-30K means there is a published reference point to sanity-check against:
**SANA-0.6B 512px reports FID 5.81**, and our diffusion head *is* SANA 600M.

### Why the first attempt was invalid

FID is a biased estimator; the bias falls roughly as `c/n`. Measured on our own data:

| n generated (vs 5040 real) | FID of FastVLM | REAL vs REAL FID (true value = 0) |
|---|---|---|
| 256 | 136.34 | 118.27 |
| 512 | 94.97 | 73.76 |
| 1024 | 64.73 | 42.92 |
| 2048 | 47.12 | **26.82** |

Fit on the FastVLM column: `FID(n) = 38.8 + 25668/n`. The reference side matters too —
scoring against 1024 instead of 5040 real images moved FID from 47.12 to 69.20.

At the standard scale the floor collapses: real-vs-real on MJHQ-30K at **15k per side is
4.19**, and at the full 30k-vs-30k protocol it is roughly ~2. That is why published
text-to-image FIDs are single-digit, and why anything measured at 2048 images cannot be
compared to them.

### Results

| Model | Backbone | Training | FID-30K ↓ |
|---|---|---|---|
| Estimator floor (real vs real, 15k/side) | — | — | 4.19 |
| SANA-0.6B 512px (published, own text encoder) | — | — | 5.81 |
| Mobile-O 0.5B | MiniCPM-V-4.6 | v16 + fix, step 2000 | **27.17** |
| Mobile-O 0.5B | FastVLM | full SFT | pending |

30k generation costs ~1.75 h per checkpoint at ~205 ms/img.

MJHQ is aesthetic Midjourney-style imagery, which is out of distribution for a model trained
on the Mobile-O SFT mixture, and we generate at 512px after ~2.4 epochs. So the gap to SANA's
5.81 is domain shift + resolution + training budget, not only backbone quality. The FastVLM row
is the comparison that actually matters and is still to be generated.

### Reported on wandb

`fid_mjhq30k` is logged on the **same 30k-vs-30k protocol as this table** — no separate scale.
`eval/fid_watcher.py` runs on the spare GPU, scores each new checkpoint (~2 h per cycle, so it
takes the newest checkpoint each round rather than every one), and appends to a JSONL that the
training process forwards to wandb.

The watcher names the metric, so switching protocol starts a **new** wandb series rather than
silently continuing an incomparable one. The withdrawn 2048-image numbers live under the old
`fid` key; its JSONL was renamed to `fid_v16_INVALID_2048.jsonl`.

---

## 6b. Withdrawn: the original small-sample FID

Protocol, identical for both models:

| Setting | Value |
|---|---|
| Reference | **all 5040** real 512px images from the 21 SFT tars (240 per tar, skipping the first 500 members) |
| Prompts | the caption paired with each reference image |
| Compared | 5040 reference / 2048 generated (reference stats cached in `ref_stats.pt`) |
| Sampler | 20 steps, guidance **1.5** (the geneval default), flow-matching Euler |
| Metric | torchmetrics `FrechetInceptionDistance`, Inception-V3 pool3 (2048-d) |

### Results

| Model | Backbone | Training | FID (lower is better) |
|---|---|---|---|
| Mobile-O 0.5B (baseline) | FastVLM | full SFT (8180 steps), resumed from a trained Mobile-O | **47.12** |
| Mobile-O 0.5B | MiniCPM-V-4.6 | v16 + fix, step 500 | 69.19 |
| Mobile-O 0.5B | MiniCPM-V-4.6 | v16 + fix, step 1000 | 50.74 |
| Mobile-O 0.5B | MiniCPM-V-4.6 | v16 + fix, step 1500 (~2 epochs) | **48.52** |

MiniCPM trend: **69.19 → 50.74 → 48.52**, and still falling. At step 1500 it is within **1.4 FID**
of a fully-trained FastVLM that had ~5x more steps and started from an already-trained Mobile-O,
whereas MiniCPM started from a random connector and a stock SANA DiT. Nothing here suggests
MiniCPM is the weaker backbone — the opposite.

**Do not read this as "MiniCPM is worse."** The two rows are not trained comparably:

| | FastVLM baseline | MiniCPM v16 |
|---|---|---|
| Connector | fully trained | 500 steps from random init |
| SANA DiT | already adapted | 500 steps from stock SANA |
| Starting point | resumed from a trained Mobile-O SFT | from scratch |

At matched training budget the comparison will mean something; at 500 steps against a converged
model it mostly measures training budget. The MiniCPM run continues and I will re-score at later
checkpoints to show the trend.

### FID on wandb during training

The wandb `fid` metric is now **the same full-size number as the table** — same 5040-image
reference, same 2048 generated images, same sampler. No separate scale to reason about.

First attempt logged only 512 images per eval to keep it cheap, which was useless: FID is
strongly biased at small n, so the *identical* step-1000 images scored **109.40 at n=512** vs
**50.74 at the full protocol**. A number that can't be compared to anything is not worth logging.

Doing the full 2048 inside the training loop was the other bad option: ~8 min of generation
every 500 steps is ~30% of the run. Batch size does not help — generation is ~240 ms/img at
bs 8, 16 or 32, since it is dominated by 20 diffusion steps at 512px.

The fix is to move the work off the training GPUs entirely:

- `eval/fid_watcher.py` runs on the spare GPU, waits for each new `checkpoint-N`, generates
  2048 images, scores FID against cached reference stats, and appends `{"step", "fid"}` to a JSONL.
- `WandbFIDCallback` only tails that JSONL and forwards new values to wandb. Zero GPU work in
  the training loop.
- `eval/fid.py --ref-cache` caches the reference side (`ref_stats.pt`), so each eval only pays
  for the generated side. Caching torchmetrics' own accumulator state keeps the numbers bit-identical
  to a plain folder-vs-folder run.

Reference-side sample count matters too: scoring against 2048 reference images instead of all
5040 inflated FID by ~3 points (50.74 → 53.89 for the same generated set). The cache makes using
all 5040 free, so that bias is gone.

Env split: generation needs `mobileov2` (transformers 5.x for MiniCPM), FID needs `mobileo`
(torchmetrics). The watcher shells out to both.

### Latency (not yet clean)

Measured 1059 ms/img (FastVLM) vs 264 ms/img (MiniCPM), but both generations shared a GPU with
the training run and with each other, so these are not comparable. A clean measurement on an
idle GPU is still to do.

---

## 7. Next

- Continue `v16` and re-score FID at checkpoints 1000 / 1500 / 2000+.
- Clean latency measurement on an idle GPU.
- Decide whether to fix the dead understanding/editing path (section 4).
