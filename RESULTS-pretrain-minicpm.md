# MiniCPM Stage-1 Pretraining — 2k-step validation run

Goal: get `scripts/Mobile-O-0.5B/pre_train.sh` working for the MiniCPM-V-4.6 backbone and
prove the pretraining path is healthy, with GenEval and DPG-Bench measured every 500 steps.

Run: `Mobile-O-0.5B-Pretrain-minicpm-2k` · started 2026-08-17 13:52 UTC
wandb (training): https://wandb.ai/ahmed-heakl/huggingface/runs/kudbiiek
wandb (evals): companion run `Mobile-O-0.5B-Pretrain-minicpm-2k-evals`, project `mobileo-pretrain-minicpm`

> **Superseded 2026-08-18.** The 2k run below used a separate eval watcher on a reserved GPU.
> That is gone. GenEval/DPG now run *inside* the training loop (`InLoopBenchmarkCallback` in
> `mobileo/train/sample_callback.py`, `--benchmark_every_steps`) with all GPUs training. The
> numbers below are unaffected -- same official scorers, same protocol. See section 6.

---

## 1. Bugs found in the original `pre_train.sh`

| # | Bug | Effect |
|---|---|---|
| 1 | Missing `\` after the `--lr_scheduler_kwargs` line | Bash ended the command there. `--max_grad_norm`, `--model_max_length`, `--gradient_checkpointing`, `--report_to wandb`, `--run_name` were all silently dropped, and the rest ran as a bogus second command. **Any run launched from this script never reported to wandb.** |
| 2 | `--lr_scheduler_kwargs '{"min_lr": 2e-6}'` | Cannot be passed: the local `TrainingArguments` override declares `lr_scheduler_kwargs: dict`, so argparse calls `dict("{...}")` → *invalid dict value*. It is also **inert** — `train_minicpm.py:1105` pops `min_lr` out of it and derives `min_lr_rate` from the separate `--min_lr` field. Fixed by using `--min_lr 2e-6`. |
| 3 | `--max_grad_norm 0.5` vs `zero1.json` | `zero1.json` pins `gradient_clipping: 1.0`; DeepSpeed hard-errors on the mismatch. Added `deepspeed_scripts/zero1_pretrain.json` (identical, `"auto"`) rather than mutating a config other experiments share. |

## 2. Configuration

Ported to `scripts/Mobile-O-0.5B/pre_train_minicpm.sh` (`train_minicpm.py`, MiniCPM-V-4.6,
`--version qwen3`, `--vlm_num_layers 1` to match `sft_minicpm_512px*.sh` so the pretrained
connector loads into SFT without a shape mismatch).

| Setting | Value | Why |
|---|---|---|
| GPUs | 0-6 train, 7 evals | GPU 7 runs the eval watcher |
| `per_device_train_batch_size` | 128 | Measured ceiling on a 97 GB card w/ gradient checkpointing (192 OOMs; 128 w/o checkpointing OOMs) |
| Effective batch | 896/step | |
| `max_steps` | 2000 | 1.79M samples seen vs 319,215 unique = **5.6 epochs** |
| `dataloader_num_workers` | 24 | At 8, every 8th step stalled 44 s vs 9 s, with all workers at 100% CPU (JPEG decode of 725 KB JourneyDB frames). Box has 512 cores. Does not change batch order. |
| LR | 2e-4 → 2e-6, cosine, 2% warmup | |
| Seed | 42 | |

Data: 85 tars = 72 BLIP3o + 13 JourneyDB, **319,215 samples**, 131.8 GB, all verified complete
(byte size vs Hub metadata + archive index read; 0 truncated). Trainer reported
`Num examples = 319,215`, matching exactly — no tar silently dropped.

## 3. Benchmark harnesses (both official, unmodified)

- **GenEval** — `eval/geneval/evaluation/` + mask2former, `geneval` env.
- **DPG-Bench** — TencentQQGYLab/ELLA commit `3c228f1`, vendored at `eval/dpg_bench/`, scored
  by `compute_dpg_bench.py` under `accelerate`, in a new isolated `envs/dpg`.

Validated end-to-end against the known-good `Mobile-O-0.5B-SFT-minicpm-512px-v17` before launch:

| Metric | v17 | Noise control | Check |
|---|---|---|---|
| GenEval | **0.74033** | — | Exactly reproduces RESULTS-minicpm.md (0.7403) |
| DPG-Bench | **72.611** (n=1064) | **1.804** (n=25) | Metric tracks content, not chance |

**Known upstream quirk, not ours:** ELLA's `prepare_dpg_data()` does `if i == 0: continue`, but
pandas already consumed the header, so proposition_id 1 of the first data row (`partiprompts97`)
is dropped while propositions 2,3,4,5,12-15 declare it as their dependency → `KeyError: 1`. That
image always fails. **All official DPG numbers are over 1064 images, not 1065.** The watcher
permits exactly this file and asserts on any other skip.

## 4. Results

All four checkpoints scored with the full official protocols.

| Step | Train loss | GenEval | DPG-Bench |
|---|---|---|---|
| 500 | 0.857 | 0.11998 | 42.517 |
| 1000 | 0.856 | 0.15768 | 48.558 |
| 1500 | 0.850 | 0.18838 | 48.574 |
| 2000 | 0.848 | 0.19087 | 50.053 |

Reference: v17 SFT checkpoint = GenEval 0.7403, DPG 72.61.

### GenEval task breakdown

| Task | 500 | 1000 | 1500 | 2000 |
|---|---|---|---|---|
| single_object | 38.75% | 47.50% | — | 52.81% |
| colors | 26.33% | 32.98% | — | 43.88% |
| two_object | 3.54% | 6.57% | — | 7.83% |
| counting | 3.12% | 4.06% | — | 6.25% |
| position | 0.25% | 2.25% | — | 1.75% |
| color_attr | 0.00% | 1.25% | — | 2.00% |
| **overall** | **0.11998** | **0.15768** | **0.18838** | **0.19087** |

The gains are concentrated in the non-compositional tasks: single_object 38.8 -> 52.8% and
colors 26.3 -> 43.9%. The compositional tasks barely move and `position` actually ends lower
than at step 1000 (2.25 -> 1.75%), which at n=400 is ~2 images and not a meaningful change.
2000 steps buys coarse semantics, not binding.

DPG L1 at step 500: global 75.1, relation 73.2, attribute 63.6, entity 54.7, other 30.0.
DPG sits far closer to its reference than GenEval does, because DPG's questions are mostly
coarse entity/attribute/global properties that a partly-trained model answers correctly,
while GenEval demands exact compositional correctness.

### Timing (measured)

| Phase | Cost |
|---|---|
| Training | median 9.0 s/step, ~5.3 h for 2000 steps |
| GenEval per checkpoint, 1 GPU | 1001 s |
| DPG per checkpoint, 1 GPU | 5472 s |
| Both, 8 GPUs (validation run) | ~13 min |

Training stalls ~3 min roughly every 350 steps (358, 715, 1071, 1428, 1788), GPUs idle while
all 168 dataloader workers spin at 100% CPU. All self-resolved. Raising
`dataloader_num_workers` 8 -> 24 removed the much more frequent every-8-step stalls
(44 s -> 9 s) and took GPU utilisation to 99-100%.

Final: `train_runtime` 18,590 s (5.16 h), `train_loss` 0.8557, 5.60 epochs, 96.4 samples/s.
Scoring one checkpoint costs 108 min on 1 GPU vs ~16 min on 8 (DPG 5384 s -> 787 s, 6.9x).

## 5. Conclusion

**The pretraining path works.** Both official benchmarks improve monotonically over the run
and the training loss falls smoothly, with no instability, no OOM and no silent data loss.

| | step 500 | step 2000 | change |
|---|---|---|---|
| GenEval | 0.11998 | 0.19087 | **+59% relative** |
| DPG-Bench | 42.517 | 50.053 | **+7.5 points** |

Caveats worth stating plainly:

1. **Both curves are flattening.** GenEval gained +0.038 over steps 500->1000 but only +0.0025
   over 1500->2000; DPG was flat from 1000->1500 (48.56 -> 48.57) before a final +1.5. 2000
   steps at this batch size is enough to prove the path is healthy, not to converge it.
2. **The gains are non-compositional.** single_object and colors roughly doubled; position and
   color_attr are still ~2%. Real stage-1 pretraining is 9M pairs; this run saw 319k unique
   samples 5.6 times over.
3. **This is not comparable to the v17 SFT numbers** (GenEval 0.7403 / DPG 72.61). That model
   is SFT'd on curated data; this is 2k steps of stage-1 alignment from a randomly-initialised
   connector. The v17 row is a ceiling reference, not a baseline this run should match.


## 6. In-loop evaluation (current setup, 2026-08-18)

No watcher and no reserved GPU: all 8 GPUs train, and every `--benchmark_every_steps` steps
each rank generates its shard of the prompt set from the weights already in memory, then
rank 0 drives both official scorers across all GPUs while the others wait on a barrier.

Validated on a 300-step run (`MAX_STEPS=300 BENCH_EVERY=100`), batch 64/GPU = 512/step:

| Step | GenEval | DPG-Bench (n=1064) | Eval wall time |
|---|---|---|---|
| 100 | 0.00990 | 8.143 | 1429 s |
| 200 | 0.01190 | 14.264 | 1430 s |
| 300 | 0.01188 | 17.953 | 1436 s |

`train_runtime` 5530 s, `train_loss` 0.8749, 0.48 epochs. DPG climbs steadily; GenEval stays
at ~0.012 because 300 x 512 = 154k samples is far too early for it to register (the 2k run
needed 500 steps at batch 896 to reach 0.12). This run tested the mechanism, not the model.

Mechanism checks that passed at all three evals: sharding exact (70+69x7 = 553 GenEval,
134+133x7 = 1065 DPG), asserted counts (2212 images / 553 prompts, 1065 grids), exactly one
DPG skip (`partiprompts97.png`), images deleted afterwards, barrier released and training
resumed, clean exit with no GPU memory held.

Two requirements that are easy to miss:
- **`--ddp_timeout 14400`** -- ranks sit at a barrier for the whole ~24 min scoring pass and
  the 1800 s NCCL default would abort the job mid-eval.
- **`_clean_env()`** strips torchrun's RANK/WORLD_SIZE/MASTER_ADDR/TORCHELASTIC_* before
  launching a scorer, or `accelerate` joins the *training* process group instead of its own.

Cost: ~24 min per eval against ~18 min for all 300 training steps, so at `BENCH_EVERY=100`
the run is mostly benchmarking. The default is 5000, where it amortises to a few percent.
Ranks 1-7 also busy-wait at 100% GPU during scoring -- correct, but not free.
