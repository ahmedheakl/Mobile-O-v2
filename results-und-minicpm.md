# MiniCPM-V-4.6 — Understanding Benchmark Replication

Two harnesses were used. **VLMEvalKit is the authoritative one** — it is the harness behind
the published numbers, and the MiniCPM maintainer confirmed on GitHub that `eval_mm` is
unmaintained and VLMEvalKit is the recommended path for v4.6.

---

## 1. VLMEvalKit (official) — all six reproduce

Model `MiniCPM-V-4_6`, `use_upsize=True`, `downsample_mode=4x`, `--mode all`, OpenAI judge
(`chatgpt-0125`), 8 shards over GPUs 2–3.

| Benchmark | Reported (4x) | **Ours (4x)** | Δ |
|---|---|---|---|
| MMStar | 68.0 | **68.73** | +0.73 |
| AI2D_TEST | 85.1 | **84.84** | −0.26 |
| MMMU_DEV_VAL | 52.6 | **53.78** | +1.18 |
| MMMU_Pro_10c | 35.5 | **39.13** | +3.63 |
| OCRBench | 838 | **848** | +10 |
| DocVQA_VAL | 89.4 | **89.57** | +0.17 |

Four of six land within ±1.2. OCRBench is +1.2% relative. MMMU_Pro is the one loose end:
+3.63, and we never confirmed which of VLMEvalKit's four MMMU-Pro variants
(`MMMU_Pro_10c`, `_10c_COT`, `_V`, `_V_COT`) the published 35.5 refers to.

MMMU note: the CSV reports both splits — `validation` 53.78 (used above, the standard
reported split) and `dev` 53.33.

### What made the difference

Three settings, all from the maintainer's guidance:

| Setting | Effect |
|---|---|
| `use_upsize=True` | Required. The shipped config says `False`; their own comment says *"Set use_upsize=True to reproduce the reported scores"*. |
| Real OpenAI judge | Not `exact_matching`. Rules first, LLM-as-judge for anything rules cannot match. |
| Their official adapter | `num_beams=3`, `max_new_tokens=8192`, internal CoT for MMMU, `<answer>` extraction. |

---

## 2. lmms-eval — same model, consistently lower

Run first, before the official path was available. Kept as a harness-comparison, not as a
replication of the published numbers.

| Benchmark | Reported | VLMEvalKit (ours) | lmms-eval (ours) |
|---|---|---|---|
| MMStar | 68.0 | 68.73 | 62.71 |
| AI2D | 85.1 | 84.84 | 78.47 |
| MMMU | 52.6 | 53.78 | 38.22 |
| MMMU_Pro | 35.5 | 39.13 | 26.59 |
| OCRBench | 838 | 848 | 812 |
| DocVQA_VAL | 89.4 | 89.57 | 90.31 |

lmms-eval also produced, with no VLMEvalKit counterpart run: MMBench EN 79.73 (rep. 82.2),
MMBench CN 75.09 (rep. 80.2), HallusionBench 51.10 aAcc (rep. 58.1), MMT-Bench 31.30 on a
2000-item prefix (rep. 60.0), MathVista 31.20 on a 250/subtask prefix (rep. 75.5),
OCRBench_v2 15.49 on a 2000-item prefix, RefCOCO 0.47 (format mismatch — the model answers
in prose, the REC parser wants a bare bbox).

The gap is almost entirely **answer extraction**: regex vs LLM-judge. MMMU is the extreme
case (−15.6 between harnesses on the same weights).

---

## 3. Things that were silently broken

| Where | Problem | Fix |
|---|---|---|
| VLMEvalKit | `dump()` uses `engine='xlsxwriter'`, not installed → every scoring step failed after inference | installed `xlsxwriter` |
| VLMEvalKit | `run.py` asserts `NGPU >= LOCAL_WORLD_SIZE`, blocking >1 rank per GPU | round-robin ranks onto GPUs when oversubscribed |
| VLMEvalKit | process group hardcoded `nccl`, which cannot host several ranks per device | backend now env-selectable, run with `gloo` |
| lmms-eval | MMStar `exact_match` reads only `predict[0]`; math prompts put the letter last → math scored **4.72** | fallback extraction → math **69.96**, overall 41.81 → 62.71 |
| lmms-eval | MMBench judge used retired `gpt-3.5-turbo-0613` (404 on every call) | `gpt-4.1-mini` |
| lmms-eval | HallusionBench `doc.pop("image")` raised `KeyError` on retry | idempotent pop |
| lmms-eval | MMT `doc_to_visual` iterated a single PIL image | wrap non-list images |

---

## 4. Performance notes

Sharding, not batching, is the safe speedup.

| | Before | After |
|---|---|---|
| GPU utilisation | 28% | **85%** |
| VRAM per GPU | 7 GB | 27.7 GB |
| Wall-clock estimate | ~19 h | ~5 h |

**Batching was tested and rejected.** At bs=8 it is 4.9x faster (0.45 → 2.21 samples/s) but
accuracy on 150 MMStar items collapses from **52.0% → 22.0%**, with only 36.7% of answers
agreeing. Left padding plus `num_beams=3` in bf16 perturbs the beams; short-answer prompts
suffer most. Not usable for replication.

**vLLM is not an option** here: their `MiniCPM_V_4_6` adapter has no vLLM path (only
`qwen2_vl`, `cogvlm`, `gemma`, `llama4`, `nvlm`, `deepseek_ocr` do), `minicpmv4_6` is new in
transformers 5.12 and unsupported by vLLM, and installing vLLM would force a torch downgrade
in an env that also runs training.

Cost driver: MMMU-family is ~0.13 samples/s vs ~5.3 for DocVQA, because `num_beams=3` x
CoT x `max_new_tokens=8192` x upsized images. Mean output length is 15 chars on DocVQA and
30 on AI2D, versus thousands of tokens on MMMU.

---

## 5. Repro

```bash
cd eval/VLMEvalKit
export LMUData=/data/fast0/users/ahmed_heakl/LMUData VLME_DIST_BACKEND=gloo
export CUDA_VISIBLE_DEVICES=2,3
torchrun --nproc-per-node=8 run.py \
  --data MMStar AI2D_TEST DocVQA_VAL MMMU_Pro_10c MMMU_DEV_VAL OCRBench \
  --model MiniCPM-V-4_6 --mode all --reuse --verbose --work-dir <out>
```

`.env` holds `OPENAI_API_KEY` / `OPENAI_API_BASE`. `eval/minicpm_eval_mm/` is their
`eval_mm` clone, kept for reference only — it has no MiniCPM-V-4.6 class and cannot run
this model.

---

## 6. Porting the VLMEvalKit protocol into lmms-eval

Motivation: lmms-eval is easier to drive (batching), so it is worth knowing how much of the
harness gap can be recovered inside it. Tested on OCRBench (1000 items, ~0.5 s/it) rather
than MMMU (117 s/it, 15 h single-GPU per arm).

| lmms-eval config | OCRBench | vs VLMEvalKit (848) |
|---|---|---|
| stock `ocrbench` | 812 | −36 |
| `ocrbench_vlmeval`, beams=3, bs=1 | **830** | −18 |
| `ocrbench_vlmeval`, beams=1, **bs=8** | **825** | −23 |

The port recovers half the gap. The residual −18 is VLMEvalKit's own scorer and image
handling; note their `use_upsize` picks a **random** resize ratio per image, which this port
makes deterministic.

### Batching is benchmark-dependent

| Benchmark | Style | Batching effect |
|---|---|---|
| OCRBench | short extractive answer, substring match | 830 → 825 (**−5**), ~4.5x faster |
| MMStar (probe, beams=3) | single letter after reasoning | 52.0 → 22.0 (**−30**) |

Short extractive answers tolerate batching; a lone letter at the end of a long chain does
not. Do not assume batching is safe for CoT-style benchmarks without re-checking.

`num_beams` is **not** the cost driver — on MMMU, beams=3 was 115 s/it vs beams=1 at
119 s/it. Generation length over a long visual context dominates.

### New assets (stock tasks untouched)

| Path | Purpose |
|---|---|
| `eval/lmms-eval/lmms_eval/tasks/ocrbench_vlmeval/` | OCRBench with their CoT prompt; scoring imported unchanged |
| `eval/lmms-eval/lmms_eval/tasks/mmmu_vlmeval/` | MMMU with their CoT prompt + `extract_answer`; untested at scale |
| `minicpm_v46` wrapper flags | `use_upsize`, `num_beams`, `use_image_id`, batched path when `--batch_size > 1`; all default-off |
