"""lmms-eval wrapper for MiniCPM-V-4.6 (native transformers 5.x implementation).

The existing `minicpm_v` wrapper targets MiniCPM-V 2.x, which exposed a bespoke
`model.chat()` via trust_remote_code. MiniCPM-V-4.6 ships inside transformers as
`MiniCPMV4_6ForConditionalGeneration` with a standard processor + `generate()`, and adds
`downsample_mode` ("16x" default, "4x" for finer detail) which must be passed to BOTH
`apply_chat_template()` and `generate()`.

Usage:
  --model minicpm_v46 --model_args pretrained=checkpoints/MiniCPM-V-4.6,downsample_mode=4x
"""

import math
import os
import re
import warnings
from typing import List, Optional, Tuple, Union

import torch
from accelerate import Accelerator, DistributedType
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, AutoProcessor

from lmms_eval.api.instance import Instance
from lmms_eval.api.model import lmms
from lmms_eval.api.registry import register_model

warnings.filterwarnings("ignore")

from loguru import logger as eval_logger


MULTI_CHOICE_COT_PROMPT = (
    "Carefully read the following multichoice question, solve it step "
    "by step and finally pick the option associated with the correct "
    'answer in the format of "Answer: selected option\n\n'
)


def _upsize(image):
    """VLMEvalKit MiniCPM_V_4_6.generate_inner: grow small images toward 1344x1344.

    Their version picks a random width in [w, w*ratio]; we take the deterministic upper
    bound so repeated runs are reproducible.
    """
    w, h = image.width, image.height
    if w * h >= 1344 * 1344:
        return image
    ratio = math.sqrt((1344 * 1344) / (w * h))
    nw = int(w * ratio)
    nh = int(nw / w * h)
    return image.resize((nw, nh))


def _vlmevalkit_extract(res):
    """Port of MiniCPM_V_4_6.extract_answer for CoT multiple-choice.

    Their adapter -- not the dataset -- pulls the letter out of the reasoning chain, taking
    the LAST 'Answer: X' match. lmms-eval scores the raw string, so without this the whole
    chain is handed to a regex that expects a bare option.
    """
    if "</think>" in res:
        res = res.rsplit("</think>", 1)[-1].strip()
    m = re.search(r"<answer>(.*?)</answer>", res, re.DOTALL)
    if m:
        return m.group(1).strip()
    matches = re.findall(
        r"(?:Answer(?:\s+is|:)|答案(?:是|为)?[:：]?)\s*([A-Ja-j])(?![A-Za-z])", res, re.DOTALL
    )
    if matches:
        return matches[-1].strip()
    return res


def _as_image_list(visuals):
    """Flatten whatever doc_to_visual returned into a flat list of PIL images."""
    if visuals is None:
        return []
    if isinstance(visuals, (list, tuple)):
        out = []
        for v in visuals:
            out.extend(_as_image_list(v))
        return out
    return [visuals]


@register_model("minicpm_v46")
class MiniCPM_V46(lmms):
    def __init__(
        self,
        pretrained: str = "openbmb/MiniCPM-V-4.6",
        device: Optional[str] = "cuda",
        dtype: Optional[Union[str, torch.dtype]] = torch.bfloat16,
        batch_size: Optional[Union[int, str]] = 1,
        downsample_mode: str = "16x",
        max_slice_nums: Optional[int] = None,
        attn_implementation: Optional[str] = None,
        max_new_tokens: int = 256,   # short-answer default; long tasks override via gen_kwargs
        enable_thinking: bool = False,  # chat template supports a <think> mode; off by default
        # --- VLMEvalKit-parity knobs (see vlmeval/vlm/minicpm_v.py::MiniCPM_V_4_6) ---
        num_beams: int = 1,          # their official setting is 3
        use_upsize: bool = False,    # upscale small images toward 1344x1344
        use_image_id: bool = True,
        cot: bool = False,           # prepend their multi-choice CoT instruction
        vlmevalkit_extract: bool = False,  # port of their extract_answer()
        **kwargs,
    ) -> None:
        super().__init__()

        # NCCL refuses two ranks on one device ("Duplicate GPU detected"). When we
        # deliberately oversubscribe (more ranks than GPUs, to raise utilisation on this
        # small decode-bound model), pre-init the process group on gloo -- only result
        # gathering goes through it, so there is no throughput cost.
        import torch.distributed as _dist
        _ws = int(os.environ.get("WORLD_SIZE", 1))
        if _ws > 1 and _ws > max(1, torch.cuda.device_count()) and not _dist.is_initialized():
            _dist.init_process_group(backend="gloo")
        accelerator = Accelerator()
        if accelerator.num_processes > 1:
            # Allow more ranks than GPUs: this model is ~8GB of 97GB and decode-bound, so
            # packing several ranks per device raises utilisation a lot. Without the modulo,
            # rank 2 on a 2-GPU box would ask for a nonexistent cuda:2.
            ngpu = max(1, torch.cuda.device_count())
            self._device = torch.device(f"cuda:{accelerator.local_process_index % ngpu}")
        else:
            self._device = device

        load_kw = {"torch_dtype": dtype}
        if attn_implementation:
            load_kw["attn_implementation"] = attn_implementation
        self._model = AutoModelForImageTextToText.from_pretrained(pretrained, **load_kw)
        self._model = self._model.to(self._device).eval()

        self.processor = AutoProcessor.from_pretrained(pretrained)
        self._tokenizer = self.processor.tokenizer
        self._config = self._model.config

        self.downsample_mode = downsample_mode
        self.max_slice_nums = int(max_slice_nums) if max_slice_nums is not None else None
        self.default_max_new_tokens = int(max_new_tokens)
        self.enable_thinking = str(enable_thinking).lower() in ('1', 'true', 'yes')
        _b = lambda v: str(v).lower() in ('1', 'true', 'yes')
        self.num_beams = int(num_beams)
        self.use_upsize = _b(use_upsize)
        self.use_image_id = _b(use_image_id)
        self.cot = _b(cot)
        self.vlmevalkit_extract = _b(vlmevalkit_extract)
        self.batch_size_per_gpu = int(batch_size)

        if accelerator.num_processes > 1:
            assert accelerator.distributed_type in [
                DistributedType.FSDP,
                DistributedType.MULTI_GPU,
                DistributedType.DEEPSPEED,
            ], "Unsupported distributed type"
            self._rank = accelerator.local_process_index
            self._world_size = accelerator.num_processes
            self.accelerator = accelerator
        else:
            self._rank = 0
            self._world_size = 1
        eval_logger.info(
            f"MiniCPM-V-4.6 loaded: downsample_mode={self.downsample_mode} "
            f"max_slice_nums={self.max_slice_nums} thinking={self.enable_thinking} "
            f"rank={self._rank}/{self._world_size}"
        )

    # ---- lmms boilerplate -------------------------------------------------
    @property
    def config(self):
        return self._config

    @property
    def tokenizer(self):
        return self._tokenizer

    @property
    def model(self):
        return self._model

    @property
    def eot_token_id(self):
        return self._tokenizer.eos_token_id

    @property
    def max_length(self):
        return 8192

    @property
    def batch_size(self):
        return self.batch_size_per_gpu

    @property
    def device(self):
        return self._device

    @property
    def rank(self):
        return self._rank

    @property
    def world_size(self):
        return self._world_size

    def tok_encode(self, string: str, left_truncate_len=None, add_special_tokens=None) -> List[int]:
        return self._tokenizer.encode(string)

    def tok_decode(self, tokens):
        return self._tokenizer.decode(tokens)

    def loglikelihood(self, requests: List[Instance]) -> List[Tuple[float, bool]]:
        raise NotImplementedError("loglikelihood is not implemented for MiniCPM-V-4.6")

    def flatten(self, input):
        return [j for i in input for j in i]

    # ---- generation -------------------------------------------------------
    @torch.no_grad()
    def _generate_batch(self, batch, gen):
        """Batched generation. Requires LEFT padding for decoder-only models.

        Only worth using with greedy decoding: measured on MMStar, batching under
        num_beams=3 dropped accuracy 52.0 -> 22.0, so the caller must keep beams at 1.
        """
        self.processor.tokenizer.padding_side = "left"
        msgs = []
        for images, ctx in batch:
            content = [{"type": "image", "image": im} for im in images]
            content.append({"type": "text", "text": ctx})
            msgs.append([{"role": "user", "content": content}])

        tmpl_kw = {"downsample_mode": self.downsample_mode,
                   "use_image_id": self.use_image_id}
        if self.enable_thinking:
            tmpl_kw["enable_thinking"] = True
        if self.max_slice_nums is not None:
            tmpl_kw["max_slice_nums"] = self.max_slice_nums

        inputs = self.processor.apply_chat_template(
            msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
            return_tensors="pt", padding=True, **tmpl_kw,
        ).to(self._device)
        out = self._model.generate(**inputs, **gen)
        trimmed = out[:, inputs["input_ids"].shape[1]:]
        return [t.strip() for t in self.processor.batch_decode(trimmed, skip_special_tokens=True)]

    def generate_until(self, requests: List[Instance]) -> List[str]:
        if self.batch_size_per_gpu > 1:
            return self._generate_until_batched(requests)
        res = []
        pbar = tqdm(total=len(requests), disable=(self.rank != 0), desc="Model Responding")

        for ctx, gen_kwargs, doc_to_visual, doc_id, task, split in [r.args for r in requests]:
            visuals = doc_to_visual(self.task_dict[task][split][doc_id])
            # doc_to_visual is inconsistent across tasks: some return a list of PIL images,
            # some a nested list, some a single bare image (mmt_val). Unwrap all three.
            images = [v.convert("RGB") for v in _as_image_list(visuals)]
            if self.use_upsize:
                images = [_upsize(im) for im in images]

            content = [{"type": "image", "image": im} for im in images]
            content.append({"type": "text", "text": ctx})
            messages = [{"role": "user", "content": content}]

            tmpl_kw = {"downsample_mode": self.downsample_mode,
                       "use_image_id": self.use_image_id}
            if self.enable_thinking:
                tmpl_kw["enable_thinking"] = True
            if self.max_slice_nums is not None:
                tmpl_kw["max_slice_nums"] = self.max_slice_nums

            try:
                inputs = self.processor.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                    **tmpl_kw,
                ).to(self._device)
            except Exception as e:
                eval_logger.error(f"prompt build failed (doc {doc_id}): {e}")
                res.append("")
                pbar.update(1)
                continue

            gk = dict(gen_kwargs or {})
            max_new = gk.pop("max_new_tokens", self.default_max_new_tokens)
            temperature = gk.pop("temperature", 0)
            top_p = gk.pop("top_p", None)
            gk.pop("until", None)
            gk.pop("do_sample", None)
            gk.pop("num_beams", None)
            gk.pop("image_aspect_ratio", None)

            do_sample = bool(temperature and float(temperature) > 0)
            gen = {
                "max_new_tokens": int(max_new),
                "do_sample": do_sample,
                "downsample_mode": self.downsample_mode,
            }
            if not do_sample and self.num_beams > 1:
                gen["num_beams"] = self.num_beams
            if do_sample:
                gen["temperature"] = float(temperature)
                if top_p is not None:
                    gen["top_p"] = float(top_p)

            try:
                with torch.no_grad():
                    out = self._model.generate(**inputs, **gen)
                trimmed = out[:, inputs["input_ids"].shape[1]:]
                text = self.processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()
            except Exception as e:
                eval_logger.error(f"generate failed (doc {doc_id}): {e}")
                text = ""

            res.append(text)
            self.cache_hook.add_partial("generate_until", (ctx, gen_kwargs), text)
            pbar.update(1)

        pbar.close()
        return res

    def _generate_until_batched(self, requests: List[Instance]) -> List[str]:
        res = []
        pbar = tqdm(total=len(requests), disable=(self.rank != 0), desc="Model Responding")
        args = [r.args for r in requests]
        bs = self.batch_size_per_gpu

        for i in range(0, len(args), bs):
            chunk = args[i:i + bs]
            batch = []
            for ctx, gen_kwargs, doc_to_visual, doc_id, task, split in chunk:
                visuals = doc_to_visual(self.task_dict[task][split][doc_id])
                images = [v.convert("RGB") for v in _as_image_list(visuals)]
                if self.use_upsize:
                    images = [_upsize(im) for im in images]
                batch.append((images, ctx))

            gk = dict(chunk[0][1] or {})
            max_new = gk.get("max_new_tokens", self.default_max_new_tokens)
            gen = {"max_new_tokens": int(max_new), "do_sample": False,
                   "downsample_mode": self.downsample_mode}
            if self.num_beams > 1:
                gen["num_beams"] = self.num_beams

            try:
                outs = self._generate_batch(batch, gen)
            except Exception as e:
                eval_logger.error(f"batched generate failed at {i}: {type(e).__name__}: {e}")
                outs = [""] * len(chunk)

            for (ctx, gen_kwargs, *_), text in zip(chunk, outs):
                res.append(text)
                self.cache_hook.add_partial("generate_until", (ctx, gen_kwargs), text)
            pbar.update(len(chunk))

        pbar.close()
        return res

    def generate_until_multi_round(self, requests) -> List[str]:
        raise NotImplementedError("multi-round generation is not implemented for MiniCPM-V-4.6")
