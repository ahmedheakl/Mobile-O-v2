import os
import copy
from dataclasses import dataclass, field
import logging
import pathlib
from typing import Dict, Optional, Sequence
import torch
import glob
import transformers
from mobileo.constants import IGNORE_INDEX, DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX, DEFAULT_IM_START_TOKEN_IDX
from torch.utils.data import Dataset
from mobileo.train.mobileo_trainer import mobileoTrainer
from mobileo import conversation as conversation_lib
from mobileo.model import mobileoFastEditForCausalLM
from mobileo.mm_utils import tokenizer_image_token
from PIL import ImageFile, Image
from datasets import load_dataset, concatenate_datasets
from datasets.utils.logging import set_verbosity_info
from transformers import logging as tf_logging
import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoProcessor, TrainerCallback
import random
import math
import numpy as np
from typing import List
import json
import warnings
import traceback

warnings.filterwarnings("ignore", message="Plan failed with a CuDNNError")
warnings.filterwarnings("ignore", message=".*copying from a non-meta parameter.*")

ImageFile.LOAD_TRUNCATED_IMAGES = True

set_verbosity_info()
tf_logging.set_verbosity_info()

local_rank = None

class MobileConditioningCallback(TrainerCallback):
    def __init__(self, total_epochs):
        self.total_epochs = total_epochs
        print(f"\n{'=' * 70}")
        print(f"MobileConditioningCallback initialized for {total_epochs} epochs")
        print(f"{'=' * 70}\n")

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        if self.total_epochs is None:
            self.total_epochs = int(args.num_train_epochs)

    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        if model is None:
            return

        epoch = int(state.epoch) - 1
        if hasattr(model, 'module'):
            actual_model = model.module
        else:
            actual_model = model

        if hasattr(actual_model, 'anneal_conditioning_temperature'):
            actual_model.anneal_conditioning_temperature(epoch, self.total_epochs)


def rank0_print(*args):
    if local_rank == 0:
        print(*args)


@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default="facebook/opt-125m")
    version: Optional[str] = field(default="v0")
    freeze_backbone: bool = field(default=True)
    tune_mm_mlp_adapter: bool = field(default=False)
    vision_tower: Optional[str] = field(default=None)
    gen_vision_tower: Optional[str] = field(default=None)
    mm_vision_select_layer: Optional[int] = field(default=-1)
    pretrain_mm_mlp_adapter: Optional[str] = field(default=None)
    pretrain_gen_mlp_adapter: Optional[str] = field(default=None)
    vision_tower_pretrained: Optional[str] = field(default=None)
    mm_projector_type: Optional[str] = field(default="linear")
    mm_use_im_start_end: bool = field(default=False)
    mm_use_im_patch_token: bool = field(default=True)
    mm_patch_merge_type: Optional[str] = field(default="flat")
    mm_vision_select_feature: Optional[str] = field(default="patch")
    diffusion_name_or_path: Optional[str] = field(default="Efficient-Large-Model/Sana_600M_512px_diffusers")
    vlm_num_layers: Optional[int] = field(default=4)
    is_train: bool = field(default=False)

@dataclass
class DataArguments:
    data_path: str = field(default=None, metadata={"help": "Path to the training data."})
    lazy_preprocess: bool = False
    is_multimodal: bool = False
    image_folder: Optional[str] = field(default=None)
    journeyDB_folder: Optional[str] = field(default=None)
    shortcaption_image_folder: Optional[str] = field(default=None)
    data_type: Optional[str] = field(default="mix")
    image_aspect_ratio: str = "pad"
    aspect_ratio_size: List[float] = field(default_factory=lambda: [512.0, 512.0], metadata={"help": "Resolution for aspect ratio."})
    tokenizer_max_length: int = field(default=512)

@dataclass
class TrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    remove_unused_columns: bool = field(default=False)
    freeze_mm_mlp_adapter: bool = field(default=False)
    mpt_attn_impl: Optional[str] = field(default="triton")
    model_max_length: int = field(
        default=512,
        metadata={"help": "Maximum sequence length. Sequences will be right padded (and possibly truncated)."},
    )
    double_quant: bool = field(default=True)
    quant_type: str = field(default="nf4")
    bits: int = field(default=16)
    lora_enable: bool = False
    lora_r: int = 64
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_weight_path: str = ""
    lora_bias: str = "none"
    mm_projector_lr: Optional[float] = None
    group_by_modality_length: bool = field(default=False)
    ddp_find_unused_parameters: bool = True
    min_lr: float = field(default=1e-6)
    lr_scheduler_kwargs: dict = field(default_factory=lambda: {'min_lr': 1e-6})


def maybe_zero_3(param, ignore_status=False, name=None):
    from deepspeed import zero
    from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus
    if hasattr(param, "ds_id"):
        if param.ds_status == ZeroParamStatus.NOT_AVAILABLE:
            if not ignore_status:
                logging.warning(f"{name}: param.ds_status != ZeroParamStatus.NOT_AVAILABLE: {param.ds_status}")
        with zero.GatheredParameters([param]):
            param = param.data.detach().cpu().clone()
    else:
        param = param.detach().cpu().clone()
    return param


def get_mm_adapter_state_maybe_zero_3(named_params, keys_to_match):
    to_return = {k: t for k, t in named_params if any(key_match in k for key_match in keys_to_match)}
    to_return = {k: maybe_zero_3(v, ignore_status=True).cpu() for k, v in to_return.items()}
    return to_return


def safe_save_model_for_hf_trainer(trainer: transformers.Trainer, output_dir: str, vision_tower: str):
    if trainer.deepspeed:
        torch.cuda.synchronize()
    keys_to_match = ["mm_projector"]
    if getattr(trainer.args, "use_im_start_end", False):
        keys_to_match.extend(["embed_tokens", "embed_in"])
    weight_to_save = get_mm_adapter_state_maybe_zero_3(trainer.model.named_parameters(), keys_to_match)
    trainer.model.config.save_pretrained(output_dir)
    current_folder = output_dir.split("/")[-1]
    parent_folder = os.path.dirname(output_dir)
    if trainer.args.local_rank == 0 or trainer.args.local_rank == -1:
        if current_folder.startswith("checkpoint-"):
            mm_projector_folder = os.path.join(parent_folder, "mm_projector")
            os.makedirs(mm_projector_folder, exist_ok=True)
            torch.save(weight_to_save, os.path.join(mm_projector_folder, f"{current_folder}.bin"))
        else:
            torch.save(weight_to_save, os.path.join(output_dir, f"mm_projector.bin"))

    keys_to_match = ["gen_projector"]
    if getattr(trainer.args, "use_im_start_end", False):
        keys_to_match.extend(["embed_tokens", "embed_in"])
    weight_to_save = get_mm_adapter_state_maybe_zero_3(trainer.model.named_parameters(), keys_to_match)
    trainer.model.config.save_pretrained(output_dir)
    current_folder = output_dir.split("/")[-1]
    parent_folder = os.path.dirname(output_dir)
    if trainer.args.local_rank == 0 or trainer.args.local_rank == -1:
        if current_folder.startswith("checkpoint-"):
            mm_projector_folder = os.path.join(parent_folder, "gen_projector")
            os.makedirs(mm_projector_folder, exist_ok=True)
            torch.save(weight_to_save, os.path.join(mm_projector_folder, f"{current_folder}.bin"))
        else:
            torch.save(weight_to_save, os.path.join(output_dir, f"gen_projector.bin"))

    if trainer.deepspeed:
        torch.cuda.synchronize()
        trainer.save_model(output_dir)
        return
    state_dict = trainer.model.state_dict()
    if trainer.args.should_save:
        cpu_state_dict = {key: value.cpu() for key, value in state_dict.items()}
        del state_dict
        trainer._save(output_dir, state_dict=cpu_state_dict)


def smart_tokenizer_and_embedding_resize(special_tokens_dict, tokenizer, model):
    num_new_tokens = tokenizer.add_special_tokens(special_tokens_dict)
    model.resize_token_embeddings(len(tokenizer))
    if num_new_tokens > 0:
        input_embeddings = model.get_input_embeddings().weight.data
        input_embeddings_avg = input_embeddings[:-num_new_tokens].mean(dim=0, keepdim=True)
        input_embeddings[-num_new_tokens:] = input_embeddings_avg


def preprocess_qwen_editing(sources, tokenizer: transformers.PreTrainedTokenizer, system_message: str = "You are a helpful assistant.") -> Dict:
    """Tokenize editing conversations to match conv_qwen_2 format at inference.
    
    Produces: <|im_start|>system\\n{sys}<|im_end|>\\n<|im_start|>user\\n{msg}<|im_end|>\\n<|im_start|>assistant\\n{msg}<|im_end|>\\n
    Handles <image> -> IMAGE_TOKEN_INDEX via tokenizer_image_token.
    """
    roles = {"human": "user", "gpt": "assistant"}
    ignore_index = IGNORE_INDEX
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    nl_ids = tokenizer.encode("\n", add_special_tokens=False)

    input_ids_list = []
    labels_list = []

    for i, source in enumerate(sources):
        if not isinstance(source, list):
            continue

        tokens = []
        labels = []

        # System message: <|im_start|>system\n{system_message}<|im_end|>\n
        sys_text = f'<|im_start|>system\n{system_message}'
        sys_ids = tokenizer.encode(sys_text, add_special_tokens=False)
        tokens.extend(sys_ids)
        tokens.append(im_end_id)
        tokens.extend(nl_ids)
        labels.extend([ignore_index] * (len(sys_ids) + 1 + len(nl_ids)))

        for msg in source:
            role = roles.get(msg["from"], msg["from"])
            text = f'<|im_start|>{role}\n{msg["value"]}'

            if "<image>" in text:
                msg_ids = tokenizer_image_token(text, tokenizer)
            else:
                msg_ids = tokenizer.encode(text, add_special_tokens=False)

            tokens.extend(msg_ids)

            if msg["from"] == "human":
                # User turn: all ignored, including <|im_end|>\n
                labels.extend([ignore_index] * len(msg_ids))
                tokens.append(im_end_id)
                tokens.extend(nl_ids)
                labels.extend([ignore_index] * (1 + len(nl_ids)))
            else:
                # Assistant turn: content is supervised, plus <|im_end|>\n
                labels.extend(msg_ids)
                tokens.append(im_end_id)
                tokens.extend(nl_ids)
                labels.append(im_end_id)
                labels.extend(nl_ids)

        input_ids_list.append(torch.tensor(tokens, dtype=torch.long))
        labels_list.append(torch.tensor(labels, dtype=torch.long))

    input_ids = torch.stack(input_ids_list, dim=0)
    labels = torch.stack(labels_list, dim=0)
    return dict(input_ids=input_ids, labels=labels)


EDITING_SYSTEM_PROMPT = (
    "Describe the key features of the input image (color, shape, size, texture, objects, background), "
    "then explain how the user's text instruction should alter or modify the image. "
    "Generate a new image that meets the user's requirements while maintaining consistency "
    "with the original input where appropriate."
)


class LazySupervisedEditingDataset(Dataset):
    """Dataset for image editing SFT. Loads JSONL data with input/output image pairs."""

    def __init__(self, data_path, tokenizer, data_args):
        super(LazySupervisedEditingDataset, self).__init__()
        self.data_args = data_args
        self.tokenizer = tokenizer
        self.tokenizer.model_max_length = self.data_args.tokenizer_max_length

        json_dir = os.path.join(self.data_args.image_folder, "json")
        jsonl_files = glob.glob(os.path.join(json_dir, "*.jsonl"))
        if not jsonl_files:
            raise ValueError(f"No JSONL files found in {json_dir}")

        list_data_dict = []
        for jsonl_file in jsonl_files:
            with open(jsonl_file, "r") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        list_data_dict.append(json.loads(line))

        random.shuffle(list_data_dict)
        rank0_print(f"Total number of editing training instances: {len(list_data_dict)}")
        self.list_data_dict = list_data_dict

    def __len__(self):
        return len(self.list_data_dict)

    @property
    def lengths(self):
        return [len(s.get("instruction", "").split()) + 128 for s in self.list_data_dict]

    @property
    def modality_lengths(self):
        return [len(s.get("instruction", "").split()) for s in self.list_data_dict]

    def _safe_img_process(self, imgs):
        try:
            out = []
            for img in imgs:
                ori_h, ori_w = img.height, img.width
                closest_size = [int(x) for x in self.data_args.aspect_ratio_size]
                if closest_size[0] / ori_h > closest_size[1] / ori_w:
                    resize_size = closest_size[0], int(ori_w * closest_size[0] / ori_h)
                else:
                    resize_size = int(ori_h * closest_size[1] / ori_w), closest_size[1]
                transform = T.Compose([
                    T.Lambda(lambda img: img.convert("RGB")),
                    T.Resize(resize_size, interpolation=InterpolationMode.BICUBIC),
                    T.CenterCrop(closest_size),
                    T.ToTensor(),
                    T.Normalize([0.5], [0.5]),
                ])
                out.append(transform(img))
            return out
        except Exception as e:
            print(f"Corrupted image during processing: {e}")
            return None

    def _compute_edit_mask(self, input_image, output_image, latent_size=32, tolerance=30, dilation_kernel=5, min_component_area=100):
        """Compute foreground-emphasis mask following DreamLite Section 3.2.2."""
        import cv2
        target_size = (latent_size * 16, latent_size * 16)
        src = np.array(input_image.resize(target_size, Image.BILINEAR))
        tgt = np.array(output_image.resize(target_size, Image.BILINEAR))

        diff = np.abs(src.astype(np.float32) - tgt.astype(np.float32))
        diff_gray = diff.mean(axis=2)
        binary_mask = (diff_gray > tolerance).astype(np.uint8)

        kernel = np.ones((dilation_kernel, dilation_kernel), np.uint8)
        dilated = cv2.dilate(binary_mask, kernel, iterations=1)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(dilated, connectivity=8)
        filtered = np.zeros_like(dilated)
        for label_id in range(1, num_labels):
            if stats[label_id, cv2.CC_STAT_AREA] >= min_component_area:
                filtered[labels == label_id] = 1

        mask_tensor = torch.from_numpy(filtered).float().unsqueeze(0).unsqueeze(0)
        latent_mask = torch.nn.functional.max_pool2d(mask_tensor, kernel_size=16)
        latent_mask = latent_mask.squeeze(0)

        A_total = latent_size * latent_size
        A_edit = latent_mask.sum().item()

        if A_edit == 0 or A_edit > 0.5 * A_total:
            return None

        ratio = A_total / max(A_edit, 1.0)
        weight = math.log2(ratio) + 1.0

        loss_mask = torch.ones_like(latent_mask)
        loss_mask[latent_mask > 0] = weight
        return loss_mask

    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        while True:
            try:
                sources = self.list_data_dict[i]
                instruction = sources["instruction"]
                user_prompt = f"Please edit the provided image according to the following description: {instruction}"

                image_folder = "/".join(self.data_args.image_folder.split("/")[:-1])
                input_image_path = os.path.join(image_folder, sources["input_images"][0])
                input_image = Image.open(input_image_path).convert("RGB")

                output_image_path = os.path.join(image_folder, sources["output_image"])
                output_image = Image.open(output_image_path).convert("RGB")

                sources_conv = [
                    {"from": "human", "value": f"<image>\n{user_prompt}"},
                    {"from": "gpt", "value": "<image>"},
                ]

                prompt_tokens = self.tokenizer.encode(user_prompt, add_special_tokens=True)
                if len(prompt_tokens) > 512:
                    i = random.randint(0, len(self.list_data_dict) - 1)
                    continue

                # Process output image (target for VAE)
                processed_gen_images = self._safe_img_process([output_image])
                if processed_gen_images is None:
                    i = random.randint(0, len(self.list_data_dict) - 1)
                    continue

                # Process source image for VAE (in-context conditioning latent)
                processed_src_images = self._safe_img_process([input_image])
                if processed_src_images is None:
                    i = random.randint(0, len(self.list_data_dict) - 1)
                    continue

                # Process input image for vision tower (understanding)
                from mobileo.mm_utils import process_images
                und_pixel_values = process_images([input_image], self.data_args.image_processor, self.data_args)
                if isinstance(und_pixel_values, list):
                    und_pixel_values = und_pixel_values[0]
                else:
                    und_pixel_values = und_pixel_values.squeeze(0)

                # Tokenize
                data_dict = preprocess_qwen_editing(
                    [sources_conv], self.tokenizer,
                    system_message=EDITING_SYSTEM_PROMPT,
                )
                if isinstance(i, int):
                    data_dict = dict(input_ids=data_dict["input_ids"][0], labels=data_dict["labels"][0])

                data_dict["gen_image"] = processed_gen_images[0]
                data_dict["src_gen_image"] = processed_src_images[0]
                data_dict["und_image"] = und_pixel_values
                data_dict["edit_mask"] = self._compute_edit_mask(input_image, output_image)
                return data_dict
            except Exception as e:
                print(f"[WARN] Skipping corrupted editing sample {i}: {e}")
                traceback.print_exc()
                i = random.randint(0, len(self.list_data_dict) - 1)
                continue


@dataclass
class DataCollatorForSupervisedDataset(object):
    tokenizer: transformers.PreTrainedTokenizer

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        input_ids, labels = tuple([instance[key] for instance in instances] for key in ("input_ids", "labels"))
        input_ids = torch.nn.utils.rnn.pad_sequence(input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id)
        labels = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=IGNORE_INDEX)
        input_ids = input_ids[:, :self.tokenizer.model_max_length]
        labels = labels[:, :self.tokenizer.model_max_length]
        attention_mask = input_ids.ne(self.tokenizer.pad_token_id)
        batch = dict(input_ids=input_ids, labels=labels, attention_mask=attention_mask)

        # Gen images (target)
        batch_gen_images = [inst["gen_image"] for inst in instances if "gen_image" in inst]
        if len(batch_gen_images) > 0:
            batch["gen_image"] = torch.stack([img.unsqueeze(0) if img.dim() == 3 else img for img in batch_gen_images], dim=0)
            if batch["gen_image"].dim() == 5:
                batch["gen_image"] = batch["gen_image"].squeeze(1)
        else:
            batch["gen_image"] = None

        # Source gen images (for VAE in-context conditioning)
        batch_src_gen_images = [inst["src_gen_image"] for inst in instances if "src_gen_image" in inst]
        if len(batch_src_gen_images) > 0:
            batch["src_gen_image"] = torch.stack(batch_src_gen_images, dim=0)
        else:
            batch["src_gen_image"] = None

        # Understanding images (for vision tower)
        batch_und_images = [inst["und_image"] for inst in instances if "und_image" in inst]
        if len(batch_und_images) > 0:
            if all(x.shape == batch_und_images[0].shape for x in batch_und_images):
                batch["und_image"] = torch.stack(batch_und_images)
            else:
                batch["und_image"] = batch_und_images
        else:
            batch["und_image"] = None

        # Edit masks
        batch_edit_masks = [inst["edit_mask"] for inst in instances if "edit_mask" in inst and inst["edit_mask"] is not None]
        if len(batch_edit_masks) > 0 and len(batch_edit_masks) == len(instances):
            batch["edit_mask"] = torch.stack(batch_edit_masks, dim=0)
        else:
            batch["edit_mask"] = None

        return batch


def make_supervised_data_module(tokenizer, data_args):
    train_dataset = LazySupervisedEditingDataset(tokenizer=tokenizer, data_path=data_args.data_path, data_args=data_args)
    data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
    return dict(train_dataset=train_dataset, eval_dataset=None, data_collator=data_collator)


def train(attn_implementation=None):
    global local_rank

    parser = transformers.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    training_args.lr_scheduler_kwargs['min_lr'] = training_args.min_lr

    local_rank = training_args.local_rank
    compute_dtype = torch.float16 if training_args.fp16 else (torch.bfloat16 if training_args.bf16 else torch.float32)

    bnb_model_from_pretrained_args = {}
    if training_args.bits in [4, 8]:
        from transformers import BitsAndBytesConfig
        bnb_model_from_pretrained_args.update(dict(
            device_map={"": training_args.device},
            load_in_4bit=training_args.bits == 4,
            load_in_8bit=training_args.bits == 8,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=training_args.bits == 4,
                load_in_8bit=training_args.bits == 8,
                llm_int8_skip_modules=["mm_projector"],
                llm_int8_threshold=6.0,
                llm_int8_has_fp16_weight=False,
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=training_args.double_quant,
                bnb_4bit_quant_type=training_args.quant_type,
            ),
        ))

    model = mobileoFastEditForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
        torch_dtype=(torch.bfloat16 if training_args.bf16 else None),
        **bnb_model_from_pretrained_args,
    )

    model.config.use_cache = False

    if training_args.gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        else:
            def make_inputs_require_grad(module, input, output):
                output.requires_grad_(True)
            model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)

    try:
        tokenizer = AutoProcessor.from_pretrained(model_args.model_name_or_path).tokenizer
    except Exception:
        tokenizer = AutoProcessor.from_pretrained(model_args.model_name_or_path)

    tokenizer.model_max_length = training_args.model_max_length

    if tokenizer.pad_token is None:
        smart_tokenizer_and_embedding_resize(
            special_tokens_dict=dict(pad_token="<pad>", additional_special_tokens=["[IMG]", "[/IMG]", "<image>"]),
            tokenizer=tokenizer, model=model,
        )
    elif "<image>" not in tokenizer.get_added_vocab():
        smart_tokenizer_and_embedding_resize(
            special_tokens_dict=dict(additional_special_tokens=["[IMG]", "[/IMG]", "<image>"]),
            tokenizer=tokenizer, model=model,
        )

    if model_args.version in conversation_lib.conv_templates:
        conversation_lib.default_conversation = conversation_lib.conv_templates[model_args.version]
    else:
        conversation_lib.default_conversation = conversation_lib.conv_templates["llama3"]

    # Freeze everything first
    for p in model.get_model().parameters():
        p.requires_grad = False
    for p in model.lm_head.parameters():
        p.requires_grad = False
    for p in model.get_model().embed_tokens.parameters():
        p.requires_grad = False
    for p in model.get_model().get_vision_tower().parameters():
        p.requires_grad = False

    model.get_model().initialize_vision_modules(model_args=model_args, fsdp=training_args.fsdp)
    image_processor = model.get_model().get_vision_tower().image_processor
    data_args.gen_image_processor = image_processor
    data_args.image_processor = image_processor
    data_args.is_multimodal = True

    model.config.image_aspect_ratio = data_args.image_aspect_ratio
    model.config.tokenizer_padding_side = tokenizer.padding_side
    model.config.tokenizer_model_max_length = tokenizer.model_max_length
    model.config.tune_mm_mlp_adapter = training_args.tune_mm_mlp_adapter = model_args.tune_mm_mlp_adapter
    model.config.freeze_mm_mlp_adapter = training_args.freeze_mm_mlp_adapter

    total_params = sum(p.numel() for p in model.get_model().parameters())
    trainable_params = sum(p.numel() for p in model.get_model().parameters() if p.requires_grad)
    print(f"Total parameters: {total_params}")
    print(f"Trainable parameters: {trainable_params}")

    model.config.mm_use_im_start_end = data_args.mm_use_im_start_end = model_args.mm_use_im_start_end
    model.config.mm_projector_lr = training_args.mm_projector_lr
    training_args.use_im_start_end = model_args.mm_use_im_start_end
    model.config.mm_use_im_patch_token = model_args.mm_use_im_patch_token
    model.initialize_vision_tokenizer(model_args, tokenizer=tokenizer)
    model.config.pad_token_id = tokenizer.pad_token_id

    data_module = make_supervised_data_module(tokenizer=tokenizer, data_args=data_args)

    trainer = mobileoTrainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        callbacks=[MobileConditioningCallback(total_epochs=int(training_args.num_train_epochs))],
        **data_module,
    )

    from tabulate import tabulate
    if trainer.is_world_process_zero():
        stat = []
        for idx, (n, p) in enumerate(trainer.model.named_parameters()):
            stat.append([idx, n, p.shape, p.requires_grad])
        print(tabulate(stat, headers=["idx", "name", "shape", "trainable"]))

    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()
    trainer.save_state()

    model.config.use_cache = True
    safe_save_model_for_hf_trainer(
        trainer=trainer,
        output_dir=training_args.output_dir,
        vision_tower=model_args.vision_tower,
    )


if __name__ == "__main__":
    train()