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
from mobileo.model import mobileoMiniSFTForCausalLM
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

warnings.filterwarnings("ignore", message="Plan failed with a CuDNNError")
warnings.filterwarnings("ignore", message=".*copying from a non-meta parameter.*")

ImageFile.LOAD_TRUNCATED_IMAGES = True

set_verbosity_info()
tf_logging.set_verbosity_info()

local_rank = None

class MobileConditioningCallback(TrainerCallback):
    def __init__(self, total_epochs):
        self.total_epochs = total_epochs
        rank0_print(f"\n{'=' * 70}")
        rank0_print(f"MobileConditioningCallback initialized for {total_epochs} epochs")
        rank0_print(f"{'=' * 70}\n")

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        if self.total_epochs is None:
            self.total_epochs = int(args.num_train_epochs)
    def _log_metrics(self, model, epoch, metrics):
        """
        Pretty print metrics with both raw and normalized weights.
        
        Args:
            model: The model (already unwrapped)
            epoch: Current epoch (0-indexed)
            metrics: Dictionary with temperature and layer_weights
        """
        rank0_print("\n" + "="*70)
        rank0_print(f"[Mobile Conditioning] Epoch {epoch + 1}/{self.total_epochs}")
        rank0_print("="*70)
        
        # Temperature
        temp = metrics.get('temperature', 0)
        rank0_print(f"Temperature: {temp:.4f}")
        
        # Get RAW learnable weights
        try:
            connector = model.get_model().diffusion_connector if hasattr(model, 'get_model') else model.diffusion_connector
            raw_weights = connector.fusion.layer_weights.data.cpu()
            self._last_raw_weights = raw_weights.clone()
            
        except Exception as e:
            rank0_print(f"   Error getting raw weights: {e}")

    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        """Called at the end of each epoch."""

        if model is None:
            rank0_print("ERROR: Model is None in callback!")
            return

        epoch = int(state.epoch) - 1  # Convert to 0-indexed

        # Unwrap model (critical for distributed training!)
        if hasattr(model, 'module'):
            actual_model = model.module
            rank0_print(f"✓ Unwrapped model.module")
        else:
            actual_model = model
            rank0_print(f"✓ Using model directly")

        # Check if method exists
        if not hasattr(actual_model, 'anneal_conditioning_temperature'):
            rank0_print(f"ERROR: Model doesn't have anneal_conditioning_temperature method!")
            rank0_print(f"   Model type: {type(actual_model)}")
            rank0_print(f"   Available methods: {[m for m in dir(actual_model) if not m.startswith('_')][:10]}")
            return

class MobileConditioningCallback_(TrainerCallback):
    """Callback for temperature annealing in Mobile Conditioning Projector."""
    
    def __init__(self, total_epochs=None):
        self.total_epochs = total_epochs
    
    def on_train_begin(self, args, state, control, model=None, **kwargs):
        if self.total_epochs is None:
            self.total_epochs = int(args.num_train_epochs)
        if state.is_world_process_zero:
            rank0_print(f"\n{'='*70}")
            rank0_print(f"Mobile Conditioning: Will anneal temperature over {self.total_epochs} epochs")
            rank0_print(f"{'='*70}\n")
    
    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        if model is None:
            return
        
        epoch = int(state.epoch) - 1  # state.epoch is 1-indexed
        actual_model = model.module if hasattr(model, 'module') else model
        
        if hasattr(actual_model, 'anneal_conditioning_temperature'):
            metrics = actual_model.anneal_conditioning_temperature(epoch, self.total_epochs)
            
            if state.is_world_process_zero and metrics is not None:
                temp = metrics.get('temperature')
                weights = metrics.get('layer_weights')
                
                rank0_print(f"\n{'─'*70}")
                rank0_print(f"Mobile Conditioning - Epoch {epoch + 1}/{self.total_epochs}")
                rank0_print(f"{'─'*70}")
                rank0_print(f"Temperature: {temp:.4f}")
                
                if weights:
                    rank0_print("Layer Importance:")
                    for i, w in enumerate(weights):
                        bar = "█" * int(w * 50)
                        rank0_print(f"  Layer {21+i}: {w:.4f} {bar}")
                rank0_print(f"{'─'*70}\n")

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
    mm_vision_select_layer: Optional[int] = field(default=-1)  # default to the last layer
    pretrain_mm_mlp_adapter: Optional[str] = field(default=None)
    pretrain_gen_mlp_adapter: Optional[str] = field(default=None)
    vision_tower_pretrained: Optional[str] = field(default=None)
    mm_projector_type: Optional[str] = field(default="linear")
    mcp_transformer_layers: Optional[int] = field(default=2)
    mm_use_im_start_end: bool = field(default=False)
    mm_use_im_patch_token: bool = field(default=True)
    mm_patch_merge_type: Optional[str] = field(default="flat")
    mm_vision_select_feature: Optional[str] = field(default="patch")
    diffusion_name_or_path: Optional[str] = field(default="Efficient-Large-Model/Sana_600M_512px_diffusers")
    vlm_num_layers: Optional[int] = field(default=4)
    is_train: bool = field(default=False)
    freeze_dit: bool = field(default=False, metadata={"help": "Train the connector only, keeping the pretrained SANA DiT frozen."})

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
    aspect_ratio_size: List[float] = field(default_factory=lambda: [512.0, 512.0], metadata={"help": "Resolution for aspect ratio."},)
    tokenizer_max_length: int = field(default=512)
    task_type: str = field(default="generation", metadata={"help": "Task type: 'generation' or 'editing'."})
    sharegpt4o_folder: Optional[str] = field(default=None, metadata={"help": "Path to sharegpt4o tar folder."})
    gen_data_folder: Optional[str] = field(default=None, metadata={"help": "Path to generation webdataset tars for mixed training."})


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
    double_quant: bool = field(
        default=True,
        metadata={"help": "Compress the quantization statistics through double quantization."},
    )
    quant_type: str = field(
        default="nf4",
        metadata={"help": "Quantization data type to use. Should be one of `fp4` or `nf4`."},
    )
    bits: int = field(default=16, metadata={"help": "How many bits to use."})
    lora_enable: bool = False
    lora_r: int = 64
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_weight_path: str = ""
    lora_bias: str = "none"
    mm_projector_lr: Optional[float] = None
    group_by_modality_length: bool = field(default=False)
    ddp_find_unused_parameters: bool = True
    min_lr: float = field(default=1e-6, metadata={"help": "Minimum learning rate for cosine scheduler."})
    sample_every_steps: int = field(default=500, metadata={"help": "Log generated image samples to wandb every N steps."})
    fid_jsonl: str = field(default="", metadata={"help": "JSONL written by eval/fid_watcher.py. Values are forwarded to wandb. Empty disables."})
    benchmark_every_steps: int = field(default=0, metadata={"help": "Run GenEval/DPG-Bench inside the training loop every N steps. 0 disables."})
    benchmark_geneval: bool = field(default=True, metadata={"help": "Include GenEval in the in-loop benchmark."})
    benchmark_dpg: bool = field(default=True, metadata={"help": "Include DPG-Bench in the in-loop benchmark."})
    benchmark_cfg: float = field(default=1.0, metadata={"help": "Guidance scale for benchmark generation."})
    benchmark_shift: float = field(default=3.0, metadata={"help": "Flow-matching shift for benchmark generation."})
    benchmark_num_steps: int = field(default=20, metadata={"help": "Diffusion steps for benchmark generation."})
    benchmark_keep_images: bool = field(default=False, metadata={"help": "Keep generated benchmark images instead of deleting them."})
    geneval_python: str = field(default="/data/fast4/conda/envs/geneval/bin/python", metadata={"help": "Interpreter with mmdet 2.11 for the GenEval scorer."})
    dpg_python: str = field(default="/data/fast0/users/ahmed_heakl/conda_envs/dpg/bin/python", metadata={"help": "Interpreter with modelscope+mplug for the DPG scorer."})
    lr_scheduler_kwargs: dict = field(default_factory=lambda: {'min_lr':1e-6})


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
            torch.save(
                weight_to_save,
                os.path.join(mm_projector_folder, f"{current_folder}.bin"),
            )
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
            torch.save(
                weight_to_save,
                os.path.join(mm_projector_folder, f"{current_folder}.bin"),
            )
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
        trainer._save(output_dir, state_dict=cpu_state_dict)  # noqa


def smart_tokenizer_and_embedding_resize(
    special_tokens_dict: Dict,
    tokenizer: transformers.PreTrainedTokenizer,
    model: transformers.PreTrainedModel,
):


    num_new_tokens = tokenizer.add_special_tokens(special_tokens_dict)
    model.resize_token_embeddings(len(tokenizer))

    if num_new_tokens > 0:
        input_embeddings = model.get_input_embeddings().weight.data
        input_embeddings_avg = input_embeddings[:-num_new_tokens].mean(dim=0, keepdim=True)
        input_embeddings[-num_new_tokens:] = input_embeddings_avg




def preprocess_multimodal(sources: Sequence[str], data_args: DataArguments) -> Dict:
    is_multimodal = data_args.is_multimodal
    if not is_multimodal: return sources
    gen_placeholder = ""
    inst_type = None
    for source in sources:  # [instance]
        for sentence in source:
            sentence["value"] = sentence["value"].replace(DEFAULT_IMAGE_TOKEN, gen_placeholder).strip()
            inst_type = "gen"
    return sources, inst_type




def preprocess_qwen_editing(sources, tokenizer: transformers.PreTrainedTokenizer, system_message: str = "You are a helpful assistant.") -> Dict:
    """Tokenize editing conversations, replacing <image> with IMAGE_TOKEN_INDEX."""
    roles = {"human": "user", "gpt": "assistant"}
    ignore_index = IGNORE_INDEX
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    eol_id = 198  # newline token

    input_ids_list = []
    labels_list = []

    for i, source in enumerate(sources):
        if not isinstance(source, list):
            continue

        tokens = []
        labels = []

        # System message
        sys_text = f'<|im_start|>system\n{system_message}'
        sys_ids = tokenizer.encode(sys_text, add_special_tokens=False)
        tokens.extend(sys_ids)
        tokens.append(im_end_id)
        tokens.append(eol_id)
        labels.extend([ignore_index] * (len(sys_ids) + 2))

        for msg in source:
            role = roles.get(msg["from"], msg["from"])
            text = f'<|im_start|>{role}\n{msg["value"]}'

            if "<image>" in text:
                # Handle <image> token: split and replace with IMAGE_TOKEN_INDEX
                msg_ids = tokenizer_image_token(text, tokenizer)
            else:
                msg_ids = tokenizer.encode(text, add_special_tokens=False)

            tokens.extend(msg_ids)
            if msg["from"] == "human":
                labels.extend([ignore_index] * len(msg_ids))
            else:
                labels.extend(msg_ids)

            if msg["from"] != "human":
                tokens.append(im_end_id)
                tokens.append(eol_id)
                labels.append(im_end_id)
                labels.append(eol_id)

        input_ids_list.append(torch.tensor(tokens, dtype=torch.long))
        labels_list.append(torch.tensor(labels, dtype=torch.long))

    input_ids = torch.stack(input_ids_list, dim=0)
    labels = torch.stack(labels_list, dim=0)
    return dict(input_ids=input_ids, labels=labels)


def preprocess_qwen(sources, tokenizer: transformers.PreTrainedTokenizer, has_image: bool = False, max_len=2048, system_message: str = "You are a helpful assistant.") -> Dict:
    roles = {"human": "user", "gpt": "assistant"}

    tokenizer = copy.deepcopy(tokenizer)
    chat_template = "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
    tokenizer.chat_template = chat_template

    # Apply prompt templates
    input_ids, targets = [], []
    for i, source in enumerate(sources):
        if roles[source[0]["from"]] != roles["human"]:
            source = source[1:]

        input_id, target = [], []

        # New version, use apply chat template
        # Build system message for each sentence
        input_id += tokenizer.apply_chat_template([{"role" : "system", "content" : system_message}], tokenize=True, return_dict=False)
        target += [IGNORE_INDEX] * len(input_id)

        for conv in source:
            try:
                role = conv["role"]
                content = conv["content"]
            except:
                role = conv["from"]
                content = conv["value"]

            role =  roles.get(role, role)
            
            conv = [{"role" : role, "content" : content}]
            encode_id = tokenizer.apply_chat_template(conv, tokenize=True, return_dict=False)
            input_id += encode_id
            if role in ["user", "system"]:
                target += [IGNORE_INDEX] * len(encode_id)
            else:
                target += encode_id
        

                    
        assert len(input_id) == len(target), f"{len(input_id)} != {len(target)}"

        input_ids.append(input_id)
        targets.append(target)
    input_ids = torch.tensor(input_ids, dtype=torch.long)
    targets = torch.tensor(targets, dtype=torch.long)

    return dict(
        input_ids=input_ids,  # tensor(bs x seq_len)
        labels=targets,  # tensor(bs x seq_len)
    )

def get_closest_ratio(height: float, width: float, ratio: List[float]):
    aspect_ratio = height / width
    closest_ratio = "1.0" #min(ratios.keys(), key=lambda ratio: abs(float(ratio) - aspect_ratio))
    return ratio, float(closest_ratio)


def _load_single_tar(tar_file: str):
    """
    Load and process a single tar file. Runs in an independent process.
    """
    try:
        # Load within a single process, num_proc=1 to prevent conflicts with the outer process pool
        ds = load_dataset("webdataset", data_files=[tar_file], split="train", num_proc=1)

        if "jpg" in ds.column_names:
            key_name = "jpg"
        elif "png" in ds.column_names:
            key_name = "png"
        elif "image" in ds.column_names:
            key_name = None  # Already named image, no need to rename
        else:
            rank0_print(f"ERROR: No image column found in {tar_file}! Available columns: {ds.column_names}")
            return None
        # Unify image column name
        if key_name:
            ds = ds.rename_column(key_name, "image")

        # Remove unnecessary columns at the tar level to save memory and avoid schema conflicts during concatenate
        cols_to_keep = {"image", "txt", "id"}
        cols_to_remove = [col for col in ds.column_names if col not in cols_to_keep]
        ds = ds.remove_columns(cols_to_remove)

        # Add metadata columns
        ds = ds.add_column("type", len(ds) * ["T2I"])
        ds = ds.add_column("image_path", len(ds) * [None])
        return ds
    except Exception as e:
        rank0_print(f"ERROR: Read tar {tar_file} failed! Error: {e}")
        return None


def _load_webdatasets(imge_folders_str: str, max_workers=8):
    from pathlib import Path
    from multiprocessing import Pool

    image_folders = [Path(folder.strip()) for folder in imge_folders_str.split(",")]

    all_tar_files = []

    # Step 1: Traverse all root directories and recursively collect all tar files using rglob
    rank0_print(f"\n{'=' * 60}")
    rank0_print("Collecting all tar files recursively...")

    for folder in image_folders:
        if not folder.exists() or not folder.is_dir():
            rank0_print(f"Warning: Directory not found or is not a dir: {folder}")
            continue

        tars = [str(p) for p in folder.rglob("*.tar") if p.is_file()]
        if tars:
            all_tar_files.extend(tars)
            rank0_print(f"  → Found {len(tars)} tar files in {folder}")
        else:
            rank0_print(f"  → Warning: No tar files found in {folder}")

    if not all_tar_files:
        raise ValueError("No tar files found in any of the provided folders!")

    rank0_print(f"{'=' * 60}\nTotal {len(all_tar_files)} tar files to load with {max_workers} workers.")

    valid_datasets = []

    # Step 2: Use a process pool to uniformly load all collected tar files in parallel
    with Pool(processes=max_workers) as pool:
        # imap_unordered is the fastest for stateless concatenation
        for i, ds in enumerate(pool.imap_unordered(_load_single_tar, all_tar_files), 1):
            if ds is not None:
                valid_datasets.append(ds)

            # Print progress in real-time
            if i % 10 == 0 or i == len(all_tar_files):
                print(f"  → Processed {i}/{len(all_tar_files)} files")
    if not valid_datasets:
        raise ValueError("All tar files failed to load!")

    # Step 3: Perform one final Concatenate
    rank0_print(f"\n{'=' * 60}")
    rank0_print(f"Final Concatenation of {len(valid_datasets)} datasets...")

    # Concatenate all datasets
    if len(valid_datasets) > 1:
        rank0_print(f"\n{'=' * 60}")
        rank0_print(f"Concatenating {len(valid_datasets)} datasets...")
        rank0_print(f"{'=' * 60}")

        # Verify all datasets have the same columns before concatenating
        first_columns = set(valid_datasets[0].column_names)
        for i, ds in enumerate(valid_datasets):
            rank0_print(f"  Dataset {i + 1}: {len(ds)} samples, columns: {ds.column_names}")
            if set(ds.column_names) != first_columns:
                rank0_print("ERROR: Column mismatch detected!")
                rank0_print(f"  Expected: {first_columns}")
                rank0_print(f"  Got: {set(ds.column_names)}")
                raise ValueError(
                    f"Dataset {i + 1} has different columns than dataset 0!"
                )

        dataset = concatenate_datasets(valid_datasets)
        rank0_print(f"Successfully concatenated: {len(dataset)} total samples")
    else:
        dataset = valid_datasets[0]
        rank0_print(f"Single dataset loaded: {len(dataset)} samples")

    return dataset


class LazySupervisedMixDataset(Dataset):
    def __init__(
        self,
        data_path: str,
        tokenizer: transformers.PreTrainedTokenizer,
        data_args: DataArguments,
    ):
        super(LazySupervisedMixDataset, self).__init__()

        self.data_args = data_args
        list_data_dict = []

        ###################################### text to image #######################################

        list_data_dict = _load_webdatasets(self.data_args.image_folder, max_workers=8)

        # Shuffle after concatenation
        list_data_dict = list_data_dict.shuffle(seed=42)

        rank0_print(f"Total number of training instances: {len(list_data_dict)}")
        self.tokenizer = tokenizer
        self.tokenizer.model_max_length = self.data_args.tokenizer_max_length
        self.list_data_dict = list_data_dict
    
    def __len__(self):
        return len(self.list_data_dict)

    @property
    def lengths(self):
        length_list = []
        for sample in self.list_data_dict:
            img_tokens = 128 if "image" in sample else 0
            length_list.append(sum(len(conv["value"].split()) for conv in sample["conversations"]) + img_tokens)
        return length_list

    @property
    def modality_lengths(self):
        length_list = []
        for sample in self.list_data_dict:
            cur_len = sum(len(conv["value"].split()) for conv in sample["conversations"])
            cur_len = cur_len if "image" in sample else -cur_len
            length_list.append(cur_len)
        return length_list
    
    def _safe_img_process(self, imgs):
        try:
            out = []
            for img in imgs:
                ori_h, ori_w = img.height, img.width
                closest_size, closest_ratio = self.data_args.aspect_ratio_size, 1.0

                closest_size = [int(x) for x in closest_size]
                if closest_size[0] / ori_h > closest_size[1] / ori_w:
                    resize_size = closest_size[0], int(ori_w * closest_size[0] / ori_h)
                else:
                    resize_size = int(ori_h * closest_size[1] / ori_w), closest_size[1]
                transform = T.Compose([
                    T.Lambda(lambda img: img.convert("RGB")),
                    T.Resize(resize_size, interpolation=InterpolationMode.BICUBIC),  # Image.BICUBIC
                    T.CenterCrop(closest_size),
                    T.ToTensor(),
                    T.Normalize([0.5], [0.5]),
                    ])
                out.append(transform(img))
            return out
        except Exception as e:
            rank0_print(f"Corrupted image during processing: {e}")
            return None

    def __getitem__(self, i) -> Dict[str, torch.Tensor]:

        while True:
            try:
                sources = self.list_data_dict[i]
                prompt = f"Please generate image based on the following caption: {sources['txt']}"
                sources["conversations"] = [
                    {"from": "human", "value": prompt},
                    {"from": "gpt", "value": "<image>"},
                ]
                prompt_tokens = self.tokenizer.encode(prompt, add_special_tokens=True)
                if len(prompt_tokens) > 512:
                    rank0_print(f"[WARN] Skipping sample {i}: prompt has {len(prompt_tokens)} tokens (>512)")
                    i = random.randint(0, len(self.list_data_dict) - 1)
                    continue
                image_files = self.list_data_dict[i]["image"]
                if not isinstance(image_files, list):
                    image_files = [image_files]

                is_corrupt = False
                images = []
                for img in image_files:
                    img = img.convert("RGB")
                    images.append(img)      
        
                processed_images = self._safe_img_process(images)
                if processed_images is None:
                    rank0_print("Corrupted image during transform, picking new sample.")
                    i = random.randint(0, len(self.list_data_dict) - 1)
                    continue 
                # just replace <image> with "" in generation tasks
                sources, inst_type = preprocess_multimodal(copy.deepcopy([sources["conversations"]]), self.data_args)
                data_dict = preprocess_qwen(sources, self.tokenizer, has_image=("image" in self.list_data_dict[i]), system_message=GENERATION_SYSTEM_PROMPT)
                if isinstance(i, int):
                    data_dict = dict(input_ids=data_dict["input_ids"][0], labels=data_dict["labels"][0])

                data_dict["gen_image"] = processed_images[0]
                data_dict["ids"] = self.list_data_dict[i]["id"] if "id" in self.list_data_dict[i] else "unk"
                return data_dict
            except Exception as e:
                rank0_print(f"[WARN] Skipping corrupted sample {i}: {e}")
                i = random.randint(0, len(self.list_data_dict) - 1)
                continue


GENERATION_SYSTEM_PROMPT = (
    "Describe the image by detailing the color, quantity, text, shape, size, texture, "
    "spatial relationships of the objects and background: "
)

EDITING_SYSTEM_PROMPT = (
    "Describe the key features of the input image (color, shape, size, texture, objects, background), "
    "then explain how the user's text instruction should alter or modify the image. "
    "Generate a new image that meets the user's requirements while maintaining consistency "
    "with the original input where appropriate."
)

class LazySupervisedEditingDataset(Dataset):
    """Dataset for image editing SFT. Loads JSONL data with input/output image pairs."""

    def __init__(
        self,
        data_path: str,
        tokenizer: transformers.PreTrainedTokenizer,
        data_args: DataArguments,
    ):
        super(LazySupervisedEditingDataset, self).__init__()

        self.data_args = data_args
        self.tokenizer = tokenizer
        self.tokenizer.model_max_length = self.data_args.tokenizer_max_length

        # Load all JSONL files from image_folder/json/
        json_dir = os.path.join(self.data_args.image_folder, "json")
        jsonl_files = glob.glob(os.path.join(json_dir, "*.jsonl"))
        jsonl_files = [d for d in jsonl_files if "uniworld" not in d]
        rank0_print(f"Found {len(jsonl_files)} JSONL files in {json_dir}:\n{jsonl_files}")
        if not jsonl_files:
            raise ValueError(f"No JSONL files found in {json_dir}")

        list_data_dict = []
        for jsonl_file in jsonl_files:
            with open(jsonl_file, "r") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        list_data_dict.append(json.loads(line))

        # Load sharegpt4o if provided
        self.sharegpt4o_data = None
        if getattr(self.data_args, 'sharegpt4o_folder', None):
            from datasets import Features, Image as DSImage, Value
            tar_files = glob.glob(os.path.join(self.data_args.sharegpt4o_folder, "*.tar"))
            if tar_files:
                features = Features({
                    "und_image.jpg": DSImage(), "gen_image.png": DSImage(),
                    "gen_prompt.txt": Value("string"), "caption.txt": Value("string"),
                    "category.txt": Value("string"), "qna.txt": Value("string"),
                })
                sg4o = load_dataset("webdataset", data_files=tar_files, split="train", num_proc=1, features=features)
                sg4o = sg4o.rename_columns({
                    "und_image.jpg": "und_image", "gen_image.png": "gen_image",
                    "gen_prompt.txt": "gen_prompt", "caption.txt": "caption",
                    "category.txt": "category", "qna.txt": "qna",
                })
                sg4o = sg4o.add_column('type', len(sg4o) * ['DUAL_IMAGE'])
                keep = {"und_image", "gen_image", "gen_prompt", "caption", "category", "type"}
                sg4o = sg4o.remove_columns([c for c in sg4o.column_names if c not in keep])
                self.sharegpt4o_data = sg4o
                rank0_print(f"Loaded {len(sg4o)} sharegpt4o samples")

        # Load generation data for mixed training (prevent catastrophic forgetting)
        self.gen_data = None
        self._dummy_und = None
        if getattr(self.data_args, 'gen_data_folder', None):
            self.gen_data = _load_webdatasets(self.data_args.gen_data_folder, max_workers=8)
            self.gen_data = self.gen_data.shuffle(seed=42)
            rank0_print(f"Loaded {len(self.gen_data)} generation samples for mixed training")
            # Cache a dummy und_image (gen samples don't have input images)
            from mobileo.mm_utils import process_images
            dummy = Image.new("RGB", (256, 256), (0, 0, 0))
            self._dummy_und = process_images([dummy], self.data_args.image_processor, self.data_args)
            if isinstance(self._dummy_und, list):
                self._dummy_und = self._dummy_und[0]
            else:
                self._dummy_und = self._dummy_und.squeeze(0)

        self.sharegpt4o_offset = len(list_data_dict)
        self.gen_offset = self.sharegpt4o_offset + (len(self.sharegpt4o_data) if self.sharegpt4o_data else 0)
        random.shuffle(list_data_dict)
        rank0_print(f"Total editing instances: {len(list_data_dict)} JSONL + {len(self.sharegpt4o_data) if self.sharegpt4o_data else 0} sharegpt4o")
        self.list_data_dict = list_data_dict

    def __len__(self):
        n = len(self.list_data_dict)
        if self.sharegpt4o_data is not None:
            n += len(self.sharegpt4o_data)
        if self.gen_data is not None:
            n += len(self.gen_data)
        return n

    @property
    def lengths(self):
        length_list = []
        for sample in self.list_data_dict:
            length_list.append(len(sample.get("instruction", "").split()) + 128)
        return length_list

    @property
    def modality_lengths(self):
        length_list = []
        for sample in self.list_data_dict:
            cur_len = len(sample.get("instruction", "").split())
            length_list.append(cur_len)
        return length_list

    def _safe_img_process(self, imgs):
        try:
            out = []
            for img in imgs:
                ori_h, ori_w = img.height, img.width
                closest_size, closest_ratio = self.data_args.aspect_ratio_size, 1.0

                closest_size = [int(x) for x in closest_size]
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
            rank0_print(f"Corrupted image during processing: {e}")
            return None

    def _compute_edit_mask(self, input_image, output_image, latent_size=32, tolerance=30, dilation_kernel=5, min_component_area=100):
        """Compute foreground-emphasis mask following DreamLite Section 3.2.2.
        
        Steps:
        1. Pixel-wise differencing with tolerance threshold
        2. Dilation to reduce noise
        3. Connected component filtering to remove small artifacts
        4. Max-pool downsampling to latent resolution
        5. Log-weighted mask: w(x) = log2(A_total / A_edit) + 1
        
        Returns: [1, latent_size, latent_size] tensor with per-pixel loss weights.
                 Returns None for global edits (>50% of image edited) -> uniform weighting.
        """
        import cv2
        target_size = (latent_size * 16, latent_size * 16)  # pixel space aligned to latent grid

        src = np.array(input_image.resize(target_size, Image.BILINEAR))
        tgt = np.array(output_image.resize(target_size, Image.BILINEAR))

        # Step 1: Pixel-wise absolute difference with tolerance
        diff = np.abs(src.astype(np.float32) - tgt.astype(np.float32))
        diff_gray = diff.mean(axis=2)  # average across RGB
        binary_mask = (diff_gray > tolerance).astype(np.uint8)

        # Step 2: Dilation
        kernel = np.ones((dilation_kernel, dilation_kernel), np.uint8)
        dilated = cv2.dilate(binary_mask, kernel, iterations=1)

        # Step 3: Connected component filtering
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(dilated, connectivity=8)
        filtered = np.zeros_like(dilated)
        for label_id in range(1, num_labels):  # skip background (0)
            if stats[label_id, cv2.CC_STAT_AREA] >= min_component_area:
                filtered[labels == label_id] = 1

        # Step 4: Max-pool downsample to latent resolution
        mask_tensor = torch.from_numpy(filtered).float().unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
        latent_mask = torch.nn.functional.max_pool2d(mask_tensor, kernel_size=16)  # [1,1,latent_size,latent_size]
        latent_mask = latent_mask.squeeze(0)  # [1, latent_size, latent_size]

        # Compute edit area ratio
        A_total = latent_size * latent_size
        A_edit = latent_mask.sum().item()

        if A_edit == 0 or A_edit > 0.5 * A_total:
            # Global edit or no edit detected -> uniform weighting (return None)
            return None

        # Step 5: Log-weighted mask w(x) = log2(A_total / A_edit) + 1
        ratio = A_total / max(A_edit, 1.0)
        weight = math.log2(ratio) + 1.0

        # Background = 1.0, edited region = weight
        loss_mask = torch.ones_like(latent_mask)
        loss_mask[latent_mask > 0] = weight

        return loss_mask  # [1, latent_size, latent_size]

    def _getitem_sharegpt4o(self, i) -> Dict[str, torch.Tensor]:
        while True:
            try:
                sample = self.sharegpt4o_data[i]
                instruction = sample["gen_prompt"]
                user_prompt = f"Please edit the provided image according to the following description: {instruction}"

                input_image = sample["und_image"].convert("RGB")
                output_image = sample["gen_image"].convert("RGB")

                sources_conv = [
                    {"from": "human", "value": f"<image>\n{user_prompt}"},
                    {"from": "gpt", "value": "<image>"},
                ]

                prompt_tokens = self.tokenizer.encode(user_prompt, add_special_tokens=True)
                if len(prompt_tokens) > 512:
                    i = random.randint(0, len(self.sharegpt4o_data) - 1)
                    continue

                processed_gen_images = self._safe_img_process([output_image])
                if processed_gen_images is None:
                    i = random.randint(0, len(self.sharegpt4o_data) - 1)
                    continue

                from mobileo.mm_utils import process_images
                und_pixel_values = process_images([input_image], self.data_args.image_processor, self.data_args)
                if isinstance(und_pixel_values, list):
                    und_pixel_values = und_pixel_values[0]
                else:
                    und_pixel_values = und_pixel_values.squeeze(0)

                data_dict = preprocess_qwen_editing(
                    [sources_conv], self.tokenizer,
                    system_message=EDITING_SYSTEM_PROMPT,
                )
                if isinstance(i, int):
                    data_dict = dict(input_ids=data_dict["input_ids"][0], labels=data_dict["labels"][0])

                data_dict["gen_image"] = processed_gen_images[0]
                data_dict["und_image"] = und_pixel_values
                data_dict["ids"] = f"sharegpt4o_{i}"
                data_dict["edit_mask"] = self._compute_edit_mask(input_image, output_image)
                return data_dict
            except Exception as e:
                rank0_print(f"[WARN] Skipping sharegpt4o sample {i}: {e}")
                i = random.randint(0, len(self.sharegpt4o_data) - 1)
                continue

    def _getitem_gen(self, i) -> Dict[str, torch.Tensor]:
        """Generation sample: target image only, no input image understanding."""
        while True:
            try:
                sources = self.gen_data[i]
                prompt = f"Please generate image based on the following caption: {sources['txt']}"

                prompt_tokens = self.tokenizer.encode(prompt, add_special_tokens=True)
                if len(prompt_tokens) > 512:
                    i = random.randint(0, len(self.gen_data) - 1)
                    continue

                image = sources["image"]
                if not isinstance(image, list):
                    image = [image]
                images = [img.convert("RGB") for img in image]

                processed = self._safe_img_process(images)
                if processed is None:
                    i = random.randint(0, len(self.gen_data) - 1)
                    continue

                # No <image> in user prompt, empty assistant (no IMAGE_TOKEN_INDEX)
                sources_conv = [
                    {"from": "human", "value": prompt},
                    {"from": "gpt", "value": ""},
                ]

                data_dict = preprocess_qwen_editing(
                    [sources_conv], self.tokenizer,
                    system_message=GENERATION_SYSTEM_PROMPT,
                )
                data_dict = dict(input_ids=data_dict["input_ids"][0], labels=data_dict["labels"][0])

                data_dict["gen_image"] = processed[0]
                data_dict["und_image"] = self._dummy_und  # dummy: keeps batches uniform
                data_dict["ids"] = sources.get("id", f"gen_{i}")
                data_dict["edit_mask"] = None
                return data_dict
            except Exception as e:
                rank0_print(f"[WARN] Skipping gen sample {i}: {e}")
                i = random.randint(0, len(self.gen_data) - 1)
                continue

    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        from PIL import Image
        if self.gen_data is not None and i >= self.gen_offset:
            return self._getitem_gen(i - self.gen_offset)
        if self.sharegpt4o_data is not None and i >= self.sharegpt4o_offset:
            return self._getitem_sharegpt4o(i - self.sharegpt4o_offset)

        while True:
            try:
                sources = self.list_data_dict[i]
                instruction = sources["instruction"]

                # Build editing user prompt
                user_prompt = f"Please edit the provided image according to the following description: {instruction}"

                # Load input image (for understanding)
                image_folder = "/".join(self.data_args.image_folder.split("/")[:-1])
                input_image_path = os.path.join(image_folder, sources["input_images"][0])
                input_image = Image.open(input_image_path).convert("RGB")

                # Load output image (generation target)
                output_image_path = os.path.join(image_folder, sources["output_image"])
                output_image = Image.open(output_image_path).convert("RGB")

                # Build conversation: user prompt includes <image> token for the input image
                sources_conv = [
                    {"from": "human", "value": f"<image>\n{user_prompt}"},
                    {"from": "gpt", "value": "<image>"},
                ]

                prompt_tokens = self.tokenizer.encode(user_prompt, add_special_tokens=True)
                if len(prompt_tokens) > 512:
                    rank0_print(f"[WARN] Skipping editing sample {i}: prompt has {len(prompt_tokens)} tokens (>512)")
                    i = random.randint(0, len(self.list_data_dict) - 1)
                    continue

                # Process output image (gen target)
                processed_gen_images = self._safe_img_process([output_image])
                if processed_gen_images is None:
                    rank0_print("Corrupted output image during transform, picking new sample.")
                    i = random.randint(0, len(self.list_data_dict) - 1)
                    continue

                # Process input image (understanding) using vision tower processor
                from mobileo.mm_utils import process_images
                und_pixel_values = process_images([input_image], self.data_args.image_processor, self.data_args)
                if isinstance(und_pixel_values, list):
                    und_pixel_values = und_pixel_values[0]
                else:
                    und_pixel_values = und_pixel_values.squeeze(0)

                # Tokenize with <image> → IMAGE_TOKEN_INDEX handling
                data_dict = preprocess_qwen_editing(
                    [sources_conv], self.tokenizer,
                    system_message=EDITING_SYSTEM_PROMPT,
                )
                if isinstance(i, int):
                    data_dict = dict(input_ids=data_dict["input_ids"][0], labels=data_dict["labels"][0])

                data_dict["gen_image"] = processed_gen_images[0]
                data_dict["und_image"] = und_pixel_values
                data_dict["ids"] = sources.get("output_image", "unk")

                # Compute foreground-emphasis edit mask (DreamLite/UniWorld-V1 style)
                data_dict["edit_mask"] = self._compute_edit_mask(input_image, output_image)
                return data_dict
            except Exception as e:
                rank0_print(f"[WARN] Skipping corrupted editing sample {i}: {e}")
                i = random.randint(0, len(self.list_data_dict) - 1)
                continue

@dataclass
class DataCollatorForSupervisedDataset:
    tokenizer: transformers.PreTrainedTokenizer
 
    def __call__(self, instances: Sequence[Dict]) -> Dict[str, object]:
        # ---- text: pad input_ids / labels, build attention mask -------------
        input_ids = [inst["input_ids"] for inst in instances]
        labels = [inst["labels"] for inst in instances]
 
        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id
        )
        labels = torch.nn.utils.rnn.pad_sequence(
            labels, batch_first=True, padding_value=IGNORE_INDEX
        )
 
        max_len = getattr(self.tokenizer, "model_max_length", None)
        if max_len is not None and input_ids.shape[1] > max_len:
            input_ids = input_ids[:, :max_len]
            labels = labels[:, :max_len]
 
        attention_mask = input_ids.ne(self.tokenizer.pad_token_id)
 
        batch: Dict[str, object] = dict(
            input_ids=input_ids,
            labels=labels,
            attention_mask=attention_mask,
        )
 
        # ---- generation target image (diffusion supervision) ----------------
        if instances[0].get("gen_image", None) is not None:
            batch["gen_image"] = torch.stack(
                [inst["gen_image"] for inst in instances], dim=0
            )
 
        # ---- understanding images: NaViT-pack across the batch --------------
        und_pvs, und_tss, und_nps = [], [], []
        for inst in instances:
            pv = inst.get("und_pixel_values", None)
            if pv is None:
                continue
            und_pvs.append(pv)                          # [C, P, L_i]
            und_tss.append(inst["und_target_sizes"])    # [n_i, 2]
            und_nps.append(int(inst["und_num_patches"]))
 
        if len(und_pvs) > 0:
            batch["und_pixel_values"] = torch.cat(und_pvs, dim=-1).unsqueeze(0)  # [1, C, P, sumL]
            batch["und_target_sizes"] = torch.cat(und_tss, dim=0)               # [sum n_i, 2]
            batch["und_num_patches"] = und_nps                                  # list[int]
        else:
            batch["und_pixel_values"] = None
            batch["und_target_sizes"] = None
            batch["und_num_patches"] = None
 
        # ---- edit mask: only when every instance carries one ----------------
        if all(inst.get("edit_mask", None) is not None for inst in instances):
            batch["edit_mask"] = torch.stack(
                [inst["edit_mask"] for inst in instances], dim=0
            )
 
        # ---- optional sample ids --------------------------------------------
        if "id" in instances[0]:
            batch["ids"] = [inst["id"] for inst in instances]
 
        return batch
 


def make_supervised_data_module(tokenizer: transformers.PreTrainedTokenizer, data_args) -> Dict:
    if getattr(data_args, "task_type", "generation") == "editing":
        train_dataset = LazySupervisedEditingDataset(tokenizer=tokenizer, data_path=data_args.data_path, data_args=data_args)
    else:
        train_dataset = LazySupervisedMixDataset(tokenizer=tokenizer, data_path=data_args.data_path, data_args=data_args)
    data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
    return dict(train_dataset=train_dataset, eval_dataset=None, data_collator=data_collator)

def train(attn_implementation=None):
    global local_rank

    parser = transformers.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    training_args.lr_scheduler_kwargs.pop('min_lr', None)
    training_args.lr_scheduler_kwargs['min_lr_rate'] = training_args.min_lr / training_args.learning_rate
    
    rank0_print(model_args, data_args, training_args)
    local_rank = training_args.local_rank
    compute_dtype = torch.float16 if training_args.fp16 else (torch.bfloat16 if training_args.bf16 else torch.float32)

    bnb_model_from_pretrained_args = {}
    if training_args.bits in [4, 8]:
        from transformers import BitsAndBytesConfig

        bnb_model_from_pretrained_args.update(
            dict(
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
                    bnb_4bit_quant_type=training_args.quant_type,  # {'fp4', 'nf4'}
                ),
            )
        )
        
    model = mobileoMiniSFTForCausalLM.from_pretrained(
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
    except Exception as e:
        tokenizer = AutoProcessor.from_pretrained(model_args.model_name_or_path)
        
    tokenizer.model_max_length = training_args.model_max_length

    # tokenizer.pad_token = tokenizer.unk_token
    if tokenizer.pad_token is None:
        smart_tokenizer_and_embedding_resize(
            special_tokens_dict=dict(
                pad_token="<pad>",
                additional_special_tokens=["[IMG]", "[/IMG]", "<image>"],
            ),
            tokenizer=tokenizer,
            model=model,
        )
    elif not "<image>" in tokenizer.get_added_vocab():
        smart_tokenizer_and_embedding_resize(
            special_tokens_dict=dict(additional_special_tokens=["[IMG]", "[/IMG]", "<image>"]),
            tokenizer=tokenizer,
            model=model,
        )
    if model_args.version in conversation_lib.conv_templates:
        conversation_lib.default_conversation = conversation_lib.conv_templates[model_args.version]
    else:
        conversation_lib.default_conversation = conversation_lib.conv_templates["llama3"]
    rank0_print(f"Using conversation format: {conversation_lib.default_conversation.version}")

    # for p in model.get_model().parameters():
    #     p.requires_grad = False
        
    # for p in model.lm_head.parameters():
    #     p.requires_grad = False
            
    # for p in model.get_model().embed_tokens.parameters():
    #     p.requires_grad = False

    # for p in model.get_model().get_vision_tower().parameters():
    #     p.requires_grad = False

    
    model.get_model().initialize_vision_modules(model_args=model_args, fsdp=training_args.fsdp)
    data_args.is_multimodal = True

    model.config.image_aspect_ratio = data_args.image_aspect_ratio
    model.config.tokenizer_padding_side = tokenizer.padding_side
    model.config.tokenizer_model_max_length = tokenizer.model_max_length
    model.config.tune_mm_mlp_adapter = training_args.tune_mm_mlp_adapter = model_args.tune_mm_mlp_adapter
    model.config.freeze_mm_mlp_adapter = training_args.freeze_mm_mlp_adapter
    
    

    # Calculate total parameters and trainable parameters
    total_params = sum(p.numel() for p in model.get_model().parameters())
    trainable_params = sum(p.numel() for p in model.get_model().parameters() if p.requires_grad)
    
    

    rank0_print(f"Total parameters: {total_params}")
    rank0_print(f"Trainable parameters: {trainable_params}")

    model.config.mm_use_im_start_end = data_args.mm_use_im_start_end = model_args.mm_use_im_start_end
    model.config.mm_projector_lr = training_args.mm_projector_lr
    training_args.use_im_start_end = model_args.mm_use_im_start_end
    model.config.mm_use_im_patch_token = model_args.mm_use_im_patch_token
    model.initialize_vision_tokenizer(model_args, tokenizer=tokenizer)
    model.config.pad_token_id = tokenizer.pad_token_id

    data_module = make_supervised_data_module(tokenizer=tokenizer, data_args=data_args)

    from mobileo.train.sample_callback import (InLoopBenchmarkCallback, WandbFIDCallback,
                                                WandbImageSampleCallback)

    callbacks = [MobileConditioningCallback(total_epochs=int(training_args.num_train_epochs))]
    if "wandb" in (training_args.report_to or []):
        callbacks.append(WandbImageSampleCallback(
            tokenizer=tokenizer, every=training_args.sample_every_steps))
        if training_args.fid_jsonl:
            callbacks.append(WandbFIDCallback(jsonl_path=training_args.fid_jsonl))
    if training_args.benchmark_every_steps > 0:
        callbacks.append(InLoopBenchmarkCallback(
            tokenizer=tokenizer,
            every=training_args.benchmark_every_steps,
            work_dir=os.path.join(training_args.output_dir, "benchmarks"),
            geneval_python=training_args.geneval_python,
            dpg_python=training_args.dpg_python,
            num_steps=training_args.benchmark_num_steps,
            guidance_scale=training_args.benchmark_cfg,
            shift=training_args.benchmark_shift,
            resolution=int(data_args.aspect_ratio_size[0]),
            run_geneval=training_args.benchmark_geneval,
            run_dpg=training_args.benchmark_dpg,
            keep_images=training_args.benchmark_keep_images))

    try:
        trainer = mobileoTrainer(
            model=model,
            tokenizer=tokenizer,
            args=training_args,
            callbacks=callbacks,
            **data_module,
        )
    except TypeError:
        trainer = mobileoTrainer(
            model=model,
            processing_class=tokenizer,
            args=training_args,
            callbacks=callbacks,
            **data_module,
        )
    from tabulate import tabulate
    print(">>>>> PARAMS")
    stat = []
    for i, (n, p) in enumerate(trainer.model.named_parameters()):
        stat.append([i, n, p.shape, p.requires_grad])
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
