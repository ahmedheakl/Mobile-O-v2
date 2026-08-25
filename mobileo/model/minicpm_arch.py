from abc import ABC, abstractmethod

import torch
import torch.nn as nn

from transformers import AutoModel
from transformers.models.minicpmv4_6.modeling_minicpmv4_6 import (
    MiniCPMV4_6VisionModel,
    MiniCPMV4_6Merger,
)
from diffusers import FlowMatchEulerDiscreteScheduler, DPMSolverMultistepScheduler

from .mobile_block import MobileConditioningProjector
from .multimodal_decoder.builder import build_vae, build_sana
from mobileo.constants import IGNORE_INDEX, IMAGE_TOKEN_INDEX


class MobileOMetaModel:
    """Mixin owning the VLM backbone and the diffusion head.

    Submodule names match a native MiniCPM-V-4.6 checkpoint so weights load 1:1:
        model.language_model.*  (Qwen3.5 text decoder, via AutoModel)
        model.vision_tower.*    (SigLIP encoder + window-attention merger)
        model.merger.*          (downsample MLP merger -> LLM hidden size)

    The diffusion submodules (dit / vae / diffusion_connector) are NOT in the VLM
    checkpoint. They are built after weight loading in `initialize_vision_modules`,
    so `post_init()/_init_weights()` cannot overwrite SANA's pretrained weights or
    the projector's custom init.
    """

    def __init__(self, config):
        super().__init__(config)
        self.language_model = AutoModel.from_config(config.text_config)
        self.vision_tower = MiniCPMV4_6VisionModel._from_config(config.vision_config)
        self.merger = MiniCPMV4_6Merger(config)
        # dit / vae / diffusion_connector / noise_scheduler: see initialize_vision_modules

    # accessors
    def get_vision_tower(self):
        return self.vision_tower

    def get_merger(self):
        return self.merger

    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    def get_sana(self):
        dit = getattr(self, "dit", None)
        if dit is not None:
            dit.to(self.device)
        return dit

    def get_sana_vae(self):
        vae = getattr(self, "vae", None)
        if vae is not None:
            vae.to(self.device)
        return vae

    def initialize_vision_modules(self, model_args=None, fsdp=None):
        """Build the diffusion head (post weight-load) and set Mobile-O trainability.

        Idempotent: the VLM backbone is already built in __init__; here we add the
        DiT/VAE/connector/scheduler and freeze everything except the connector + DiT.
        `model_args` may be the HfArgument dataclass or the model config; both expose
        diffusion_name_or_path / vlm_num_layers / is_train.
        """
        src = model_args if model_args is not None else self.config
        diff_path = getattr(src, "diffusion_name_or_path", None) or self.config.diffusion_name_or_path
        num_layers = getattr(src, "vlm_num_layers", None) or self.config.vlm_num_layers
        is_train = getattr(src, "is_train", None)
        if is_train is None:
            is_train = getattr(self.config, "is_train", False)

        if getattr(self, "diffusion_connector", None) is None:
            self.diffusion_connector = MobileConditioningProjector(
                input_dim=self.config.text_config.hidden_size,
                hidden_dim=512,
                output_dim=2304,
                num_layers=num_layers,
                num_transformer_layers=getattr(src, "mcp_transformer_layers",
                                               getattr(self.config, "mcp_transformer_layers", 2)),
            )
        if getattr(self, "dit", None) is None:
            self.dit = build_sana(src)
        if getattr(self, "vae", None) is None:
            self.vae = build_vae(src)

        scheduler_cls = FlowMatchEulerDiscreteScheduler if is_train else DPMSolverMultistepScheduler
        self.noise_scheduler = scheduler_cls.from_pretrained(diff_path, subfolder="scheduler")

        # freeze VLM + VAE; train connector + DiT
        for p in self.vision_tower.parameters():
            p.requires_grad = False
        for p in self.merger.parameters():
            p.requires_grad = False
        for p in self.language_model.parameters():
            p.requires_grad = False
        for p in self.vae.parameters():
            p.requires_grad = False
        for p in self.diffusion_connector.parameters():
            p.requires_grad = True
        # A randomly-initialised connector feeds the DiT junk for the first few hundred
        # steps; training the DiT through that at a high LR destroys the pretrained SANA
        # weights. freeze_dit trains the connector alone against a frozen DiT.
        freeze_dit = getattr(src, "freeze_dit", None)
        if freeze_dit is None:
            freeze_dit = getattr(self.config, "freeze_dit", False)
        for p in self.dit.parameters():
            p.requires_grad = not freeze_dit
        self.config.freeze_dit = bool(freeze_dit)

        self.config.use_mm_proj = True
        self.config.is_train = bool(is_train)


class MobileOMetaForCausalLM(ABC):
    @abstractmethod
    def get_model(self):
        ...

    def get_vision_tower(self):
        return self.get_model().get_vision_tower()

    def initialize_vision_tokenizer(self, model_args, tokenizer):
        # LLaVA-style uses the IMAGE_TOKEN_INDEX sentinel; no vocab changes needed.
        return

    def get_sigmas(self, timesteps, device, n_dim=4, dtype=torch.float32):
        sched = self.get_model().noise_scheduler
        sigmas = sched.sigmas.to(device=device, dtype=dtype)
        schedule_timesteps = sched.timesteps.to(device=device)
        timesteps = timesteps.to(device)
        step_indices = [(schedule_timesteps == t).nonzero().item() for t in timesteps]
        sigma = sigmas[step_indices].flatten()
        while len(sigma.shape) < n_dim:
            sigma = sigma.unsqueeze(-1)
        return sigma

    def encode_images(self, pixel_values, target_sizes, num_patches_per_image, downsample_mode=None):
        """MiniCPM vision path. Returns ONE feature block per image (source+slices
        concatenated), so a single IMAGE_TOKEN_INDEX expands to that image's tokens.
        """
        model = self.get_model()
        downsample_mode = downsample_mode or self.config.downsample_mode
        use_vit_merger = downsample_mode != "4x"

        vt = model.get_vision_tower()
        pixel_values = pixel_values.to(dtype=vt.dtype, device=vt.device)
        target_sizes = target_sizes.to(device=vt.device)

        vision_output = vt(pixel_values, target_sizes=target_sizes, use_vit_merger=use_vit_merger)
        merger_sizes = target_sizes // 2 if use_vit_merger else target_sizes
        per_patch = model.get_merger()(vision_output.last_hidden_state, merger_sizes)  # len == len(target_sizes)

        image_features = []
        idx = 0
        for n in num_patches_per_image:
            n = int(n)
            image_features.append(torch.cat(per_patch[idx:idx + n], dim=0))
            idx += n
        return image_features  # list[ Tensor[tokens_i, llm_hidden] ]

    def prepare_inputs_for_sft(
        self, input_ids, position_ids, attention_mask, past_key_values, labels,
        gen_images, und_pixel_values, und_target_sizes, und_num_patches,
    ):
        # diffusion target from the gen image
        vae = self.get_model().get_sana_vae()
        latents = vae.encode(gen_images.to(vae.device)).latent
        latents = latents * vae.config.scaling_factor
        target_image_embeds = latents.detach().clone()

        embed_tokens = self.get_model().get_input_embeddings()

        # generation-only batch (no input image to understand)
        if und_pixel_values is None:
            inputs_embeds = embed_tokens(input_ids)
            labels = labels.clone()
            labels[input_ids == IMAGE_TOKEN_INDEX] = IGNORE_INDEX  # safety; usually none
            return (None, position_ids, attention_mask, past_key_values,
                    inputs_embeds, labels, target_image_embeds)

        # editing batch: splice MiniCPM image features at IMAGE_TOKEN_INDEX
        image_features = self.encode_images(und_pixel_values, und_target_sizes, und_num_patches)

        new_input_embeds, new_labels = [], []
        cur_image_idx = 0
        for b in range(input_ids.shape[0]):
            cur_ids = input_ids[b]
            cur_labels = labels[b]
            img_pos = torch.where(cur_ids == IMAGE_TOKEN_INDEX)[0]

            if img_pos.numel() == 0:
                new_input_embeds.append(embed_tokens(cur_ids))
                new_labels.append(cur_labels)
                continue

            bounds = [-1] + img_pos.tolist() + [cur_ids.shape[0]]
            text_ids, text_labels = [], []
            for k in range(len(bounds) - 1):
                text_ids.append(cur_ids[bounds[k] + 1: bounds[k + 1]])
                text_labels.append(cur_labels[bounds[k] + 1: bounds[k + 1]])

            sizes = [t.shape[0] for t in text_ids]
            if sum(sizes) > 0:
                cat_embeds = embed_tokens(torch.cat(text_ids))
            else:
                cat_embeds = embed_tokens(cur_ids[:0])
            text_embeds = torch.split(cat_embeds, sizes, dim=0)

            merged_e, merged_l = [], []
            n_imgs = img_pos.numel()
            for k in range(n_imgs + 1):
                merged_e.append(text_embeds[k])
                merged_l.append(text_labels[k])
                if k < n_imgs:
                    feat = image_features[cur_image_idx].to(cat_embeds.dtype)
                    cur_image_idx += 1
                    merged_e.append(feat)
                    merged_l.append(torch.full((feat.shape[0],), IGNORE_INDEX,
                                               device=cur_labels.device, dtype=cur_labels.dtype))
            new_input_embeds.append(torch.cat(merged_e, dim=0))
            new_labels.append(torch.cat(merged_l, dim=0))

        # right-pad to a rectangular batch
        max_len = max(e.shape[0] for e in new_input_embeds)
        bsz = len(new_input_embeds)
        hidden = new_input_embeds[0].shape[1]
        dtype, device = new_input_embeds[0].dtype, new_input_embeds[0].device

        padded_embeds = torch.zeros((bsz, max_len, hidden), dtype=dtype, device=device)
        padded_labels = torch.full((bsz, max_len), IGNORE_INDEX, dtype=new_labels[0].dtype, device=device)
        new_attention_mask = torch.zeros((bsz, max_len), dtype=torch.bool, device=device)
        new_position_ids = torch.zeros((bsz, max_len), dtype=torch.long, device=device)

        for i, (e, l) in enumerate(zip(new_input_embeds, new_labels)):
            n = e.shape[0]
            padded_embeds[i, :n] = e
            padded_labels[i, :n] = l
            new_attention_mask[i, :n] = True
            new_position_ids[i, :n] = torch.arange(n, dtype=torch.long, device=device)

        return (None, new_position_ids, new_attention_mask, past_key_values,
                padded_embeds, padded_labels, target_image_embeds)
