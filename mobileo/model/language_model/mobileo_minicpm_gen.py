"""Image generation (text -> image, and image+text -> edited image) inference for the
LLaVA-style MiniCPM-V-4.6 backbone + SANA diffusion head.

Unlike the understanding model, this one MUST build the diffusion head (dit / vae /
diffusion_connector / scheduler) so the trained checkpoint's weights load. The head is
built in __init__ via ``initialize_vision_modules`` AFTER ``post_init()``; because that
calls ``build_sana`` / ``build_vae`` (which load real SANA weights), load the checkpoint
with ``low_cpu_mem_usage=False`` so __init__ does not run under a meta-device context.

Conditioning path: language_model hidden states -> diffusion_connector -> SANA DiT,
denoised with classifier-free guidance, then VAE-decoded to PIL.
"""

from typing import List, Optional

import torch
import torch.nn as nn
from tqdm import tqdm

from transformers import AutoConfig, AutoModelForCausalLM, MiniCPMV4_6Config
from transformers.generation import GenerationMixin
from transformers.models.minicpmv4_6.modeling_minicpmv4_6 import MiniCPMV4_6PreTrainedModel

from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.utils.torch_utils import randn_tensor
from diffusers.pipelines.pipeline_utils import numpy_to_pil

from ..minicpm_arch import MobileOMetaModel, MobileOMetaForCausalLM
from mobileo.constants import IMAGE_TOKEN_INDEX


class MobileOMiniCPMGenConfig(MiniCPMV4_6Config):
    model_type = "mobileo_minicpm_gen"
    diffusion_name_or_path: str = "Efficient-Large-Model/Sana_600M_1024px_diffusers"
    vlm_num_layers: int = 4
    is_train: bool = False


class MobileOMiniCPMGenModel(MobileOMetaModel, MiniCPMV4_6PreTrainedModel):
    config_class = MobileOMiniCPMGenConfig

    def __init__(self, config):
        super().__init__(config)


class MobileOMiniCPMForGenLM(MiniCPMV4_6PreTrainedModel, MobileOMetaForCausalLM, GenerationMixin):
    config_class = MobileOMiniCPMGenConfig
    _tied_weights_keys = {"lm_head.weight": "model.language_model.embed_tokens.weight"}

    def __init__(self, config):
        super().__init__(config)
        config.is_train = False
        self.model = MobileOMiniCPMGenModel(config)
        self.vocab_size = config.text_config.vocab_size
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)
        self.post_init()

        # build the diffusion head AFTER post_init so the trained dit/vae/connector
        # weights load from the checkpoint (and post_init does not clobber them)
        self.model.initialize_vision_modules(model_args=config)
        # flow-matching reverse sampler (training used FlowMatchEuler velocity target)
        self.model.noise_scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
            config.diffusion_name_or_path, subfolder="scheduler"
        )

    def get_model(self):
        return self.model

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    # ---- optional editing: splice MiniCPM image features at IMAGE_TOKEN_INDEX ----
    def _embed_with_images(self, input_ids, attention_mask, und_pixel_values, und_target_sizes, und_num_patches):
        embed_tokens = self.get_model().get_input_embeddings()
        if und_pixel_values is None:
            embeds = embed_tokens(input_ids)
            if attention_mask is None:
                attention_mask = torch.ones(input_ids.shape, dtype=torch.bool, device=input_ids.device)
            return embeds, attention_mask

        image_features = self.encode_images(und_pixel_values, und_target_sizes, und_num_patches)
        attn_in = torch.ones_like(input_ids, dtype=torch.bool) if attention_mask is None else attention_mask.bool()

        new_embeds = []
        cur_image_idx = 0
        for b in range(input_ids.shape[0]):
            cur_ids = input_ids[b][attn_in[b]]
            img_pos = torch.where(cur_ids == IMAGE_TOKEN_INDEX)[0]
            if img_pos.numel() == 0:
                new_embeds.append(embed_tokens(cur_ids))
                continue
            bounds = [-1] + img_pos.tolist() + [cur_ids.shape[0]]
            chunks, sizes = [], []
            for k in range(len(bounds) - 1):
                seg = cur_ids[bounds[k] + 1: bounds[k + 1]]
                chunks.append(seg)
                sizes.append(seg.shape[0])
            cat = embed_tokens(torch.cat(chunks)) if sum(sizes) > 0 else embed_tokens(cur_ids[:0])
            parts = torch.split(cat, sizes, dim=0)
            merged = []
            n_imgs = img_pos.numel()
            for k in range(n_imgs + 1):
                merged.append(parts[k])
                if k < n_imgs:
                    merged.append(image_features[cur_image_idx].to(cat.dtype))
                    cur_image_idx += 1
            new_embeds.append(torch.cat(merged, dim=0))

        max_len = max(e.shape[0] for e in new_embeds)
        bsz = len(new_embeds)
        hidden = new_embeds[0].shape[1]
        dtype, device = new_embeds[0].dtype, new_embeds[0].device
        padded = torch.zeros((bsz, max_len, hidden), dtype=dtype, device=device)
        new_mask = torch.zeros((bsz, max_len), dtype=torch.bool, device=device)
        for i, e in enumerate(new_embeds):
            n = e.shape[0]
            padded[i, max_len - n:] = e
            new_mask[i, max_len - n:] = True
        return padded, new_mask

    @torch.no_grad()
    def generate_image(
        self,
        input_ids,
        und_pixel_values=None,
        und_target_sizes=None,
        und_num_patches=None,
        attention_mask=None,
        with_cfg: bool = True,
        guidance_scale: float = 4.5,
        num_inference_steps: int = 20,
        num_images_per_prompt: int = 1,
        return_tensor: bool = False,
    ):
        # text -> image: no input image, just embed the caption tokens
        if und_pixel_values is not None:
            inputs_embeds, attention_mask = self._embed_with_images(
                input_ids, attention_mask, und_pixel_values, und_target_sizes, und_num_patches
            )
        else:
            inputs_embeds = self.get_model().get_input_embeddings()(input_ids)
            if attention_mask is None:
                attention_mask = torch.ones(input_ids.shape, dtype=torch.bool, device=input_ids.device)

        outputs = self.get_model().language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        img_hidden_states = outputs.hidden_states  # tuple consumed by the connector
        return self.sample_images(
            img_hidden_states,
            with_cfg=with_cfg,
            guidance_scale=guidance_scale,
            num_inference_steps=num_inference_steps,
            num_images_per_prompt=num_images_per_prompt,
            return_tensor=return_tensor,
        )

    @torch.no_grad()
    def sample_images(
        self,
        pred_latents,
        with_cfg: bool = True,
        guidance_scale: float = 4.5,
        num_inference_steps: int = 20,
        num_images_per_prompt: int = 1,
        return_tensor: bool = False,
    ):
        device = pred_latents[0].device
        batch_size = pred_latents[0].shape[0]

        # classifier-free guidance: null condition = zeroed hidden states
        if with_cfg:
            pred_latents = tuple(torch.cat([torch.zeros_like(layer), layer], dim=0) for layer in pred_latents)

        encoder_hidden_states = self.get_model().diffusion_connector(pred_latents).float()

        dit = self.get_model().get_sana()
        vae = self.get_model().get_sana_vae()
        sched = self.get_model().noise_scheduler

        latent_size = dit.config.sample_size
        latent_channels = dit.config.in_channels
        latents = randn_tensor(
            shape=(batch_size * num_images_per_prompt, latent_channels, latent_size, latent_size),
            generator=None, device=device, dtype=torch.float32,
        )
        dtype = latents.dtype
        dit_dtype = dit.dtype
        sched.set_timesteps(num_inference_steps)
        for t in tqdm(sched.timesteps, desc="Sampling"):
            latent_model_input = torch.cat([latents] * 2) if with_cfg else latents
            if hasattr(sched, "scale_model_input"):
                latent_model_input = sched.scale_model_input(latent_model_input, t)

            noise_pred = dit(
                hidden_states=latent_model_input.to(dit_dtype),
                encoder_hidden_states=encoder_hidden_states.to(dit_dtype),
                timestep=t.unsqueeze(0).expand(latent_model_input.shape[0]).to(device),
                encoder_attention_mask=None,
            ).sample.float()

            if with_cfg:
                noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)

            latents = sched.step(noise_pred, t, latents).prev_sample

        return self.decode_latents(latents.to(vae.dtype), return_tensor=return_tensor)

    @torch.no_grad()
    def decode_latents(self, latents, normalize: bool = True, return_tensor: bool = False):
        vae = self.get_model().get_sana_vae()
        if vae is not None:
            latents = latents / vae.config.scaling_factor
            if getattr(vae.config, "shift_factor", None) is not None:
                latents = latents + vae.config.shift_factor
            samples = vae.decode(latents).sample
        else:
            samples = latents

        samples = (samples / 2 + 0.5).clamp(0, 1) if normalize else samples.clamp(-1, 1)
        if return_tensor:
            return samples
        samples = samples.cpu().permute(0, 2, 3, 1).float().numpy()
        return numpy_to_pil(samples)


AutoConfig.register("mobileo_minicpm_gen", MobileOMiniCPMGenConfig)
AutoModelForCausalLM.register(MobileOMiniCPMGenConfig, MobileOMiniCPMForGenLM)


__all__ = ["MobileOMiniCPMGenConfig", "MobileOMiniCPMGenModel", "MobileOMiniCPMForGenLM"]