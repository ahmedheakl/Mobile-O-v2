"""Inference (image + text -> text) for the LLaVA-style MiniCPM-V-4.6 backbone.

Understanding counterpart to ``MobileOMiniCPMForCausalLM`` (which trains the diffusion
head). It builds ONLY the VLM backbone (language_model / vision_tower / merger, with a
tied lm_head); no DiT / VAE / connector are involved, so do NOT call
``initialize_vision_modules`` and no SANA weights are needed.

Image features are spliced at ``IMAGE_TOKEN_INDEX`` (same mechanism as training), then
text is decoded autoregressively via the standard generation loop.

A separate ``model_type`` ("mobileo_minicpm_inference") is registered so importing this
module alongside the training module does not double-register the Auto* factories.
"""

from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn

from transformers import AutoConfig, AutoModelForCausalLM
from transformers.generation import GenerationMixin
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.minicpmv4_6.modeling_minicpmv4_6 import MiniCPMV4_6PreTrainedModel
from transformers import MiniCPMV4_6Config

from ..minicpm_arch import MobileOMetaModel, MobileOMetaForCausalLM
from mobileo.constants import IMAGE_TOKEN_INDEX


class mobileoMiniSFTConfig(MiniCPMV4_6Config):
    model_type = "mobileo_minicpm"
    diffusion_name_or_path: str = "Efficient-Large-Model/Sana_600M_1024px_diffusers"
    vlm_num_layers: int = 4
    is_train: bool = False


class MobileOMiniCPMInferenceConfig(mobileoMiniSFTConfig):
    model_type = "mobileo_minicpm_inference"


class MobileOMiniCPMInferenceModel(MobileOMetaModel, MiniCPMV4_6PreTrainedModel):
    config_class = MobileOMiniCPMInferenceConfig

    def __init__(self, config):
        super().__init__(config)


class MobileOMiniCPMForInferenceLM(MiniCPMV4_6PreTrainedModel, MobileOMetaForCausalLM, GenerationMixin):
    config_class = MobileOMiniCPMInferenceConfig
    # tie lm_head to the LLM input embeddings, same path as native MiniCPM-V-4.6
    _tied_weights_keys = {"lm_head.weight": "model.language_model.embed_tokens.weight"}

    def __init__(self, config):
        super().__init__(config)
        config.is_train = False
        self.model = MobileOMiniCPMInferenceModel(config)
        self.vocab_size = config.text_config.vocab_size
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)
        self.post_init()

    # ---- plumbing ----
    def get_model(self):
        return self.model

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.model.language_model.set_input_embeddings(value)

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    # ---- standard causal-LM forward: logits for decoding + KV cache ----
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        if inputs_embeds is None:
            inputs_embeds = self.get_model().get_input_embeddings()(input_ids)

        outputs = self.get_model().language_model(
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            cache_position=cache_position,
        )
        hidden_states = outputs[0]
        logits = self.lm_head(hidden_states)

        return CausalLMOutputWithPast(
            loss=None,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    # ---- splice MiniCPM image features at IMAGE_TOKEN_INDEX (left-padded batch) ----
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
                    feat = image_features[cur_image_idx].to(cat.dtype)
                    cur_image_idx += 1
                    merged.append(feat)
            new_embeds.append(torch.cat(merged, dim=0))

        # left-pad so all sequences share the right edge (decoder-only generation)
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
    def generate(
        self,
        input_ids: Optional[torch.Tensor] = None,
        und_pixel_values: Optional[torch.Tensor] = None,
        und_target_sizes: Optional[torch.Tensor] = None,
        und_num_patches: Optional[list] = None,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        if "inputs_embeds" in kwargs:
            raise NotImplementedError("Pass input_ids + und_* tensors, not inputs_embeds.")
        kwargs.pop("position_ids", None)  # derived from attention_mask during decoding

        inputs_embeds, attention_mask = self._embed_with_images(
            input_ids, attention_mask, und_pixel_values, und_target_sizes, und_num_patches
        )
        # only inputs_embeds are passed; generate returns the generated continuation ids
        return super().generate(inputs_embeds=inputs_embeds, attention_mask=attention_mask, **kwargs)


AutoConfig.register("mobileo_minicpm_inference", MobileOMiniCPMInferenceConfig)
AutoModelForCausalLM.register(MobileOMiniCPMInferenceConfig, MobileOMiniCPMForInferenceLM)


__all__ = [
    "MobileOMiniCPMInferenceConfig",
    "MobileOMiniCPMInferenceModel",
    "MobileOMiniCPMForInferenceLM",
]