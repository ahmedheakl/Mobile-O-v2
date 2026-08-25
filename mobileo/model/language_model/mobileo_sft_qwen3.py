import os
from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn

from transformers import AutoConfig, AutoModelForCausalLM
from transformers.generation import GenerationMixin
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.minicpmv4_6.modeling_minicpmv4_6 import MiniCPMV4_6PreTrainedModel

from diffusers.training_utils import (
    compute_density_for_timestep_sampling,
    compute_loss_weighting_for_sd3,
)

from .configuration_mobileo_minicpm import mobileoMiniSFTConfig
from ..minicpm_arch import MobileOMetaModel, MobileOMetaForCausalLM


class mobileoMiniSFTModel(MobileOMetaModel, MiniCPMV4_6PreTrainedModel):
    config_class = mobileoMiniSFTConfig

    def __init__(self, config: mobileoMiniSFTConfig):
        super().__init__(config)


class mobileoMiniSFTForCausalLM(MiniCPMV4_6PreTrainedModel, MobileOMetaForCausalLM, GenerationMixin):
    config_class = mobileoMiniSFTConfig
    # tie lm_head to the LLM input embeddings, same path as native MiniCPM-V-4.6
    _tied_weights_keys = {"lm_head.weight": "model.language_model.embed_tokens.weight"}

    # This forward returns a MEAN-reduced diffusion loss. Trainer infers the opposite from
    # the `**kwargs` in the signature and then does `loss *= accelerator.num_processes`
    # (trainer.py, `average_tokens_across_devices` branch), which scales both the reported
    # loss and the backward pass by the world size -- 0.8 shows up as 5.6 on 7 GPUs.
    # The FastVLM model has no `**kwargs`, which is why it never hit this.
    accepts_loss_kwargs = False

    def __init__(self, config: mobileoMiniSFTConfig):
        super().__init__(config)
        self.model = mobileoMiniSFTModel(config)
        self.vocab_size = config.text_config.vocab_size
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)
        self.post_init()  

    def get_model(self):
        return self.model

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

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
        gen_image: Optional[torch.FloatTensor] = None,
        und_pixel_values: Optional[torch.FloatTensor] = None,
        und_target_sizes: Optional[torch.LongTensor] = None,
        und_num_patches: Optional[list] = None,
        edit_mask: Optional[torch.FloatTensor] = None,
        ids: Optional[list] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> Union[Tuple, CausalLMOutputWithPast]:

        latents = None
        if inputs_embeds is None:
            (
                input_ids,
                position_ids,
                attention_mask,
                past_key_values,
                inputs_embeds,
                labels,
                latents,
            ) = self.prepare_inputs_for_sft(
                input_ids, position_ids, attention_mask, past_key_values, labels,
                gen_image, und_pixel_values, und_target_sizes, und_num_patches,
            )

        outputs = self.get_model().language_model(
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=True,
        )

        hidden_states = outputs[0]
        logits = self.lm_head(hidden_states).float()
        img_hidden_states = outputs.hidden_states  # tuple, fused by the conditioning projector

        # flow-matching diffusion loss (image generation / editing)
        assert latents is not None, "Mobile-O expects a gen_image target to supervise the diffusion head."
        noise = torch.randn_like(latents)
        weighting_scheme = "uniform"
        u = compute_density_for_timestep_sampling(
            weighting_scheme=weighting_scheme,
            batch_size=latents.shape[0],
            logit_mean=0.0,
            logit_std=1.0,
            mode_scale=1.29,
        )
        sched = self.get_model().noise_scheduler
        indices = (u * sched.config.num_train_timesteps).long()
        timesteps = sched.timesteps[indices].to(device=latents.device)
        sigmas = self.get_sigmas(timesteps, latents.device, n_dim=latents.ndim, dtype=latents.dtype)
        noisy_latents = (1.0 - sigmas) * latents + sigmas * noise
        cond_full = self.get_model().diffusion_connector(
            img_hidden_states, attention_mask=attention_mask
        )  # [B, L, 2304]
        am = attention_mask.bool()                                           # [B, L], True = real

        # gather real tokens per row, right-pad the conditioning
        lengths = am.sum(dim=1)                       # [B]
        max_real = int(lengths.max())
        B = cond_full.shape[0]
        cond = cond_full.new_zeros(B, max_real, cond_full.shape[-1])
        cond_mask = am.new_zeros(B, max_real)
        for i in range(B):
            n = int(lengths[i])
            cond[i, :n] = cond_full[i, am[i]]         # pull only real positions
            cond_mask[i, :n] = True

        diffusion_pred = self.get_model().dit(
            hidden_states=noisy_latents,
            timestep=timesteps,
            encoder_hidden_states=cond,
            encoder_attention_mask=cond_mask.to(dtype=cond.dtype),
        ).sample

        target = noise - latents
        weighting = compute_loss_weighting_for_sd3(weighting_scheme=weighting_scheme, sigmas=sigmas)
        per_pixel_loss = (diffusion_pred.float() - target.float()) ** 2

        if edit_mask is not None:
            edit_mask = edit_mask.to(device=per_pixel_loss.device, dtype=per_pixel_loss.dtype)
            per_pixel_loss = per_pixel_loss * edit_mask

        diff_loss = torch.mean(
            (weighting.float() * per_pixel_loss).reshape(target.shape[0], -1), dim=1
        ).mean()

        if os.environ.get("MOBILEO_DEBUG"):
            self._dbg_step = getattr(self, "_dbg_step", 0) + 1
            if self._dbg_step % int(os.environ.get("MOBILEO_DEBUG_EVERY", 10)) == 1:
                print(
                    f"[dbg r{os.environ.get('RANK', 0)}] step {self._dbg_step:5d} loss {diff_loss.item():8.4f} | "
                    f"lat_std {latents.float().std():6.3f} target_std {target.float().std():6.3f} "
                    f"pred_std {diffusion_pred.float().std():6.3f} cond_std {cond.float().std():6.3f} | "
                    f"scale {self.get_model().get_sana_vae().config.scaling_factor} "
                    f"img[{gen_image.float().min():.2f},{gen_image.float().max():.2f}] "
                    f"L {cond.shape[1]} sig[{sigmas.float().min():.3f},{sigmas.float().max():.3f}]",
                    flush=True,
                )

        return CausalLMOutputWithPast(
            loss=diff_loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


AutoConfig.register("mobileo_minicpm", mobileoMiniSFTConfig)
AutoModelForCausalLM.register(mobileoMiniSFTConfig, mobileoMiniSFTForCausalLM)


__all__ = ["mobileoMiniSFTConfig", "mobileoMiniSFTModel", "mobileoMiniSFTForCausalLM"]
