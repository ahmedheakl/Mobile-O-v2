"""Config for Mobile-O on a MiniCPM-V-4.6 backbone (LLaVA-style generation/editing).

Subclasses MiniCPMV4_6Config so `text_config` (qwen3_5_text) and `vision_config`
(minicpmv4_6_vision) are inherited untouched; we only add the diffusion-head fields.
"""

from huggingface_hub.dataclasses import strict

try:
    from transformers import MiniCPMV4_6Config
except ImportError:  # not re-exported in some builds
    from transformers.models.minicpmv4_6.configuration_minicpmv4_6 import MiniCPMV4_6Config


@strict
class mobileoMiniSFTConfig(MiniCPMV4_6Config):
    model_type = "mobileo_minicpm"

    # Mobile-O diffusion head
    diffusion_name_or_path: str = "Efficient-Large-Model/Sana_600M_512px_diffusers"
    vlm_num_layers: int = 4   # number of LLM layers fused by the conditioning projector
    is_train: bool = False    # FlowMatch (train) vs DPMSolver (infer) scheduler


__all__ = ["mobileoMiniSFTConfig"]