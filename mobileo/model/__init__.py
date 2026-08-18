from .language_model.mobileo import mobileoFastForCausalLM, mobileoFastConfig
from .language_model.mobileo_inference import mobileoForInferenceLM, mobileoConfig
from .language_model.mobileo_sft import mobileoFastSFTForCausalLM, mobileoFastSFTConfig

# The MiniCPM models need transformers >= 5 (transformers.models.minicpmv4_6), which the
# older FastVLM env does not have. Keep them optional so the FastVLM path still imports.
try:
    from .language_model.mobileo_sft_qwen3 import mobileoMiniSFTForCausalLM, mobileoMiniSFTConfig
    from .language_model.mobileo_minicpm_inference import (
        MobileOMiniCPMForInferenceLM,
        MobileOMiniCPMInferenceConfig,
    )
except ImportError as e:  # transformers too old for MiniCPM-V-4.6
    _MINICPM_IMPORT_ERROR = e
