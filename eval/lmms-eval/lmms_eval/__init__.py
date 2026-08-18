# Compat shim: HF datasets >=4.0 writes `{"_type": "List", "feature": ...}` into the
# cached dataset_info.json / arrow schema metadata, but datasets 2.x resolves "List" to
# typing.List and crashes with "must be called with a dataclass type or instance".
# Map it back to the 2.x equivalent (a one-element python list) so caches written by a
# newer datasets version stay readable (e.g. lmms-lab/GQA, lmms-lab/LMMs-Eval-Lite).
import datasets.features.features as _hf_features

if not getattr(_hf_features, "_lmms_eval_list_compat", False):
    _hf_generate_from_dict = _hf_features.generate_from_dict

    def generate_from_dict(obj):
        if isinstance(obj, dict) and obj.get("_type") in ("List", "LargeList"):
            # the original recurses through this module global, so nesting is handled
            return [generate_from_dict(obj["feature"])]
        return _hf_generate_from_dict(obj)

    _hf_features.generate_from_dict = generate_from_dict
    _hf_features._lmms_eval_list_compat = True
