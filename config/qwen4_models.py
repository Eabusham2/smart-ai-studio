"""Pinned, explicitly connected Qwen4 model-picker entries.

Neither entry is a downloader or a bundled model. The server is user-managed;
the names and release artifacts below are used to reject accidental mismatches.
"""
from copy import deepcopy


QWEN4_PRESETS = {
    "qwen4_ternary_server": {
        "name": "Qwen4 35B A3B Ternary",
        "precision": "Mixed ternary T3_2 (not all tensors)",
        "ternary": True,
        "uncensored": False,
        "checkpoint_filename": "T-Qwen4-35B-A3B-00001-of-00002.gguf",
        "model_id": "smartai-qwen4-ternary",
        "projector_filename": "mmproj-Qwen4-35B-A3B-Q8_0.gguf",
        "weights_repo": "TernaryNet/T-Qwen4-35B-A3B-GGUF",
        "weights_revision": "be9dcde2fb7c91a2a181b2941013ddaba4a19f9e",
        "vram": "Server-managed; about 32.5 GB on disk with projector",
    },
}
# The abliterated preset uses the same genuine ternary backbone. A separate
# publisher-supplied dense LoRA does not re-quantize its routed experts.
QWEN4_PRESETS["qwen4_uncensored_server"] = {
    **QWEN4_PRESETS["qwen4_ternary_server"],
    "name": "Qwen4 35B A3B Ternary Abliterated",
    "precision": "Same ternary T3_2 backbone + Heretic v3 LoRA",
    "uncensored": True,
    "model_id": "smartai-qwen4-ternary-abliterated",
    "lora_filename": "Qwen4-35B-A3B-Uncensored-Heretic-v3-LoRA.gguf",
    "lora_repo": "OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF",
    "lora_revision": "a31d2884817f3a887bf3df014d9ac4106a287b18",
    "vram": "Server-managed; about 32.7 GB on disk with projector and adapter",
}


def qwen4_preset(key):
    entry = deepcopy(QWEN4_PRESETS[key])
    return {
        **entry, "id": key, "key": key, "short_name": entry["name"],
        "model_type": "text", "type": "text", "backend": "qwen4_server",
        "controller_runtime": "qwen4_server", "qwen4_server": True, "inference_only": True,
        # The app must check the connected runtime's actual projector capability.
        "input_modalities": ["text", "image"], "tag": entry["name"],
        "base_params": "35B / 3B active, plus Engram and MTP",
        "est_speed": "Server-dependent; not benchmarked", "max_context": 0,
        "accent": "#8b5cf6",
    }
