"""Request-local refinement of supported VLM vision patch embeddings.

The tower retains patchification, pooling, token order, rotary positions, its
attention masks and any intermediate feature taps. Only a consecutive group of
its original residual blocks is evaluated again. Vision encoders have no
autoregressive KV banks; their patch sequence is freshly encoded on each call.
"""
from functools import wraps

from core.recurrent_depth import resolve_depth_window
from core.recurrent_depth_python import _Window, _install_blocks, _method


_HF = {
    "clip": "CLIPEncoderLayer", "siglip": "SiglipEncoderLayer", "siglip2": "Siglip2EncoderLayer",
    "gemma4": "Gemma4VisionEncoderLayer", "phi4_multimodal": "Phi4MultimodalVisionEncoderLayer",
    "qwen2_vl": "Qwen2VLVisionBlock", "qwen2_5_vl": "Qwen2_5_VLVisionBlock",
    "qwen3_vl": "Qwen3VLVisionBlock", "qwen3_vl_moe": "Qwen3VLMoeVisionBlock",
    "qwen3_5": "Qwen3_5VisionBlock", "qwen3_5_moe": "Qwen3_5MoeVisionBlock",
}
_MLX = {
    "gemma3": "EncoderLayer", "llava": "EncoderLayer", "llava_next": "EncoderLayer",
    "pixtral": "EncoderLayer", "gemma4": "VisionTransformerBlock",
    "qwen2_vl": "Qwen2VLVisionBlock", "qwen2_5_vl": "Qwen2VLVisionBlock",
    "qwen3_vl": "Qwen3VLMoEVisionBlock", "qwen3_vl_moe": "Qwen3VLMoEVisionBlock",
}


def _vision_blocks(model):
    # Enter via the declared visual tower, never walk through the VLM text
    # encoder: CLIP and SigLIP use the same block class for both modalities.
    queue = [(model, "Vision" in type(model).__name__)]
    seen = set()
    while queue:
        owner, visual = queue.pop(0)
        if owner is None or id(owner) in seen:
            continue
        seen.add(id(owner))
        if visual:
            for name in ("blocks", "layers"):
                blocks = getattr(owner, name, None)
                if blocks is None or not len(blocks):
                    continue
                cls = type(blocks[0])
                module = cls.__module__.split(".")
                if len(module) >= 4 and module[1] == "models":
                    torch = module[0] == "transformers" and _HF.get(module[2]) == cls.__name__
                    mlx = module[0] == "mlx_vlm" and _MLX.get(module[2]) == cls.__name__
                    if (torch or mlx) and all(type(block) is cls for block in blocks):
                        return owner, name, blocks, torch
        for name in ("vision_tower", "vision_model", "visual", "vision_encoder"):
            queue.append((getattr(owner, name, None), True))
        queue.append((getattr(owner, "model", None), visual))
        if visual:
            for name in ("encoder", "transformer"):
                queue.append((getattr(owner, name, None), True))
    return None


def install_vision_depth(stack, model, passes, cancelled):
    """Install supported visual blocks on the caller's locked MLX/Torch owner."""
    if passes == 1:
        return None
    found = _vision_blocks(model)
    if not found:
        return None
    owner, name, blocks, torch = found
    if len(blocks) < 3:
        return None
    start, end = resolve_depth_window(len(blocks))
    window = _Window(start, end, passes, torch, None, cancelled)
    stack.callback(window.clear)
    _install_blocks(stack, owner, name, blocks, torch, window, cacheless=True)
    if not torch:
        # Some MLX-VLM callers provide an ordinary precomputed image embedding
        # or mutable cross-request image cache alongside pixels. Recompute with
        # the scoped tower, without overwriting ordinary cached embeddings.
        method = getattr(model, "get_input_embeddings", None)
        if callable(method):
            @wraps(method)
            def embeddings(*args, **kwargs):
                if len(args) > 1 or any(kwargs.get(k) is not None for k in ("pixel_values", "pixel_values_videos")):
                    kwargs.pop("vision_cache", None)
                    kwargs.pop("cached_image_features", None)
                return method(*args, **kwargs)
            _method(stack, model, "get_input_embeddings", embeddings)
    return window
