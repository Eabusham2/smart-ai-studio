"""Capabilities for media conditioning paths actually wired in Studio."""
from __future__ import annotations


def reference_media_capabilities(info):
    """Return supported input types and maximum counts; empty means text-only."""
    kind, repo = info.get("model_type"), info.get("repo_id")
    if kind == "image":
        backend = info.get("image_backend") or "diffusers"
        if backend == "gguf" and info.get("gguf_architecture") in {"qwen_image", "qwen_image_2_1"}:
            return {"image": 3}
        if backend == "bonsai_mlx" and repo == "prism-ml/bonsai-image-ternary-4B-mlx-2bit":
            return {"image": 1}
        if backend == "mflux" and repo == "mlx-community/flux2-klein-4b-4bit":
            return {"image": 1}
        if backend == "diffusers" and repo in {"black-forest-labs/FLUX.2-klein-4B",
                                                "prism-ml/bonsai-image-ternary-4B-unpacked"}:
            return {"image": 3}
    if kind == "audio" and info.get("audio_backend") == "stable_audio_3" and str(repo).startswith("stabilityai/stable-audio-3-small-"):
        return {"audio": 1}
    if info.get("model_type") == "video" and info.get("video_backend") in {"ltx_mlx", "minimax_mlx"}:
        return {"image": 1}
    return {}


def validate_image_references(paths, maximum):
    from PIL import Image
    if len(paths) > maximum:
        raise ValueError(f"This media model accepts at most {maximum} reference image(s).")
    for path in paths:
        with Image.open(path) as image:
            image.verify()
