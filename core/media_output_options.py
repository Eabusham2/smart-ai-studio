"""Model-scoped media tool output options; no hardware memory budgets.

The declared model envelope is the largest configuration Studio offers by
default, not a promise that a particular device can allocate it. Native
backends retain their existing memory checks and their own hard constraints.
"""
from __future__ import annotations

import math

VISUAL_ARGUMENTS = {"width": "optional integer pixels; max/alignment from media_list_models",
                    "height": "optional integer pixels; max/alignment from media_list_models"}
VIDEO_ARGUMENTS = {"frames": "optional integer frame count within model limits",
                   "fps": "optional integer frames per second within model limits",
                   "duration_seconds": "optional video duration in seconds (instead of frames)"}
AUDIO_ARGUMENTS = {"duration_seconds": "optional audio duration in seconds if model supports it"}
ALL_ARGUMENTS = {**VISUAL_ARGUMENTS, **VIDEO_ARGUMENTS,
                 "duration_seconds": "optional video/audio duration in seconds; see model limits"}


def _whole(value, key):
    if isinstance(value, bool):
        raise ValueError(f"{key} must be a whole number")
    try:
        number = float(value)
        if not math.isfinite(number) or not number.is_integer():
            raise ValueError
        return int(number)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{key} must be a whole number") from None


def _positive(value, key):
    try:
        result = float(value)
        if isinstance(value, bool) or not math.isfinite(result) or result <= 0:
            raise ValueError
        return result
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{key} must be a positive finite number") from None


def output_options(info):
    kind = info["model_type"]
    repo = str(info.get("repo_id", "")).lower()
    if kind == "audio":
        backend = str(info.get("audio_backend", "")).lower()
        stable = info.get("audio_variant") in {"small-music", "small-sfx"} or "stable-audio-3-small" in repo
        duration_capable = stable or backend in {"stable_audio_3", "stable_audio_tools", "moss", "moss_soundeffect", "moss_soundeffect_v2"}
        limit = info.get("max_duration_seconds", 120 if stable else info.get("duration_seconds", 10) if duration_capable else None)
        if duration_capable and limit is not None:
            limit = _positive(limit, "max_duration_seconds")
            if stable:
                limit = min(limit, 120)
        else:
            limit = None
        return {"supports_duration": limit is not None, "max_duration_seconds": limit,
                "default_duration_seconds": limit,
                "limit_source": "native Stable Audio Small 120s limit" if stable else "configured model envelope" if limit else "duration determined by model"}
    backend = str(info.get("image_backend" if kind == "image" else "video_backend") or "diffusers")
    if kind == "image":
        alignment = 32 if info.get("gguf_architecture") == "qwen_image_2_1" or backend == "bonsai_mlx" else 16 if backend in {"gguf","mflux"} or "flux" in repo or "bonsai-image" in repo else 8
        minimum = 256 if backend == "bonsai_mlx" else 64
        w,h = 1024,1024
        runtime_max = 8192 if backend == "gguf" else 2048 if backend == "bonsai_mlx" else None
    else:
        alignment = 64 if backend == "ltx_mlx" else 32 if backend == "minimax_mlx" else 16
        minimum = 128 if backend in {"ltx_mlx","minimax_mlx"} else 16
        w,h = (768,512) if backend=="ltx_mlx" else (1344,768) if backend=="minimax_mlx" else (720,480) if "cogvideo" in repo else (832,480)
        runtime_max = 2048 if backend in {"ltx_mlx","minimax_mlx"} else None
    def dimension(key, default):
        value = _whole(info.get("max_"+key, info.get(key, default)), "max_"+key)
        if runtime_max is not None:
            value = min(value, runtime_max)
        value -= value % alignment
        if value < minimum:
            raise ValueError(f"Configured {key} is below the model's supported minimum")
        return value
    maximum = {"width": dimension("width",w), "height": dimension("height",h)}
    result = {"max_resolution": maximum, "default_resolution": dict(maximum),
              "min_dimension": minimum, "resolution_multiple": alignment,
              "limit_source": "model-configured/preset output envelope (not a device memory guarantee)"}
    if runtime_max is not None:
        result["runtime_dimension_ceiling"] = runtime_max
        # Runtime parser acceptance alone doesn't establish a supported model
        # resolution; e.g. 8192px Qwen diffusion can exceed physical memory.

    if kind == "video":
        # Existing native temporal latents require distinct frame lattices.
        stride, offset, min_frames = (8,1,9) if backend=="ltx_mlx" else (17,5,5) if backend=="minimax_mlx" else (4,1,5) if backend=="wan_gguf" or "wan" in repo or "cogvideo" in repo else (1,0,2)
        frame_default = 33 if backend in {"ltx_mlx","wan_gguf"} else 124 if backend=="minimax_mlx" else 49
        maximum_frames = _whole(info.get("max_frames",info.get("frames",frame_default)),"max_frames")
        if backend in {"ltx_mlx","minimax_mlx"}:
            maximum_frames = min(maximum_frames,721)
        maximum_frames -= (maximum_frames-offset)%stride
        if maximum_frames < min_frames:
            raise ValueError("Configured frame limit is below the model minimum")
        fps = _whole(info.get("fps",24 if backend in {"ltx_mlx","minimax_mlx"} else 8 if "cogvideo" in repo else 16),"fps")
        max_fps = 24 if backend=="minimax_mlx" else 60 if backend=="ltx_mlx" else 120 if backend=="wan_gguf" else _whole(info.get("max_fps",fps),"max_fps")
        min_fps = 24 if backend=="minimax_mlx" else 1
        if not min_fps <= fps <= max_fps:
            raise ValueError("Configured frame rate falls outside the model limits")
        result.update(max_frames=maximum_frames,default_frames=maximum_frames,min_frames=min_frames,
                      frame_multiple=stride,frame_offset=offset,min_fps=min_fps,max_fps=max_fps,default_fps=fps,
                      max_duration_seconds=maximum_frames/fps,
                      max_duration_note="At default fps; at another fps, max seconds = max_frames / fps.")
    return result


def resolve_output_options(info, args):
    """Validate before a model is loaded; return per-call settings only."""
    caps = output_options(info)
    kind = info["model_type"]
    allowed = VISUAL_ARGUMENTS if kind=="image" else {**VISUAL_ARGUMENTS,**VIDEO_ARGUMENTS} if kind=="video" else AUDIO_ARGUMENTS
    invalid = [key for key in ALL_ARGUMENTS if args.get(key) is not None and key not in allowed]
    if invalid:
        raise ValueError(f"{', '.join(invalid)} not supported for {kind} generation")
    values = {}
    if kind=="audio":
        duration = args.get("duration_seconds")
        if duration is not None and not caps["supports_duration"]:
            raise ValueError("This model determines its own audio duration")
        if caps["supports_duration"]:
            duration = caps["default_duration_seconds"] if duration is None else _positive(duration,"duration_seconds")
            if duration > caps["max_duration_seconds"]:
                raise ValueError(f"Audio duration exceeds the selected model's {caps['max_duration_seconds']:g}s maximum")
            values["duration_seconds"] = duration
        return values
    for key in ("width","height"):
        value = _whole(args[key],key) if args.get(key) is not None else caps["default_resolution"][key]
        if value < caps["min_dimension"] or value > caps["max_resolution"][key] or value % caps["resolution_multiple"]:
            raise ValueError(f"{key} must be a multiple of {caps['resolution_multiple']} between {caps['min_dimension']} and {caps['max_resolution'][key]}")
        values[key] = value
    if kind=="video":
        fps = _whole(args["fps"],"fps") if args.get("fps") is not None else caps["default_fps"]
        if not caps["min_fps"] <= fps <= caps["max_fps"]:
            raise ValueError(f"fps must be between {caps['min_fps']} and {caps['max_fps']}")
        maximum, stride, offset, minimum = (caps[k] for k in ("max_frames","frame_multiple","frame_offset","min_frames"))
        if args.get("frames") is not None and args.get("duration_seconds") is not None:
            raise ValueError("Specify frames or duration_seconds, not both")
        if args.get("duration_seconds") is not None:
            requested = _positive(args["duration_seconds"],"duration_seconds")*fps
            if requested > maximum + 1e-8 or requested < minimum - stride/2:
                raise ValueError(f"Duration is outside the selected model's frame range at {fps} fps")
            frames = min(maximum,max(minimum,offset+math.floor((requested-offset)/stride+0.5)*stride))
        else:
            frames = _whole(args["frames"],"frames") if args.get("frames") is not None else maximum
        if not minimum <= frames <= maximum or (frames-offset)%stride:
            raise ValueError(f"frames must be between {minimum} and {maximum} and satisfy {stride}n+{offset}")
        values.update(fps=fps,frames=frames)
    return values
