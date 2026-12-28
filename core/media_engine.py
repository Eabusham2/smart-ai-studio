"""Real lazy image/video generation backend for Smart AI Studio.

Selected media presets keep their own generation pipelines. A selected Pro
tool may carry its routed depth budget into those pipelines. Models load only
for the active request and release afterward so media weights do not accumulate.
"""
from __future__ import annotations

import gc
from contextlib import ExitStack
import importlib.util
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import uuid
from typing import Any, Callable, Dict, Optional


def validate_media_file(path: str, kind: str) -> Dict[str, Any]:
    """Decode the written artifact before a generation route reports success."""
    source = Path(path)
    if not source.is_file() or source.stat().st_size == 0:
        raise ValueError(f"The {kind} pipeline did not write a nonempty output file.")
    if kind == "image":
        from PIL import Image
        formats = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".webp": "WEBP"}
        expected = formats.get(source.suffix.lower())
        if not expected:
            raise ValueError("Generated images must be saved as PNG, JPEG, or WebP.")
        with Image.open(source) as image:
            if image.format != expected:
                raise ValueError("The generated image contents do not match its filename format.")
            image.verify()
        with Image.open(source) as image:
            image.load()
            if image.width < 1 or image.height < 1:
                raise ValueError("The generated image has no pixels.")
            return {"format": expected, "width": image.width, "height": image.height}
    if kind != "video" or source.suffix.lower() != ".mp4":
        raise ValueError("Generated videos must be saved as MP4.")
    import imageio.v2 as imageio
    with imageio.get_reader(str(source), format="ffmpeg") as reader:
        # An MP4 header, a still image renamed to .mp4, or a nonexistent filename
        # is not evidence of a completed video generation.
        first, second = reader.get_data(0), reader.get_data(1)
        if first.ndim != 3 or second.shape != first.shape or min(first.shape[:2]) < 1:
            raise ValueError("The video does not contain decodable image frames.")
        fps = float(reader.get_meta_data().get("fps", 0))
        if not 0 < fps < 1000:
            raise ValueError("The generated video has an invalid frame rate.")
        return {"format": "MP4", "width": first.shape[1], "height": first.shape[0], "fps": fps}


class MediaGenerationEngine:
    def __init__(self) -> None:
        self.active_pipeline = None
        self.active_repo_id = ""
        self._optimized_pipeline = False
        self._pipeline_device = None
        self._pipeline_class = None
        self._process_lock = threading.Lock()
        self._owned_processes = {}

    def owned_process_ids(self):
        """Only live media workers started by this engine count toward its RAM."""
        with self._process_lock:
            processes = list(self._owned_processes.values())
        pids = [process.pid for process in processes
                if process.poll() is None and isinstance(process.pid, int)
                and not isinstance(process.pid, bool) and process.pid > 0]
        for name in ("core.gguf_image_runtime", "core.mlx_video_runtime"):
            module = sys.modules.get(name)
            hook = getattr(module, "owned_process_ids", None)
            if callable(hook):
                pids.extend(hook())
        return sorted(set(pids))

    @staticmethod
    def _torch_device():
        import torch
        from accelerator_runtime import torch_device
        return torch_device(torch)

    def unload_model(self) -> None:
        loaded = self.active_pipeline is not None
        self.active_pipeline = None
        self.active_repo_id = ""
        self._optimized_pipeline = False
        self._pipeline_device = None
        self._pipeline_class = None
        # Native isolated workers already own/release their own allocations.
        # Do not initialize heavy Torch libraries on every no-op unload.
        if loaded:
            gc.collect()
            try:
                torch = sys.modules.get("torch")
                if torch is not None:
                    from accelerator_runtime import clear_torch_caches
                    clear_torch_caches(torch)
            except Exception:
                pass

    @staticmethod
    def _model_info(model_info):
        from config.media_models import media_download_metadata
        info = dict(model_info) if isinstance(model_info, dict) else {"repo_id": str(model_info)}
        catalog = media_download_metadata(str(info.get("repo_id") or ""))
        info = {**catalog, **info}
        reason = catalog.get("download_unavailable_reason") or info.get("download_unavailable_reason")
        if reason:
            raise ValueError(str(reason))
        return info

    @staticmethod
    def _check_cancelled(cancel_event):
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("Media generation cancelled.")

    def prepare_model(self, model_info, progress_callback=None, cancel_event=None):
        """Prepare native dependencies on Load; allocate model tensors on demand."""
        try:
            info = self._model_info(model_info)
            self._check_cancelled(cancel_event)
            backend = info.get("image_backend") or info.get("video_backend")
            if backend in {"gguf", "wan_gguf", "ltx_mlx", "minimax_mlx"}:
                from core.media_assets import ensure_media_model_assets, validate_media_platform
                validate_media_platform(info)
                if backend in {"ltx_mlx", "minimax_mlx"}:
                    from core.mlx_video_runtime import validate_mlx_video_memory
                    validate_mlx_video_memory(info)
                info = ensure_media_model_assets(info, progress_callback=progress_callback, cancel_event=cancel_event)
                if backend in {"gguf", "wan_gguf"}:
                    from core.gguf_image_runtime import ensure_sd_cpp_runtime
                    from core.native_media_backends import select_runtime, image_tuning_arguments
                    executable, _alternative = select_runtime(progress_callback=progress_callback, cancel_event=cancel_event,
                                                               original=ensure_sd_cpp_runtime)
                    if backend == "gguf":
                        image_tuning_arguments(executable, info.get("gguf_architecture"),
                                               int(info.get("width", 1024)), int(info.get("height", 1024)),
                                               cancel_event=cancel_event)
                else:
                    from core.mlx_video_runtime import ensure_mlx_video_runtime
                    ensure_mlx_video_runtime(info, progress_callback=progress_callback, cancel_event=cancel_event)
            self._check_cancelled(cancel_event)
            return {"status": "loaded", "backend": backend or "diffusers-lazy", "model_info": info}
        except Exception as exc:
            if cancel_event is not None and cancel_event.is_set():
                return {"status": "cancelled"}
            return {"status": "error", "error": str(exc)}

    def _source(self, info, progress_callback=None, cancel_event=None):
        """Resolve the selected immutable component set, never a sibling model."""
        from core.hf_transfer import hf_hub_download, snapshot_download
        self._check_cancelled(cancel_event)
        repo_id = info["repo_id"]
        local = str(info.get("path") or info.get("model_path") or "")
        if local and Path(local).is_dir():
            source = Path(local)
            index = source / "model_index.json"
        elif info.get("download_required_files") and info.get("repo_revision"):
            # An immutable complete local snapshot does not need Hub metadata,
            # auth checks or a remote scan before each generation.
            from core.media_acceleration import pinned_complete_snapshot
            revision = info["repo_revision"]
            options = dict(repo_id=repo_id, revision=revision,
                           allow_patterns=info.get("download_allow_patterns") or info["download_required_files"],
                           cancel_event=cancel_event)
            source = pinned_complete_snapshot(options, info["download_required_files"])
            self._check_cancelled(cancel_event)
            if source is None:
                source = Path(snapshot_download(
                    **options,
                    progress_callback=(lambda message, _pct: progress_callback(0.05, message)) if progress_callback else None,
                ))
            index = source / "model_index.json"
        else:
            source = repo_id
            index = Path(hf_hub_download(
                repo_id=repo_id, filename="model_index.json", revision=info.get("repo_revision"),
                cancel_event=cancel_event,
            ))
        if isinstance(source, Path):
            missing = [name for name in info.get("download_required_files", [])
                       if not (source / name).is_file() or (source / name).stat().st_size == 0]
            if missing:
                raise ValueError("The selected model snapshot is incomplete: " + ", ".join(missing[:5]))
        self._check_cancelled(cancel_event)
        return str(source), index

    @staticmethod
    def _pipeline_index(index):
        data = json.loads(index.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("The model's Diffusers pipeline manifest is invalid.")
        components = {key for key, value in data.items() if not key.startswith("_")
                      and isinstance(value, list) and len(value) == 2 and all(value)}
        if not components:
            raise ValueError(
                "This repository does not declare loadable Diffusers components. "
                "A packed MLX model needs its publisher's matching runtime; it cannot be loaded as a Diffusers pipeline."
            )
        required = {
            "Flux2KleinPipeline": {"scheduler", "text_encoder", "tokenizer", "transformer", "vae"},
            "WanPipeline": {"scheduler", "text_encoder", "tokenizer", "transformer", "vae"},
            "CogVideoXPipeline": {"scheduler", "text_encoder", "tokenizer", "transformer", "vae"},
            "StableDiffusionXLPipeline": {"scheduler", "text_encoder", "text_encoder_2", "tokenizer", "tokenizer_2", "unet", "vae"},
        }.get(data.get("_class_name"), set())
        missing = required - components
        if missing:
            raise ValueError("The Diffusers pipeline manifest is missing components: " + ", ".join(sorted(missing)))
        return data

    @staticmethod
    def _prepare_cogvideox_mps_scheduler(pipe, device):
        """Keep CogVideoX scaled-linear scheduler math representable on MPS."""
        scheduler = getattr(pipe, "scheduler", None)
        if device != "mps" or type(scheduler).__name__ not in {
                "CogVideoXDDIMScheduler", "CogVideoXDPMScheduler"}:
            return
        import torch
        # Diffusers constructs these schedules in float64 on CPU. Combining
        # their scalar coefficients with MPS latents attempts an unsupported
        # float64 conversion. Cast the coefficients before any device transfer;
        # keep timesteps integer and all other pipeline/model dtypes unchanged.
        for name in ("betas", "alphas", "alphas_cumprod", "final_alpha_cumprod"):
            tensor = getattr(scheduler, name, None)
            if getattr(tensor, "dtype", None) == torch.float64:
                setattr(scheduler, name, tensor.to(dtype=torch.float32))

    def _load_pipeline(self, model_info, progress_callback=None, cancel_event=None, *, generation_options=None):
        import torch
        from diffusers import DiffusionPipeline
        from core.hf_transfer import run_hf_operation

        info = self._model_info(model_info)
        repo_id = info["repo_id"]
        source, index_path = self._source(info, progress_callback, cancel_event)
        index = self._pipeline_index(index_path)
        device = self._torch_device()
        dtype_name = info.get("diffusers_dtype", "float16") if device in ("cuda", "xpu", "mps") else "float32"
        dtype = getattr(torch, dtype_name)
        kwargs = {"torch_dtype": dtype, "low_cpu_mem_usage": True, "use_safetensors": True}
        if Path(source).is_dir():
            kwargs["local_files_only"] = True
        elif info.get("repo_revision"):
            kwargs["revision"] = info["repo_revision"]
        if info.get("diffusers_variant"):
            kwargs["variant"] = info["diffusers_variant"]

        def load():
            # Wan's published recipe keeps its VAE in FP32. Casting that component
            # to the transformer's BF16/FP16 dtype can corrupt decoded frames.
            if info.get("diffusers_vae_dtype"):
                import diffusers
                vae_class = getattr(diffusers, index["vae"][1])
                vae_kwargs = {key: value for key, value in kwargs.items() if key != "torch_dtype"}
                kwargs["vae"] = vae_class.from_pretrained(
                    source, subfolder="vae", torch_dtype=getattr(torch, info["diffusers_vae_dtype"]), **vae_kwargs,
                )
            return DiffusionPipeline.from_pretrained(source, **kwargs)

        pipe = run_hf_operation(load, cancel_event=cancel_event)
        # Own the partially placed pipeline too, so failure cleanup still runs.
        self.active_pipeline = pipe
        from core.media_learning import apply_saved_media_adapter
        apply_saved_media_adapter(pipe, repo_id)
        if index.get("_class_name") == "CogVideoXPipeline":
            self._prepare_cogvideox_mps_scheduler(pipe, device)

        from core.media_acceleration import configure_pipeline
        self._pipeline_device, self._pipeline_class = device, index.get("_class_name")
        self._optimized_pipeline = configure_pipeline(
            pipe, torch, device, self._pipeline_class, generation_options,
        )
        if self._optimized_pipeline and progress_callback:
            progress_callback(0.10, f"Using optimized {device.upper()} media placement")

        self.active_pipeline = pipe
        self.active_repo_id = repo_id
        return pipe

    @staticmethod
    def _call_pipeline(pipe, kwargs, callback):
        # Retrying every TypeError used to run inference twice, masking errors in
        # the actual model. Only pass the callback when this pipeline accepts it.
        parameters = inspect.signature(pipe.__call__).parameters
        if "callback_on_step_end" in parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
            kwargs["callback_on_step_end"] = callback
        return pipe(**kwargs)

    def _call_optimized_pipeline(self, pipe, kwargs, callback, model_info,
                                 progress_callback, cancel_event):
        from core.media_acceleration import _allocation_failure, configure_pipeline
        try:
            return self._call_pipeline(pipe, kwargs, callback)
        except Exception as error:
            if not self._optimized_pipeline or not _allocation_failure(error):
                raise
        # The original sampler may have partially consumed its random stream.
        # Restart from the same requested seed, preserving all other kwargs.
        # Only an explicit allocation error from an optimized route is retried.
        self._check_cancelled(cancel_event)
        import torch
        from accelerator_runtime import clear_torch_caches
        if progress_callback:
            progress_callback(0.12, "Accelerator memory unavailable; retrying with original placement")
        self._optimized_pipeline = False
        if hasattr(pipe, "remove_all_hooks"):
            pipe.remove_all_hooks()
        pipe.to("cpu")
        gc.collect()
        clear_torch_caches(torch)
        configure_pipeline(pipe, torch, self._pipeline_device, self._pipeline_class)
        kwargs["generator"] = self._generator(model_info)
        return self._call_pipeline(pipe, kwargs, callback)

    def _call_recurrent_pipeline(self, pipe, kwargs, callback, passes, cancel_event):
        from core.recurrent_depth import UnsupportedRecurrenceError
        from core.recurrent_depth_media import media_depth_scope
        from core.media_depth_policy import unsupported_media_report, validated_media_report
        with ExitStack() as stack:
            try:
                receipt = stack.enter_context(media_depth_scope(
                    pipe, passes, cancelled=cancel_event.is_set if cancel_event is not None else None))
            except UnsupportedRecurrenceError as error:
                # Capability refusal precedes inference. A failure in an
                # installed recurrent graph never retries ordinary generation.
                receipt = unsupported_media_report(error, passes)
            result = self._call_pipeline(pipe, kwargs, callback)
        return result, validated_media_report(receipt, passes)

    @staticmethod
    def _preview(path, kind, callback):
        if callback is None:
            return
        from PIL import Image
        if kind == "image":
            with Image.open(path) as image:
                preview = image.convert("RGBA" if "A" in image.getbands() else "RGB")
        else:
            import imageio.v2 as imageio
            with imageio.get_reader(path, format="ffmpeg") as reader:
                preview = Image.fromarray(reader.get_data(0)).convert("RGB")
        preview.thumbnail((768, 768))
        try:
            callback({"kind": kind, "image": preview, "label": "Generated image" if kind == "image" else "Generated video frame"})
        except Exception:
            # Closing a preview widget cannot invalidate a completed media file.
            pass

    def _finish_output(self, temporary, output_path, kind, repo_id, backend,
                       progress_callback, preview_callback, cancel_event, *, recurrent_depth=None):
        details = validate_media_file(temporary, kind)
        self._check_cancelled(cancel_event)
        os.replace(temporary, output_path)
        result = {"status": "success", "path": output_path, "repo_id": repo_id, "backend": backend, **details}
        # The validated, atomically published file is already complete.
        # A final preview/progress notification (including late cancellation)
        # cannot turn that successful artifact into a failed generation.
        try:
            self._preview(output_path, kind, preview_callback)
            if progress_callback:
                progress_callback(1.0, f"{kind.title()} complete")
        except Exception:
            import logging
            logging.getLogger(__name__).debug("Final media UI notification did not complete", exc_info=True)
        if recurrent_depth is not None:
            from core.media_depth_policy import record_media_execution
            result["recurrent_depth"] = recurrent_depth
            record_media_execution(recurrent_depth, kind=kind)
        return result

    def _generator(self, model_info):
        import torch
        device = "cuda" if self._torch_device() == "cuda" else "cpu"
        return torch.Generator(device=device).manual_seed(int(model_info.get("seed", 42)))

    def generate_image(
        self,
        model_info: Dict[str, Any],
        prompt: str,
        output_path: Optional[str] = None,
        progress_callback: Optional[Callable[[float, str], None]] = None,
        preview_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_event=None,
        image_path: Optional[str] = None,
        recurrent_passes: Optional[int] = None,
        reference_images: Optional[list[str]] = None,
    ) -> Dict[str, Any]:
        repo_id = str(model_info.get("repo_id") or "").strip()
        if not repo_id:
            return {"status": "error", "error": "Image model has no repository ID."}
        prompt = str(prompt or "").strip()
        if not prompt:
            return {"status": "error", "error": "Image prompt is empty."}

        output_path = os.path.abspath(output_path or f"image_{uuid.uuid4().hex}.png")
        temporary = str(Path(output_path).with_name(f".smartai-{uuid.uuid4().hex}{Path(output_path).suffix}"))
        depth_receipt_path = None

        try:
            from core.media_depth_policy import resolve_media_passes, validated_media_report
            depth_passes = resolve_media_passes(recurrent_passes)
            depth_options = {"recurrent_passes": depth_passes} if depth_passes > 1 else {}
            model_info = self._model_info(model_info)
            if Path(output_path).suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
                raise ValueError("Generated images must be saved as PNG, JPEG, or WebP.")
            steps = max(1, int(model_info.get("inference_steps", 30) or 30))
            self._check_cancelled(cancel_event)
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            if progress_callback:
                progress_callback(0.03, "Preparing image pipeline")
            backend_hint = str(model_info.get("image_backend") or "diffusers").lower()
            if image_path and reference_images is not None:
                raise ValueError("Specify image_path or reference_images, not both.")
            references = list(reference_images or ([image_path] if image_path else []))
            if references:
                from core.media_inputs import reference_media_capabilities, validate_image_references
                count = reference_media_capabilities({**model_info, "model_type": "image"}).get("image", 0)
                if not count:
                    raise ValueError("Selected image pipeline does not support reference images.")
                validate_image_references(references, count)
            if backend_hint == "gguf":
                from core.media_assets import ensure_media_model_assets
                from core.gguf_image_runtime import generate_gguf_image
                model_info = ensure_media_model_assets(model_info, progress_callback=progress_callback, cancel_event=cancel_event)
                result = generate_gguf_image(
                    model_info, prompt, temporary, steps=steps,
                    width=int(model_info.get("width", 1024)), height=int(model_info.get("height", 1024)),
                    seed=int(model_info.get("seed", 42)), reference_images=references or None,
                    progress_callback=progress_callback, preview_callback=preview_callback, cancel_event=cancel_event,
                    **depth_options,
                )
                if result.get("status") != "success":
                    return result
                depth = validated_media_report(result.get("recurrent_depth"), depth_passes) if depth_options else None
                return self._finish_output(temporary, output_path, "image", repo_id, "gguf",
                                           progress_callback, preview_callback, cancel_event, recurrent_depth=depth)
            if backend_hint == "bonsai_mlx":
                from core.bonsai_image_runtime import generate_bonsai_image
                result = generate_bonsai_image(model_info, prompt, temporary, steps=steps,
                                              progress_callback=progress_callback, cancel_event=cancel_event,
                                              **({"image_path": references[0]} if references else {}),
                                              **({"preview_callback": preview_callback} if preview_callback is not None else {}), **depth_options)
                if result.get("status") != "success":
                    return result
                depth = validated_media_report(result.get("recurrent_depth"), depth_passes) if depth_options else None
                return self._finish_output(temporary, output_path, "image", repo_id, "bonsai_mlx",
                                           progress_callback, preview_callback, cancel_event, recurrent_depth=depth)
            if backend_hint == "mflux":
                if importlib.util.find_spec("mflux") is None:
                    return {
                        "status": "error",
                        "error": "mflux is not installed in Studio's Python runtime. Install the macOS media dependency and retry.",
                        "repo_id": repo_id,
                    }
                source, _index = self._source(model_info, progress_callback, cancel_event)
                cmd = [
                    # Console-script shebangs may refer to the CI build path
                    # after relocation; the app's owned interpreter is stable.
                    sys.executable, "-m", "mflux.models.flux2.cli.flux2_generate",
                    "--model", source,
                    "--base-model", "flux2-klein-4b",
                    "--prompt", prompt,
                    "--steps", str(max(1, steps)),
                    "--seed", str(int(model_info.get("seed", 42))),
                    "--output", temporary,
                ]
                if references:
                    cmd.extend(["--image-path", references[0]])
                for key, flag in (("width", "--width"), ("height", "--height"), ("guidance_scale", "--guidance")):
                    if model_info.get(key) is not None:
                        cmd.extend([flag, str(model_info[key])])
                try:
                    from core.media_learning import get_saved_media_adapter
                    adapter_dir = get_saved_media_adapter(repo_id)
                except Exception:
                    adapter_dir = None
                if adapter_dir is not None:
                    lora_files = sorted(
                        str(path)
                        for path in adapter_dir.rglob("*.safetensors")
                        if path.is_file() and path.stat().st_size > 0
                    )
                    if not lora_files:
                        return {
                            "status": "error",
                            "error": "A learned mflux adapter exists but no reloadable .safetensors LoRA was found.",
                            "repo_id": repo_id,
                        }
                    cmd.extend(["--lora-paths", lora_files[-1], "--lora-scales", "1.0"])
                if progress_callback:
                    progress_callback(0.12, "Rendering image")
                if depth_options:
                    from core.recurrent_depth_media import media_depth_command
                    depth_receipt_path = temporary + ".depth.json"
                    cmd = media_depth_command(cmd, depth_passes, depth_receipt_path)
                from core.hf_transfer import hf_subprocess_command
                process = subprocess.Popen(hf_subprocess_command(cmd), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                with self._process_lock:
                    self._owned_processes[process.pid] = process
                try:
                    while True:
                        self._check_cancelled(cancel_event)
                        try:
                            stdout, stderr = process.communicate(timeout=0.5)
                            break
                        except subprocess.TimeoutExpired:
                            if progress_callback:
                                progress_callback(0.12, "Rendering image with mflux")
                finally:
                    try:
                        if process.poll() is None:
                            process.terminate()
                            try:
                                process.communicate(timeout=5)
                            except subprocess.TimeoutExpired:
                                process.kill()
                                process.communicate()
                    finally:
                        with self._process_lock:
                            self._owned_processes.pop(process.pid, None)
                if process.returncode != 0:
                    return {
                        "status": "error",
                        "error": (stderr or stdout or "mflux generation failed").strip(),
                        "repo_id": repo_id,
                    }
                depth = None
                if depth_options:
                    from core.recurrent_depth_media import read_media_depth_receipt
                    depth = validated_media_report(read_media_depth_receipt(depth_receipt_path, depth_passes), depth_passes)
                return self._finish_output(temporary, output_path, "image", repo_id, "mflux",
                                           progress_callback, preview_callback, cancel_event, recurrent_depth=depth)

            if backend_hint != "diffusers":
                raise ValueError(f"Unsupported image runtime: {backend_hint}.")
            pipe = self._load_pipeline(model_info, progress_callback, cancel_event,
                                       generation_options=None if depth_options else model_info)
            if progress_callback:
                progress_callback(0.12, "Model ready")

            def _step_callback(_pipe, step, _timestep, callback_kwargs):
                self._check_cancelled(cancel_event)
                if progress_callback:
                    frac = min(0.95, 0.12 + 0.80 * ((int(step) + 1) / max(1, steps)))
                    progress_callback(frac, f"Denoising {int(step) + 1}/{max(1, steps)}")
                if preview_callback is not None and callback_kwargs.get("latents") is not None:
                    try:
                        from core.media_live_preview import latent_image
                        preview = latent_image(callback_kwargs["latents"], width=int(model_info.get("width") or 1024),
                                               height=int(model_info.get("height") or 1024))
                        if preview is not None:
                            preview_callback({"kind":"image", "image":preview, "label":"Live latent projection (not final pixels)"})
                    except Exception:
                        self._check_cancelled(cancel_event)
                return callback_kwargs

            call_kwargs = {
                "prompt": prompt,
                "num_inference_steps": max(1, steps),
                "generator": self._generator(model_info),
            }
            for key in ("guidance_scale", "width", "height"):
                if model_info.get(key) is not None:
                    call_kwargs[key] = model_info[key]
            if references:
                if "image" not in inspect.signature(pipe.__call__).parameters:
                    raise ValueError("Loaded image pipeline does not expose image conditioning.")
                from PIL import Image
                images = []
                for path in references:
                    with Image.open(path) as image:
                        images.append(image.convert("RGB"))
                call_kwargs["image"] = images if len(images) > 1 else images[0]
            depth = None
            if depth_options:
                result, depth = self._call_recurrent_pipeline(pipe, call_kwargs, _step_callback, depth_passes, cancel_event)
            else:
                result = self._call_optimized_pipeline(pipe, call_kwargs, _step_callback, model_info,
                                                       progress_callback, cancel_event)
            images = getattr(result, "images", None)
            if images is None or len(images) == 0:
                return {"status": "error", "error": "Image pipeline returned no image."}
            images[0].save(temporary)
            return self._finish_output(temporary, output_path, "image", repo_id, "diffusers",
                                       progress_callback, preview_callback, cancel_event, recurrent_depth=depth)
        except Exception as exc:
            return {"status": "error", "error": str(exc), "repo_id": repo_id}
        finally:
            if depth_receipt_path is not None:
                Path(depth_receipt_path).unlink(missing_ok=True)
            Path(temporary).unlink(missing_ok=True)
            pipe = None
            self.unload_model()

    def generate_video(
        self,
        model_info: Dict[str, Any],
        prompt: str,
        output_path: Optional[str] = None,
        frames: int = 49,
        progress_callback: Optional[Callable[[float, str], None]] = None,
        preview_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_event=None,
        recurrent_passes: Optional[int] = None,
        image_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        repo_id = str(model_info.get("repo_id") or "").strip()
        if not repo_id:
            return {"status": "error", "error": "Video model has no repository ID."}
        prompt = str(prompt or "").strip()
        if not prompt:
            return {"status": "error", "error": "Video prompt is empty."}

        output_path = os.path.abspath(output_path or f"video_{uuid.uuid4().hex}.mp4")
        temporary = str(Path(output_path).with_name(f".smartai-{uuid.uuid4().hex}.mp4"))

        try:
            from core.media_depth_policy import resolve_media_passes, validated_media_report
            depth_passes = resolve_media_passes(recurrent_passes)
            depth_options = {"recurrent_passes": depth_passes} if depth_passes > 1 else {}
            model_info = self._model_info(model_info)
            if Path(output_path).suffix.lower() != ".mp4":
                raise ValueError("Generated videos must be saved as MP4.")
            steps = max(1, int(model_info.get("inference_steps", 30) or 30))
            self._check_cancelled(cancel_event)
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            if progress_callback:
                progress_callback(0.03, "Preparing video pipeline")
            backend = str(model_info.get("video_backend") or "diffusers")
            if image_path:
                from core.media_inputs import reference_media_capabilities, validate_image_references
                if not reference_media_capabilities({**model_info, "model_type": "video"}).get("image"):
                    raise ValueError("Selected video pipeline does not support reference images.")
                validate_image_references([image_path], 1)
                model_info["image_path"] = str(Path(image_path).resolve())
            if backend in {"wan_gguf", "ltx_mlx", "minimax_mlx"}:
                from core.media_assets import ensure_media_model_assets, validate_media_platform
                validate_media_platform(model_info)
                if backend in {"ltx_mlx", "minimax_mlx"}:
                    from core.mlx_video_runtime import validate_mlx_video_memory
                    validate_mlx_video_memory(model_info, frames=frames)
                model_info = ensure_media_model_assets(model_info, progress_callback=progress_callback, cancel_event=cancel_event)
                if backend == "wan_gguf":
                    from core.wan_gguf_runtime import generate_wan_gguf_video as generate_native_video
                else:
                    from core.mlx_video_runtime import generate_mlx_video as generate_native_video
                result = generate_native_video(
                    model_info, prompt, temporary, frames=int(frames),
                    progress_callback=progress_callback, preview_callback=preview_callback, cancel_event=cancel_event,
                    **depth_options,
                )
                if result.get("status") != "success":
                    return result
                depth = validated_media_report(result.get("recurrent_depth"), depth_passes) if depth_options else None
                return self._finish_output(temporary, output_path, "video", repo_id, backend,
                                           progress_callback, preview_callback, cancel_event, recurrent_depth=depth)
            if backend != "diffusers":
                raise ValueError(f"Unsupported video runtime: {backend}.")
            from diffusers.utils import export_to_video
            pipe = self._load_pipeline(model_info, progress_callback, cancel_event,
                                       generation_options=None if depth_options else {**model_info, "frames": frames})
            if progress_callback:
                progress_callback(0.12, "Model ready")

            def _step_callback(_pipe, step, _timestep, callback_kwargs):
                self._check_cancelled(cancel_event)
                if progress_callback:
                    frac = min(0.92, 0.12 + 0.75 * ((int(step) + 1) / max(1, steps)))
                    progress_callback(frac, f"Generating video {int(step) + 1}/{max(1, steps)}")
                if preview_callback is not None and callback_kwargs.get("latents") is not None:
                    try:
                        from core.media_live_preview import latent_image
                        layout = "btchw" if "CogVideo" in type(_pipe).__name__ else "bcthw" if "Wan" in type(_pipe).__name__ else None
                        preview = latent_image(callback_kwargs["latents"], video_layout=layout) if layout else None
                        if preview is not None:
                            preview_callback({"kind":"video", "image":preview, "label":"Live temporal latent projection (not decoded video)"})
                    except Exception:
                        self._check_cancelled(cancel_event)
                return callback_kwargs

            call_kwargs = {
                "prompt": prompt,
                "num_frames": max(2, int(frames)),
                "num_inference_steps": max(1, steps),
                "generator": self._generator(model_info),
            }
            for key in ("guidance_scale", "width", "height"):
                if model_info.get(key) is not None:
                    call_kwargs[key] = model_info[key]
            depth = None
            if depth_options:
                result, depth = self._call_recurrent_pipeline(pipe, call_kwargs, _step_callback, depth_passes, cancel_event)
            else:
                result = self._call_optimized_pipeline(pipe, call_kwargs, _step_callback, model_info,
                                                       progress_callback, cancel_event)
            frame_sets = getattr(result, "frames", None)
            if frame_sets is None or len(frame_sets) == 0:
                return {"status": "error", "error": "Video pipeline returned no frames."}
            # Diffusers can return a batch as a 5D numpy array, a nested list of
            # PIL frames, or an unbatched sequence. Numpy truth testing is invalid.
            first = frame_sets[0]
            batched = getattr(frame_sets, "ndim", 0) == 5 or isinstance(first, (list, tuple)) or getattr(first, "ndim", 0) == 4
            frames_out = first if batched else frame_sets
            if len(frames_out) < 2:
                raise ValueError("Video pipeline returned fewer than two frames.")
            if progress_callback:
                progress_callback(0.95, "Encoding video")
            export_to_video(frames_out, temporary, fps=int(model_info.get("fps", 16)))
            return self._finish_output(temporary, output_path, "video", repo_id, "diffusers",
                                       progress_callback, preview_callback, cancel_event, recurrent_depth=depth)
        except Exception as exc:
            return {"status": "error", "error": str(exc), "repo_id": repo_id}
        finally:
            Path(temporary).unlink(missing_ok=True)
            pipe = None
            self.unload_model()
