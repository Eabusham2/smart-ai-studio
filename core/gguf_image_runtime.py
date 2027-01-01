"""Run selected GGUF image components with Studio's bundled native media CLI.

The executable is built from the pinned publisher sources during packaging.
Users need neither a compiler nor a second Python environment. Generation uses
only the local files selected by the catalog; this module downloads no weights.
"""
from __future__ import annotations

from collections import deque
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import queue
import re
import signal
import subprocess
import tempfile
import threading
import time


SD_CPP_COMMIT = "400a53052b71177602590abfb33f8a39829d7d0a"
GGML_COMMIT = "1b15aef807daf06dd5b1818970f53a1f1855fc73"
SOURCE_ARCHIVES = (
    ("stable-diffusion", f"https://codeload.github.com/leejet/stable-diffusion.cpp/zip/{SD_CPP_COMMIT}",
     "ac526edc363de16128058376735242e4513371dae1ddc876bbe585cc44000b51"),
    ("ggml", f"https://codeload.github.com/leejet/ggml/zip/{GGML_COMMIT}",
     "11b905b7058318d5fab97ec8cb961d3dce73f750e126fc165fb68b8e7e692a35"),
)
# Exact gitlink in the pinned stable-diffusion.cpp tree; only CUDA builds need it.
CUTLASS_COMMIT = "ad7b2f5e84fcfa124cb02b91d5bd26d238c0459e"
CUTLASS_SOURCE_ARCHIVE = (
    "cutlass", f"https://codeload.github.com/NVIDIA/cutlass/zip/{CUTLASS_COMMIT}",
    "89a26ca817ba8a6cc6b55fc7cb4bccaa7db91fe6a4433c2a655f52b4686cdee4",
)


def media_source_archives(backend):
    return SOURCE_ARCHIVES + (CUTLASS_SOURCE_ARCHIVE,) if backend == "cuda" else SOURCE_ARCHIVES


RECEIPT_NAME = "smartai-gguf-media.json"
_PROCESSES = {}
_PROCESS_LOCK = threading.Lock()
_PROBED = set()
_ACCELERATOR_BY_EXECUTABLE = {}
_STEP = re.compile(r"(?:step\s*[:=]?\s*|\|\s*)(\d+)\s*/\s*(\d+)", re.IGNORECASE)
_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


class GGUFMediaCancelled(RuntimeError):
    pass


def _check_cancelled(cancel_event):
    if cancel_event is not None and cancel_event.is_set():
        raise GGUFMediaCancelled("Native media generation cancelled; installed model files were kept.")


def _notify(callback, fraction, message):
    if callback is not None:
        callback(float(fraction), str(message))


def owned_process_ids():
    with _PROCESS_LOCK:
        return sorted(pid for pid, process in _PROCESSES.items() if process.poll() is None)


def _stop_process(process):
    if process.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except (OSError, subprocess.TimeoutExpired):
            process.terminate()
    else:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            process.kill()
        else:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        process.wait(timeout=3)


def native_media_loader_env(env, executable, *, windows=None, python_root=None):
    """Resolve OpenSSL from the owned Python distribution, not the global PATH.

    Windows sd-cli and stable-diffusion.dll link OpenSSL 3 dynamically. The
    portable/private Python runtime already contains the matching DLL pair;
    only a child process needs this search directory. Do not copy dependencies
    into receipt-verified native folders or modify system/user PATH.
    """
    if windows is None:
        windows = os.name == "nt"
    if not windows or Path(executable).name.lower() != "sd-cli.exe":
        return env
    import sys
    roots = ([Path(python_root)] if python_root is not None else
             [Path(sys.executable).resolve().parent, Path(sys.base_prefix).resolve(),
              Path(__file__).resolve().parents[1] / "runtime/python"])
    for root in roots:
        directory = root / "DLLs"
        names = ("libssl-3-x64.dll", "libcrypto-3-x64.dll")
        if all((directory / name).is_file() and (directory / name).stat().st_size > 0
               for name in names):
            child = dict(env)
            path = child.get("PATH", "")
            child["PATH"] = ";".join(filter(None, [str(directory), path]))
            return child
    return env


def run_gguf_media_command(command, *, cancel_event=None, progress_callback=None, preview_poll=None,
                           cwd=None, label="Native media generation", timeout=None, xe_unmasked_attention=False, identity_scale=False, xe_quant_tile=False):
    """Run an owned native process, including cancellable video encoding.

    Progress is read from the actual CLI step counter. Stage resets cannot move
    the progress bar backwards, and success here never claims a valid output.
    The image/video caller must decode the resulting file before reporting it.
    """
    _check_cancelled(cancel_event)
    command = [str(value) for value in command]
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    env.pop("SMARTAI_XE_UNMASKED_ATTENTION", None)
    if xe_unmasked_attention:
        env["SMARTAI_XE_UNMASKED_ATTENTION"] = "1"
    env.pop("SMARTAI_MEDIA_IDENTITY_SCALE", None)
    if identity_scale:
        env["SMARTAI_MEDIA_IDENTITY_SCALE"] = "1"
    env.pop("SMARTAI_XE_FP16_TILE_EXPERIMENT", None)
    if xe_quant_tile:
        env["SMARTAI_XE_FP16_TILE_EXPERIMENT"] = "256x128"
    if Path(command[0]).parent.name in {"gguf-media-cuda", "recurrent-media-cuda"}:
        from accelerator_runtime import cuda_runtime_env
        env = cuda_runtime_env(Path(__file__).resolve().parents[1], env)
    if Path(command[0]).name in {"sd-cli", "sd-cli.exe"}:
        # This pin expects a single library in this override, not a directory.
        # Its normal discovery already searches beside the bundled executable.
        env.pop("GGML_BACKEND_PATH", None)
        env = native_media_loader_env(env, command[0])
    options = ({"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0) |
                getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)} if os.name == "nt"
               else {"start_new_session": True})
    process = subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                               errors="replace", bufsize=1, **options)
    with _PROCESS_LOCK:
        _PROCESSES[process.pid] = process
    messages = queue.Queue()
    tail = deque(maxlen=500)

    def read_output():
        try:
            for line in process.stdout:
                messages.put(_ANSI.sub("", line.rstrip())[-3000:])
        finally:
            process.stdout.close()

    reader = threading.Thread(target=read_output, daemon=True)
    reader.start()
    deadline = time.monotonic() + timeout if timeout is not None else None
    progress = 0.0
    try:
        while process.poll() is None or reader.is_alive() or not messages.empty():
            _check_cancelled(cancel_event)
            if preview_poll is not None:
                preview_poll()
            if deadline is not None and time.monotonic() > deadline:
                raise RuntimeError(f"{label} exceeded its time limit.")
            try:
                line = messages.get(timeout=0.1)
            except queue.Empty:
                continue
            tail.append(line)
            # The loader prints a similar bar measured in MB/s. Only actual
            # sampler counters measured in iterations are denoising progress.
            matched = _STEP.search(line) if ("it/s" in line or "s/it" in line or
                                              re.search(r"\bstep\s*[:=]?\s*\d+\s*/", line, re.IGNORECASE)) else None
            if matched:
                step, total = map(int, matched.groups())
                if total > 0 and 0 <= step <= total:
                    progress = max(progress, min(0.95, step / total * 0.95))
                    _notify(progress_callback, progress, f"Sampling step {step}/{total}")
            elif line and any(word in line.lower() for word in ("loading", "encoding", "decoding", "backend", "offload")):
                _notify(progress_callback, progress, line)
        code = process.wait()
        if preview_poll is not None:
            preview_poll()
        _check_cancelled(cancel_event)
        output = "\n".join(tail)
        if code:
            raise RuntimeError(f"{label} failed (exit {code}):\n{output[-12000:]}")
        return output
    except BaseException:
        _stop_process(process)
        raise
    finally:
        reader.join(timeout=1)
        with _PROCESS_LOCK:
            _PROCESSES.pop(process.pid, None)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _machine():
    value = platform.machine().lower()
    return {"amd64": "x86_64", "aarch64": "arm64"}.get(value, value)


def _relative_file(value):
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        raise ValueError("Invalid selected native media file.")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or path.as_posix() != value:
        raise ValueError("Invalid selected native media file.")
    return path


def validate_runtime_bundle(directory):
    """Check package provenance and every native dependency before execution."""
    directory = Path(directory)
    try:
        receipt = json.loads((directory / RECEIPT_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise RuntimeError("The bundled GGUF media runtime is missing or incomplete. Reinstall the current Studio package.") from error
    if (receipt.get("schema") != 1 or receipt.get("source_commit") != SD_CPP_COMMIT or
            receipt.get("ggml_commit") != GGML_COMMIT or
            receipt.get("source_archives") != [list(item) for item in media_source_archives(receipt.get("backend"))] or
            receipt.get("platform") != platform.system() or receipt.get("machine") != _machine() or
            receipt.get("native_probe") not in ({"passed", "compiled"} if receipt.get("backend") == "cuda" else {"passed"})):
        raise RuntimeError("The bundled GGUF media runtime does not match this Studio build or platform.")
    files = receipt.get("files")
    executable_name = "sd-cli.exe" if os.name == "nt" else "sd-cli"
    if not isinstance(files, dict) or executable_name not in files:
        raise RuntimeError("The bundled GGUF media runtime receipt has no executable.")
    for name, digest in files.items():
        relative = _relative_file(name)
        path = directory.joinpath(*relative.parts)
        if (path.is_symlink() or not path.is_file() or path.stat().st_size == 0 or
                not isinstance(digest, str) or _sha256(path) != digest):
            raise RuntimeError(f"The bundled GGUF media runtime file failed verification: {name}")
    actual = {path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file()}
    if actual != set(files) | {RECEIPT_NAME}:
        raise RuntimeError("The reserved GGUF media runtime directory contains unexpected files.")
    return directory / executable_name, receipt


def probe_sd_cpp_runtime(executable, *, cancel_event=None):
    """Exercise the real native CLI/API without loading any model weights."""
    version = run_gguf_media_command([executable, "--version"], cancel_event=cancel_event,
                                     label="Native media version probe", timeout=60)
    if SD_CPP_COMMIT[:7] not in version:
        raise RuntimeError("The native media executable reports a different publisher revision.")
    help_text = run_gguf_media_command([executable, "--help"], cancel_event=cancel_event,
                                       label="Native media CLI probe", timeout=60)
    for flag in ("--diffusion-model", "--llm", "--llm_vision", "--vae", "--t5xxl",
                 "--high-noise-diffusion-model", "--auto-fit", "--list-devices",
                 "--sampling-method", "--scheduler", "--sigmas",
                 "--lora-model-dir", "--lora-apply-mode"):
        if flag not in help_text:
            raise RuntimeError(f"The native media executable is missing required support: {flag}")
    devices = run_gguf_media_command([executable, "--list-devices"], cancel_event=cancel_event,
                                     label="Native media device probe", timeout=60)
    if not re.search(r"^(?:CPU|Metal|Vulkan|CUDA|HIP|SYCL)[^\r\n]*\t", devices, re.IGNORECASE | re.MULTILINE):
        raise RuntimeError("The native media runtime could not initialize a usable compute backend.")
    return devices.strip()


def hardware_gpu_names(devices, *, backend=None):
    """Distinguish a real GPU from a Vulkan software CPU implementation."""
    names = []
    for line in devices.splitlines():
        first = line.split("\t", 1)[0].strip()
        if (re.fullmatch(r"(?:Metal|Vulkan|CUDA|HIP|SYCL)[a-zA-Z0-9_+-]*", first, re.I)
                and not re.search(r"llvmpipe|lavapipe|swiftshader|software rasterizer|\bCPU\b", line, re.I)):
            if backend is None or first.lower().startswith(backend.lower()):
                names.append(first.lower())
    return names


def has_hardware_gpu(devices):
    return bool(hardware_gpu_names(devices))


def native_backend_arguments(executable):
    device = _ACCELERATOR_BY_EXECUTABLE.get(str(Path(executable).absolute()))
    return ["--backend", device] if device else []


def ensure_sd_cpp_runtime(*, progress_callback=None, cancel_event=None, force_probe=False):
    _check_cancelled(cancel_event)
    default = Path(__file__).resolve().parents[1] / "runtime"
    explicit = os.getenv("SMARTAI_GGUF_MEDIA_DIR")
    directory = Path(explicit) if explicit else default / "gguf-media"
    accelerator = default / "gguf-media-gpu"
    from accelerator_runtime import native_gpu_candidates
    from cuda_addon import location
    cuda = location(default.parent) / "runtime/gguf-media-cuda"
    candidates = [directory] if explicit else native_gpu_candidates(cuda, accelerator, directory)
    gpu_candidates = {cuda, accelerator}
    for root in candidates:
        # Do not hide package tampering behind CPU fallback. A valid GPU build
        # may nevertheless have no hardware driver on a particular machine.
        executable, receipt = validate_runtime_bundle(root)
        key = (str(executable.absolute()), receipt["files"][executable.name])
        try:
            if force_probe or key not in _PROBED:
                _notify(progress_callback, 0.01, "Checking the bundled native image/video runtime")
                devices = probe_sd_cpp_runtime(executable, cancel_event=cancel_event)
                if root in gpu_candidates and not hardware_gpu_names(devices, backend="cuda" if root == cuda else "vulkan"):
                    _notify(progress_callback, 0.02, "No compatible hardware GPU reported; using the verified CPU bundle.")
                    continue
                names = hardware_gpu_names(devices, backend="cuda" if root == cuda else "vulkan" if root == accelerator else None)
                if names:
                    _ACCELERATOR_BY_EXECUTABLE[str(executable.absolute())] = names[0]
                else:
                    _ACCELERATOR_BY_EXECUTABLE.pop(str(executable.absolute()), None)
                _PROBED.add(key)
                _notify(progress_callback, 0.02, "Native media devices: " + devices)
        except GGUFMediaCancelled:
            raise
        except RuntimeError as error:
            if root not in gpu_candidates:
                raise
            _notify(progress_callback, 0.02, "GPU device unavailable; using the verified CPU bundle: " + str(error))
            continue
        return executable
    raise RuntimeError("No usable native media runtime.")


ensure_gguf_media_runtime = ensure_sd_cpp_runtime


def _selected_files(directory, names):
    if not directory or not isinstance(names, (list, tuple)) or not names:
        raise ValueError("The selected image model has no complete local artifact list.")
    root = Path(directory).expanduser().absolute()
    paths = [root.joinpath(*_relative_file(name).parts) for name in names]
    if root.is_file() and len(names) == 1 and root.name == PurePosixPath(names[0]).name:
        paths = [root]
    if not all(path.is_file() and path.stat().st_size > 0 for path in paths):
        raise RuntimeError("A selected native image component is missing or empty. Finish Install before generating.")
    return paths


def _image_components(info):
    primary = _selected_files(info.get("model_path") or info.get("path"), info.get("download_required_files"))
    diffusion = [path for path in primary if path.suffix.lower() == ".gguf"]
    if len(diffusion) != 1:
        raise ValueError("Select exactly one diffusion-model GGUF; alternate quants are not interchangeable.")
    components = {"diffusion": diffusion[0]}
    for component in info.get("download_components") or []:
        role = component.get("role")
        if role not in {"llm", "llm_vision", "vae", "turbo_lora"} or role in components:
            raise ValueError(f"Invalid or duplicated image component role: {role}")
        paths = _selected_files((info.get("component_paths") or {}).get(role), component.get("required_files"))
        if len(paths) != 1:
            raise ValueError(f"Native image component {role} must select one exact file.")
        declared = (info.get("component_files") or {}).get(role)
        if declared is not None and [str(Path(path).absolute()) for path in declared] != [str(path) for path in paths]:
            raise ValueError(f"Native image component {role} does not match its installed selection.")
        components[role] = paths[0]
    required = {"llm", "vae"}
    if info.get("gguf_architecture") in {"qwen_image", "qwen_image_2_1"}:
        required.add("llm_vision")
    if info.get("gguf_architecture") == "qwen_image_2_1":
        required.add("turbo_lora")
    if not required.issubset(components):
        raise ValueError("The native image model is missing a required encoder, VAE, vision projector, or preset adapter.")
    return components


def _qwen_omni_turbo_sigmas(steps, width, height):
    """Match ChatR's FlowMatchEuler schedule with shift_terminal=None.

    The pinned native Qwen 2.1 default stretches the last nonzero sigma to
    0.02; the upstream Qwen Turbo sigma preset is also a different schedule.
    ChatR's adapter uses the base Qwen dynamic shift without that stretch.
    Its VAE compresses by 16 and this pipeline does not pack 2x2 latents.
    """
    tokens = (width // 16) * (height // 16)
    mu = 0.5 + (tokens - 256) * (0.9 - 0.5) / (8192 - 256)
    shift = math.exp(mu)
    return [shift / (shift + (steps / (steps - index) - 1))
            for index in range(steps)] + [0.0]


def generate_gguf_image(model_info, prompt, output_path, *, steps=None, width=1024, height=1024,
                        seed=0, reference_images=None, progress_callback=None,
                        preview_callback=None, cancel_event=None, recurrent_passes=1):
    """Generate and decode real pixels, then atomically publish the result."""
    from PIL import Image

    _check_cancelled(cancel_event)
    architecture = model_info.get("gguf_architecture")
    if architecture not in {"z_image", "qwen_image", "qwen_image_2_1"}:
        raise ValueError("This GGUF image architecture is not configured.")
    if not str(prompt).strip():
        raise ValueError("Enter a prompt for image generation.")
    width, height = int(width), int(height)
    qwen_21 = architecture == "qwen_image_2_1"
    alignment = 32 if qwen_21 else 16
    if any(value < 64 or value > 8192 or value % alignment for value in (width, height)):
        raise ValueError(f"Image width and height must be multiples of {alignment} between 64 and 8192.")
    if qwen_21 and "<lora:" in str(prompt):
        raise ValueError("The Turbo LoRA is selected by this preset; enter an image description without LoRA tags.")
    steps = int(steps if steps is not None else model_info.get("inference_steps", 8 if architecture != "qwen_image" else 4))
    if not 1 <= steps <= 1000:
        raise ValueError("Image generation requires between 1 and 1000 sampling steps.")
    references = list(reference_images or [])
    if references and architecture not in {"qwen_image", "qwen_image_2_1"}:
        raise ValueError("Use the Qwen Image Edit preset to edit a reference image.")
    if len(references) > 3:
        raise ValueError("Qwen Image Edit accepts up to three reference images here.")
    components = _image_components(model_info)
    alternative = False
    if recurrent_passes != 1:
        from core import recurrent_depth_native_media
        executable = recurrent_depth_native_media.ensure_runtime(cancel_event)
    else:
        from core.native_media_backends import select_runtime
        executable, alternative = select_runtime(progress_callback=progress_callback, cancel_event=cancel_event,
                                                  original=ensure_sd_cpp_runtime)
    destination = Path(output_path).absolute()
    destination.parent.mkdir(parents=True, exist_ok=True)
    formats = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".webp": "WEBP"}
    if destination.suffix.lower() not in formats:
        raise ValueError("Save generated images as PNG, JPEG, or WebP.")
    with tempfile.TemporaryDirectory(prefix=".smartai-gguf-", dir=destination.parent) as temporary:
        work = Path(temporary)
        generated = work / "generated.png"
        native_prompt = str(prompt)
        if qwen_21:
            native_prompt += f" <lora:{components['turbo_lora'].name}:1>"
        command = [executable, "--diffusion-model", components["diffusion"],
                   "--llm", components["llm"], "--vae", components["vae"],
                   "-p", native_prompt, "-W", str(width), "-H", str(height),
                   "--steps", str(steps), "--seed", str(int(seed)), "--cfg-scale", "1",
                   "--sampling-method", "euler_a" if architecture == "qwen_image" else "euler",
                   "--scheduler", "beta" if architecture == "qwen_image" else "discrete",
                   "--auto-fit", "on",
                   "-o", generated, *native_backend_arguments(executable)]
        if qwen_21:
            command.extend(["--sigmas", ",".join(format(value, ".10g") for value in
                                                  _qwen_omni_turbo_sigmas(steps, width, height)),
                            "--lora-model-dir", components["turbo_lora"].parent,
                            "--lora-apply-mode", "at_runtime"])
        else:
            command.extend(["--flow-shift", "3"])
        if "llm_vision" in components:
            command.extend(["--llm_vision", components["llm_vision"]])
        negative = str(model_info.get("negative_prompt") or "")
        if negative:
            command.extend(["-n", negative])
        for index, source in enumerate(references):
            converted = work / f"reference-{index}.png"
            with Image.open(source) as image:
                image.convert("RGBA" if qwen_21 else "RGB").save(converted, format="PNG")
            command.extend(["-r", converted])
        if recurrent_passes != 1:
            command, receipt = recurrent_depth_native_media.configure(command, recurrent_passes, work)
        preview_poll = None
        if preview_callback is not None:
            from core.media_live_preview import ImageSnapshot
            snapshot = work / "sampling-preview.png"
            # The pinned native CLI computes real latent projections, including
            # Qwen 2.1 RGB/alpha; no second diffusion or full VAE pass.
            command.extend(["--preview", "proj", "--preview-path", snapshot, "--preview-interval", "1"])
            preview_poll = ImageSnapshot(snapshot, preview_callback).poll
        _notify(progress_callback, 0.03, "Loading the selected GGUF image components")
        def execute(argv, *, xe_attention=False, skip_identity_scale=False, xe_tile=False):
            run_gguf_media_command(argv, cancel_event=cancel_event,
                                   **({"xe_unmasked_attention": True} if xe_attention else {}),
                                   **({"identity_scale": True} if skip_identity_scale else {}),
                                   **({"xe_quant_tile": True} if xe_tile else {}),
                                   **({"preview_poll": preview_poll} if preview_poll else {}),
                                   progress_callback=lambda value, text: _notify(progress_callback, 0.04 + value * 0.91, text),
                                   label="GGUF image generation", timeout=None)
            if not generated.is_file() or generated.stat().st_size == 0:
                raise RuntimeError("The native image runtime exited without producing an image.")
            with Image.open(generated) as check:
                check.verify()
            with Image.open(generated) as check:
                if check.size != (width, height):
                    raise RuntimeError("The native image runtime returned an unexpected image size.")
        from core.native_media_backends import (image_tuning_arguments, image_tuning_fallback_arguments,
                                                xe_unmasked_attention_capable, identity_scale_capable, xe_quant_tile_capable)
        tuning = image_tuning_arguments(executable, architecture, width, height, cancel_event=cancel_event)
        xe_attention = recurrent_passes == 1 and xe_unmasked_attention_capable(executable, cancel_event=cancel_event)
        skip_identity_scale = recurrent_passes == 1 and identity_scale_capable(executable)
        xe_tile = xe_attention and xe_quant_tile_capable(executable, cancel_event=cancel_event)
        if xe_attention and qwen_21 and "--flash-attn" not in tuning:
            tuning = [*tuning, "--flash-attn", "on"]
        try:
            try:
                execute([*command, *tuning], xe_attention=xe_attention,
                        skip_identity_scale=skip_identity_scale, xe_tile=xe_tile)
            except GGUFMediaCancelled:
                raise
            except (RuntimeError, OSError):
                if not (xe_attention or skip_identity_scale or xe_tile):
                    raise
                _check_cancelled(cancel_event)
                generated.unlink(missing_ok=True)
                _notify(progress_callback, 0.04, "Optimized Vulkan graph failed; retrying the original graph")
                execute([*command, *tuning])
        except GGUFMediaCancelled:
            raise
        except (RuntimeError, OSError):
            if not alternative and not tuning:
                raise
            _check_cancelled(cancel_event)
            generated.unlink(missing_ok=True)
            if recurrent_passes != 1:
                receipt.unlink(missing_ok=True)
            fallback = image_tuning_fallback_arguments(tuning, architecture, width, height)
            tiled_success = False
            if fallback and not alternative:
                _notify(progress_callback, 0.04, "Full-frame GPU decode failed; retrying tiled GPU decode")
                try:
                    execute([*command, *fallback])
                    tiled_success = True
                except GGUFMediaCancelled:
                    raise
                except (RuntimeError, OSError):
                    _check_cancelled(cancel_event)
                    generated.unlink(missing_ok=True)
                    if recurrent_passes != 1:
                        receipt.unlink(missing_ok=True)
            if not tiled_success:
                _notify(progress_callback, 0.04, "Optimized media path failed; retrying the verified original runtime")
                if alternative:
                    from core.native_media_backends import original_command
                    executable = ensure_sd_cpp_runtime(progress_callback=progress_callback, cancel_event=cancel_event)
                    command = original_command(command, executable)
                execute(command)
        _check_cancelled(cancel_event)
        if recurrent_passes != 1:
            depth = recurrent_depth_native_media.read_execution(receipt, architecture, recurrent_passes)
        with Image.open(generated) as image:
            image.load()
            if image.size != (width, height):
                raise RuntimeError("The native image runtime returned an unexpected image size.")
            prepared = work / ("validated" + destination.suffix.lower())
            mode = "RGBA" if qwen_21 and "A" in image.getbands() and formats[destination.suffix.lower()] != "JPEG" else "RGB"
            image.convert(mode).save(prepared, format=formats[destination.suffix.lower()])
        _check_cancelled(cancel_event)
        prepared.replace(destination)
    _notify(progress_callback, 0.99, "Generated image decoded successfully")
    return {"status": "success", "path": str(destination), "backend": "gguf",
            "repo_id": model_info.get("repo_id"), "runtime_commit": SD_CPP_COMMIT,
            **({"recurrent_depth": depth} if recurrent_passes != 1 else {})}


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Check the bundled native GGUF media runtime without model weights")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    executable = ensure_sd_cpp_runtime(force_probe=args.probe,
                                        progress_callback=lambda _value, text: print(text, flush=True))
    print("GGUF_MEDIA_RUNTIME_VERIFIED", executable, SD_CPP_COMMIT, flush=True)


if __name__ == "__main__":
    main()
