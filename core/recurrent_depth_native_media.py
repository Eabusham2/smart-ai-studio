"""Scoped command and graph-execution receipts for the packaged Pro denoiser."""
import os
from pathlib import Path

from core.gguf_image_runtime import GGML_COMMIT, SD_CPP_COMMIT, _check_cancelled
from tools.native_depth.build_media_worker import ABI, build_key, validate_worker


def ensure_runtime(cancel_event=None):
    _check_cancelled(cancel_event)
    from core.gguf_image_runtime import probe_sd_cpp_runtime, hardware_gpu_names, _ACCELERATOR_BY_EXECUTABLE, GGUFMediaCancelled
    root = Path(__file__).resolve().parents[1] / "runtime/native"
    explicit = os.environ.get("SMARTAI_RECURRENT_MEDIA_DIR")
    directory = Path(explicit) if explicit else root / "recurrent-media"
    gpu = root / "recurrent-media-gpu"
    for candidate in ([gpu, directory] if not explicit and gpu.is_dir() else [directory]):
        exe = validate_worker(candidate, probe=False)
        try:
            names = hardware_gpu_names(probe_sd_cpp_runtime(exe, cancel_event=cancel_event))
        except GGUFMediaCancelled:
            raise
        except (RuntimeError, OSError):
            if candidate == gpu:
                continue
            raise
        if candidate == gpu and not names:
            continue
        if names:
            _ACCELERATOR_BY_EXECUTABLE[str(Path(exe).absolute())] = names[0]
        return exe
    raise RuntimeError("No usable recurrent media runtime")


def configure(command, passes, work):
    if type(passes) is not int or not 2 <= passes <= 64:
        raise ValueError("Native media recurrent depth must be an integer from 2 to 64")
    receipt = Path(work) / "studio-denoiser-graphs.tsv"
    return [command[0], "--studio-recurrent-depth", str(passes), "--studio-depth-receipt",
            receipt, *command[1:]], receipt


def read_execution(receipt, architecture, passes):
    # The private output directory belongs to exactly one generation. Evidence
    # is written only after the execution engine completes the submitted graph.
    if not receipt.is_file() or receipt.is_symlink() or not 0 < receipt.stat().st_size <= 2 * 1024 * 1024:
        raise RuntimeError("Native generator did not provide denoiser execution evidence")
    boundaries = set()
    count = 0
    for line in receipt.read_text(encoding="ascii").splitlines():
        fields = line.split()
        if len(fields) != 5 or fields[0] != architecture:
            raise RuntimeError("Unexpected architecture in the native denoiser receipt")
        physical, first, width, actual = map(int, fields[1:])
        if (actual != passes or physical < 3 or width != max(1, physical // 4) or
                first != (physical - width) // 2):
            raise RuntimeError("Native denoiser executed a different recurrent window")
        boundaries.add((physical, first, width))
        count += 1
    if len(boundaries) != 1:
        raise RuntimeError("Selected denoisers reported inconsistent recurrent dimensions")
    depth, start, width = boundaries.pop()
    return {"status": "executed", "executed": True, "requested_passes": passes, "actual_passes": passes,
            "backend": "stable-diffusion.cpp", "architecture": architecture,
            "physical_depth": depth, "window_start": start, "window_end": start + width,
            "denoiser_evaluations": count, "source": SD_CPP_COMMIT, "ggml_source": GGML_COMMIT,
            "graph_abi": ABI, "build_key": build_key()}
