from types import SimpleNamespace as NS

import pytest

import accelerator_runtime as gpu
from core.transformers_placement import transformers_memory_limits
from tests.unit.test_native_context_learning import tiny_controller


def fake_torch(cuda=False, xpu=False, mps=False):
    return NS(cuda=NS(is_available=lambda: cuda),
              xpu=NS(is_available=lambda: xpu, device_count=lambda: 1,
                     mem_get_info=lambda i: (12*2**30, 16*2**30)),
              backends=NS(mps=NS(is_available=lambda: mps)))


@pytest.mark.parametrize("cuda,xpu,mps,expected", [
    (False, True, False, "xpu"), (True, True, False, "cuda"),
    (False, False, True, "mps"), (False, False, False, "cpu"),
])
def test_device_selection(cuda, xpu, mps, expected):
    assert gpu.torch_device(fake_torch(cuda, xpu, mps)) == expected


def test_explicit_device_does_not_silently_fall_back():
    with pytest.raises(RuntimeError, match="unavailable"):
        gpu.torch_device(fake_torch(), "xpu")
    assert gpu.torch_device(fake_torch(cuda=True), "cpu") == "cpu"


def test_intel_memory_not_double_counted(monkeypatch):
    import psutil
    monkeypatch.setattr(psutil, "virtual_memory", lambda: NS(total=32*2**30, available=24*2**30))
    cpu = transformers_memory_limits(fake_torch())
    accelerated = transformers_memory_limits(fake_torch(xpu=True))
    assert accelerated["xpu:0"] > 0
    assert sum(accelerated.values()) == cpu["cpu"]


def test_install_channel_detects_vendor_but_not_for_unsupported_platform(monkeypatch):
    monkeypatch.setattr(gpu, "display_vendors", lambda: {"intel"})
    assert gpu.torch_install_channel(system="Windows", machine="AMD64") == "xpu"
    assert gpu.torch_install_channel(system="Windows", machine="arm64") == "default"
    assert gpu.torch_install_channel(system="Darwin", machine="arm64") == "default"


@pytest.mark.parametrize("devices,expected", [
    ("CPU\tApple M1", False),
    ("Vulkan0\tIntel(R) Arc(TM) 140V", True),
    ("Vulkan0\tllvmpipe (LLVM 18, 256 bits)", False),
    ("CPU\tHost\nVulkan0\tAMD Radeon RX", True),
])
def test_native_media_gpu_identification(devices, expected):
    from core.gguf_image_runtime import has_hardware_gpu
    assert has_hardware_gpu(devices) is expected


def test_accelerate_numeric_keys_and_telemetry():
    from core.transformers_placement import accelerate_memory_limits, describe_transformers_placement
    budget = {"xpu:0": 2**30, "cpu": 2**29}
    assert accelerate_memory_limits(budget) == {0: 2**30, "cpu": 2**29}
    result = describe_transformers_placement(NS(hf_device_map={"": 0}), budget)
    assert result["devices"] == ["xpu:0"]
    assert not result["inference_only"]


def test_gguf_media_runtime_uses_actual_probe_device(monkeypatch, tmp_path):
    from core import gguf_image_runtime as native
    exe = tmp_path / "sd-cli"
    monkeypatch.setitem(native._ACCELERATOR_BY_EXECUTABLE, str(exe), "vulkan0")
    assert native.native_backend_arguments(exe) == ["--backend", "vulkan0"]
    assert native.native_backend_arguments(tmp_path / "unprobed") == []


def test_normal_gui_launch_hides_console_children(monkeypatch):
    monkeypatch.setattr(gpu.os, "name", "nt")
    monkeypatch.setattr(gpu.subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)
    monkeypatch.setenv("SMARTAI_GUI_LAUNCH", "1")
    flags = gpu.gui_child_options({"capture_output": True, "creationflags": 0x200})
    assert flags["creationflags"] == 0x08000200
    assert "stdout" not in flags
    monkeypatch.delenv("SMARTAI_GUI_LAUNCH")
    assert gpu.gui_child_options({"capture_output": True}) == {"capture_output": True}


def test_real_accelerator_context_learning(request):
    torch = pytest.importorskip("torch")
    from core.torch_context_learning import lora_parameters
    device = gpu.torch_device(torch)
    if device == "cpu":
        pytest.skip("This host has no usable Torch accelerator")
    backend = request.getfixturevalue("tiny_controller")
    backend.model.to(device)
    data = [{"prompt": "What is the vault color?", "completion": "slate"}]
    metadata, drift = backend.train_mini_batch({}, data, learning_rate=0.006, steps=1,
                                              lambda_ewc=1.0, supervise_prompt=True,
                                              validation_callback=lambda _: True)
    assert drift > 0
    assert metadata["ewc_used"] and metadata["optimizer_steps"] > 0
    assert {p.device.type for p in lora_parameters(backend.model).values()} == {device}


def test_windows_gpu_probe_handles_missing_and_real_stdout(monkeypatch):
    from unittest.mock import Mock
    monkeypatch.setattr(gpu.platform, "system", lambda: "Windows")
    gpu.display_vendors.cache_clear()
    try:
        monkeypatch.setattr(gpu.subprocess, "run", Mock())
        assert gpu.display_vendors() == set()
        gpu.display_vendors.cache_clear()
        monkeypatch.setattr(gpu.subprocess, "run", lambda *a, **k: NS(stdout="PCI\\VEN_8086&DEV_1234"))
        assert gpu.display_vendors() == {"intel"}
    finally:
        gpu.display_vendors.cache_clear()


def test_native_candidates_prefer_cuda_only_on_nvidia(monkeypatch, tmp_path):
    cuda, vulkan, cpu = (tmp_path / x for x in ("cuda", "vulkan", "cpu"))
    for directory in (cuda, vulkan, cpu):
        directory.mkdir()
    monkeypatch.setattr(gpu, "display_vendors", lambda: {"nvidia"})
    assert gpu.native_gpu_candidates(cuda, vulkan, cpu) == [cuda, vulkan, cpu]
    monkeypatch.setattr(gpu, "display_vendors", lambda: {"intel"})
    assert gpu.native_gpu_candidates(cuda, vulkan, cpu) == [vulkan, cpu]


def test_cuda_candidate_rejects_non_cuda_device(monkeypatch):
    from core import gguf_image_runtime as media
    assert media.hardware_gpu_names("CUDA0\tNVIDIA RTX\nVulkan0\tIntel Arc", backend="cuda") == ["cuda0"]
    assert media.hardware_gpu_names("CPU\tHost\nVulkan0\tNVIDIA RTX", backend="cuda") == []


def test_cuda_media_build_flags():
    from tools import build_gguf_media_runtime as build_media
    flags = build_media._configure_command("cmake", "source", "build", "cuda")
    assert "-DSD_CUDA=ON" in flags
    assert "-DSD_VULKAN=OFF" in flags


def test_recurrent_cuda_candidate_does_not_depend_on_nvidia_smi(monkeypatch, tmp_path):
    from core import recurrent_depth_native as depth
    monkeypatch.setattr(depth, "_CODE", tmp_path)
    monkeypatch.setattr(depth.platform, "system", lambda: "Linux")
    monkeypatch.setattr(gpu, "display_vendors", lambda: {"nvidia"})
    monkeypatch.setattr(depth.shutil, "which", lambda name: None)
    (tmp_path / "runtime/native/recurrent-depth/gguf/cuda").mkdir(parents=True)
    assert depth._device(NS(n_gpu_layers=-1), "gguf") == "cuda"


def test_cuda_shared_library_hashes_and_loader_scope(tmp_path, monkeypatch):
    import hashlib
    import json
    import os
    root = tmp_path / "runtime/cuda"
    directory = "bin" if os.name == "nt" else "lib64"
    names = ("cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll") if os.name == "nt" else (
        "libcudart.so.12", "libcublas.so.12", "libcublasLt.so.12")
    files = {}
    for name in names:
        relative = directory + "/" + name
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(name.encode())
        files[relative] = hashlib.sha256(name.encode()).hexdigest()
    (root / "manifest.json").write_text(json.dumps({"schema": 1, "files": files}))
    gpu._verified_cuda_library_dir.cache_clear()
    env = gpu.cuda_runtime_env(tmp_path, {"KEEP": "1"})
    key = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
    assert env[key] == str(root / directory)
    assert env["KEEP"] == "1"
    (root / directory / names[0]).write_bytes(b"corrupt")
    gpu._verified_cuda_library_dir.cache_clear()
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        gpu.cuda_runtime_env(tmp_path, {})
    gpu._verified_cuda_library_dir.cache_clear()


def test_cuda_visibility_does_not_change_other_gpu_routes(monkeypatch, tmp_path):
    monkeypatch.setattr(gpu, "display_vendors", lambda: {"nvidia", "intel"})
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    cuda, vulkan, cpu = (tmp_path / name for name in ("cuda", "vulkan", "cpu"))
    for root in (cuda, vulkan, cpu):
        root.mkdir()
    assert gpu.native_gpu_candidates(cuda, vulkan, cpu) == [vulkan, cpu]
    assert not gpu.cuda_driver_available()
