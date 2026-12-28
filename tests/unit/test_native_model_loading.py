"""Model-free loading policy tests; no inference or hardware claims."""
from types import SimpleNamespace

import pytest

from core.native_model_loading import unmapped_gpu_backend, native_unmapped_args, probe_native_unmapped_args

HELP = "--load-mode MODE\n - auto: mmap\n - none: no special loading mode\n - mmap: memory-map model"

@pytest.mark.parametrize("backend", ["SYCL0", "CUDA0", "Vulkan0", "HIP0", "ROCm0", "OpenCL0"])
def test_full_supported_gpu_uses_unmapped_load(backend):
    assert unmapped_gpu_backend(backend)
    assert native_unmapped_args(HELP, [backend + ": Physical GPU"], -1) == ["--load-mode", "none"]
    assert native_unmapped_args("--no-mmap  disable memory mapping", [backend + ": Physical GPU"], -1) == ["--no-mmap"]

@pytest.mark.parametrize("devices,layers", [(["CPU: host"], -1), (["Metal0: Apple M1"], -1),
    (["Vulkan0: llvmpipe"], -1), (["SYCL0: Intel", "Metal0: Apple"], -1), (["CUDA0: NVIDIA"], 12), ([], -1)])
def test_cpu_zero_copy_partial_and_unknown_preserve_mmap(devices, layers):
    assert not native_unmapped_args(HELP, devices, layers)

def test_probe_no_model_and_capability_required(monkeypatch):
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0, stdout=HELP if command[-1] == "--help" else "SYCL0: Intel Arc 140V GPU", stderr="")
    monkeypatch.setattr("core.native_model_loading.subprocess.run", run)
    assert probe_native_unmapped_args("local-server", {}, -1) == ["--load-mode", "none"]
    assert [c[-1] for c in calls] == ["--help", "--list-devices"]
    calls.clear()
    assert not probe_native_unmapped_args("local-server", {}, 0)
    assert not calls
