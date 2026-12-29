"""Pinned SYCL runtime selection, installation and device attestation."""
import hashlib
import io
import json
import tarfile
import zipfile
from types import SimpleNamespace
from pathlib import Path

import pytest

from core import bonsai_native_runtime as runtime
from core.bonsai_speed_tuning import _devices as _actual_devices
import accelerator_runtime


@pytest.fixture
def machine(monkeypatch):
    monkeypatch.setattr(runtime.platform, "system", lambda: "Windows")
    monkeypatch.setattr(runtime.platform, "machine", lambda: "AMD64")
    monkeypatch.setattr(accelerator_runtime, "display_vendors", lambda: {"intel"})
    monkeypatch.setattr(runtime.shutil, "which", lambda _: None)
    monkeypatch.delenv("SMARTAI_BONSAI_NATIVE_VARIANT", raising=False)
    monkeypatch.delenv("SMARTAI_BONSAI_SERVER", raising=False)


def test_pinned_archive_identity():
    win = runtime.ARTIFACTS["bin-win-sycl-x64.zip"]
    linux = runtime.ARTIFACTS["bin-ubuntu-sycl-fp16-x64.tar.gz"]
    assert win["size"] == 106974642
    assert win["sha256"] == "63583ed2233c4a7af34fe08706d40845eb89e5cb7e9c83584ddbcc4821a703b1"
    assert linux["size"] == 52447032
    assert linux["sha256"] == "daab875760c67238f79c5e02d84490ecb38c66079e43699dc4f1f5ecf1c0dafa"


def test_windows_intel_only_auto(machine, monkeypatch):
    assert runtime.runtime_variant() == "bin-win-sycl-x64.zip"
    assert runtime.runtime_variant(prefer_sycl=False) == "bin-win-vulkan-x64.zip"
    monkeypatch.setattr(accelerator_runtime, "display_vendors", lambda: {"intel", "nvidia"})
    assert runtime.runtime_variant() == "bin-win-cuda-12.4-x64.zip"
    monkeypatch.setattr(accelerator_runtime, "display_vendors", lambda: {"intel", "amd"})
    assert runtime.runtime_variant() == "bin-win-vulkan-x64.zip"
    monkeypatch.setenv("SMARTAI_BONSAI_NATIVE_VARIANT", "sycl")
    assert runtime.runtime_variant() == "bin-win-sycl-x64.zip"
    monkeypatch.setenv("SMARTAI_BONSAI_NATIVE_VARIANT", "vulkan")
    assert runtime.runtime_variant() == "bin-win-vulkan-x64.zip"


def test_linux_auto_requires_loader_hint(machine, monkeypatch, tmp_path):
    monkeypatch.setattr(runtime.platform, "system", lambda: "Linux")
    monkeypatch.setattr(runtime.ctypes.util, "find_library", lambda _: None)
    monkeypatch.setenv("LD_LIBRARY_PATH", str(tmp_path))
    assert runtime.runtime_variant() == "bin-ubuntu-vulkan-x64.tar.gz"
    (tmp_path / "libsycl.so.8").touch()
    assert runtime.runtime_variant() == "bin-ubuntu-sycl-fp16-x64.tar.gz"
    monkeypatch.setattr(runtime.platform, "machine", lambda: "arm64")
    assert runtime.runtime_variant() == "bin-ubuntu-vulkan-arm64.tar.gz"
    monkeypatch.setenv("SMARTAI_BONSAI_NATIVE_VARIANT", "sycl")
    with pytest.raises(RuntimeError, match="no sycl build"):
        runtime.runtime_variant()
    monkeypatch.setattr(runtime.platform, "system", lambda: "Darwin")
    with pytest.raises(RuntimeError, match="Windows/Linux"):
        runtime.runtime_variant()


def test_probe_real_device_line_not_cpu(machine, monkeypatch):
    outputs = iter([
        SimpleNamespace(returncode=0, stdout="Available devices:\n  SYCL0: Intel(R) Arc(TM) 140V GPU (16GB) (18376 MiB, 6334 MiB free)", stderr=""),
        SimpleNamespace(returncode=0, stdout="  SYCL0: Intel CPU (64GB)", stderr=""),
        SimpleNamespace(returncode=1, stdout="", stderr="oneAPI loader absent"),
    ])
    calls = []
    def run(command, **kwargs):
        calls.append((command, kwargs))
        return next(outputs)
    monkeypatch.setattr(runtime.subprocess, "run", run)
    runtime._probe_sycl("/native/llama-server.exe", None)
    assert calls[0][0][-1] == "--list-devices"
    assert calls[0][1]["env"]["PATH"].split(runtime.os.pathsep)[0] == "/native"
    for _ in range(2):
        with pytest.raises(RuntimeError, match="no verified Intel GPU"):
            runtime._probe_sycl("/native/llama-server.exe", None)


def test_auto_fallback_and_explicit_failure(machine, monkeypatch):
    keys = []
    monkeypatch.setattr(runtime, "_ensure_pinned_server", lambda key, _: keys.append(key) or key)
    def fail(*_):
        raise RuntimeError("Missing driver")
    monkeypatch.setattr(runtime, "_probe_sycl", fail)
    assert runtime.ensure_bonsai_server() == "bin-win-vulkan-x64.zip"
    assert keys == ["bin-win-sycl-x64.zip", "bin-win-vulkan-x64.zip"]
    monkeypatch.setenv("SMARTAI_BONSAI_NATIVE_VARIANT", "sycl")
    with pytest.raises(RuntimeError, match="Missing driver"):
        runtime.ensure_bonsai_server()
    assert keys[-1] == "bin-win-sycl-x64.zip"


def test_cancel_not_fallback(machine, monkeypatch):
    monkeypatch.setattr(runtime, "_ensure_pinned_server", lambda key, _: key)
    def fail(*_):
        raise RuntimeError("Cancelled")
    monkeypatch.setattr(runtime, "_probe_sycl", fail)
    with pytest.raises(RuntimeError, match="cancelled"):
        runtime.ensure_bonsai_server(lambda: True)


def archive_fixture(monkeypatch, key, files):
    artifact = runtime.ARTIFACTS[key]
    out = io.BytesIO()
    if key.endswith(".zip"):
        with zipfile.ZipFile(out, "w") as z:
            for name, data in files.items():
                z.writestr(name, data)
    else:
        with tarfile.open(fileobj=out, mode="w:gz") as t:
            for name, data in files.items():
                member = tarfile.TarInfo(name)
                member.size = len(data)
                member.mode = 0o755
                t.addfile(member, io.BytesIO(data))
    raw = out.getvalue()
    monkeypatch.setitem(runtime.ARTIFACTS, key, {
        "file": artifact["file"], "size": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest()})
    return artifact["file"], raw


def install_fixture(monkeypatch, tmp_path, fixtures):
    monkeypatch.setattr(runtime, "get_portable_data_dir", lambda: str(tmp_path))
    mapping = dict(archive_fixture(monkeypatch, key, files) for key, files in fixtures.items())
    downloaded = []
    def download(artifact, path, cancelled):
        downloaded.append(artifact["file"])
        path.write_bytes(mapping[artifact["file"]])
    monkeypatch.setattr(runtime, "_download", download)
    monkeypatch.setattr(runtime, "_probe_sycl", lambda *_: None)
    return downloaded


def test_windows_overlay_verified_cached_and_tamper_detected(machine, monkeypatch, tmp_path):
    monkeypatch.setenv("SMARTAI_BONSAI_NATIVE_VARIANT", "sycl")
    downloaded = install_fixture(monkeypatch, tmp_path, {
        "bin-win-cpu-x64.zip": {"base/llama-server.exe": b"base server",
                                "base/ggml-base.dll": b"common library"},
        "bin-win-sycl-x64.zip": {"ggml-sycl.dll": b"verified sycl",
                                 "sycl8.dll": b"oneapi"} })
    server = Path(runtime.ensure_bonsai_server())
    assert server.read_bytes() == b"base server"
    assert (server.parent / "ggml-base.dll").read_bytes() == b"common library"
    assert (server.parent / "sycl8.dll").read_bytes() == b"oneapi"
    receipt = server.parent.parent / "studio-runtime.json"
    record = json.loads(receipt.read_text())
    assert record["overlay_base_release"] == runtime.RELEASE
    assert record["overlay_base_sha256"] == runtime.ARTIFACTS["bin-win-cpu-x64.zip"]["sha256"]
    assert record["sycl_backend_sha256"] == hashlib.sha256(b"verified sycl").hexdigest()
    assert Path(runtime.ensure_bonsai_server()) == server
    assert len(downloaded) == 2
    (server.parent / "ggml-sycl.dll").write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="backend/overlay verification failed"):
        runtime.ensure_bonsai_server()


def test_linux_install_and_receipt(machine, monkeypatch, tmp_path):
    monkeypatch.setattr(runtime.platform, "system", lambda: "Linux")
    monkeypatch.setenv("SMARTAI_BONSAI_NATIVE_VARIANT", "sycl")
    downloaded = install_fixture(monkeypatch, tmp_path, {
        "bin-ubuntu-sycl-fp16-x64.tar.gz": {
            "bin/llama-server": b"linux server", "bin/libggml-sycl.so": b"sycl library"}})
    server = Path(runtime.ensure_bonsai_server())
    assert Path(runtime.ensure_bonsai_server()) == server
    assert len(downloaded) == 1
    record = json.loads((server.parent.parent / "studio-runtime.json").read_text())
    assert "overlay_base_sha256" not in record
    assert record["sycl_backend_sha256"] == hashlib.sha256(b"sycl library").hexdigest()


def test_only_owned_auto_sycl_allows_alternate_launch(machine, monkeypatch, tmp_path):
    monkeypatch.setattr(runtime, "get_portable_data_dir", lambda: str(tmp_path))
    server = tmp_path / "bonsai_native" / runtime.RELEASE / "bin-win-sycl-x64" / "llama-server.exe"
    assert runtime.is_managed_auto_sycl_server(server)
    assert not runtime.is_managed_auto_sycl_server(tmp_path / "another.exe")
    monkeypatch.setenv("SMARTAI_BONSAI_NATIVE_VARIANT", "sycl")
    assert not runtime.is_managed_auto_sycl_server(server)
    monkeypatch.setenv("SMARTAI_BONSAI_NATIVE_VARIANT", "auto")
    monkeypatch.setenv("SMARTAI_BONSAI_SERVER", str(server))
    assert not runtime.is_managed_auto_sycl_server(server)


@pytest.mark.parametrize("scenario", ["fallback", "cancel", "preflight", "explicit", "both_fail"])
def test_actual_load_failure_fallback(machine, monkeypatch, tmp_path, scenario):
    from core.engines import bonsai25_engine as module
    from core.engines.prism_speculative_engine import PrismSpeculativeReasoningBackend
    monkeypatch.setattr(runtime, "get_portable_data_dir", lambda: str(tmp_path))
    base = tmp_path / "bonsai_native" / runtime.RELEASE
    sycl = base / "bin-win-sycl-x64" / "llama-server.exe"
    vulkan = base / "bin-win-vulkan-x64" / "llama-server.exe"
    installations = []
    starts = []
    def ensure(cancelled, *, prefer_sycl=None):
        assert not cancelled()
        installations.append(prefer_sycl)
        return str(vulkan if prefer_sycl is False else sycl)
    monkeypatch.setattr(module, "ensure_bonsai_server", ensure)
    if scenario == "explicit":
        monkeypatch.setenv("SMARTAI_BONSAI_NATIVE_VARIANT", "sycl")
    def preflight(self, cancelled):
        assert not cancelled()
        if scenario == "preflight":
            raise ValueError("Wrong model checksum")
    monkeypatch.setattr(module.Bonsai25ReasoningBackend, "preflight", preflight)
    def start(self, cancelled_now, **kwargs):
        starts.append(self.server_path)
        if self.server_path == str(sycl):
            if scenario == "cancel":
                self.cancel_generation()  # genuine direct cancellation
            raise RuntimeError("SYCL start failed")
        if scenario == "both_fail":
            raise RuntimeError("Vulkan start failed")
        assert not cancelled_now()
        # Actual runtime ownership is covered by superclass tests; this
        # model-free fixture checks the error/cleanup/retry path end-to-end.
        self.is_loaded = True
        return True
    monkeypatch.setattr(PrismSpeculativeReasoningBackend, "_start_verified_server", start)
    backend = module.Bonsai25ReasoningBackend(str(tmp_path / "target.gguf"))
    loaded = backend.load_model()
    expected_fallback = scenario in {"fallback", "both_fail"}
    assert installations == ([None, False] if expected_fallback else [None])
    assert starts == ([] if scenario == "preflight" else [str(sycl), str(vulkan)] if expected_fallback else [str(sycl)])
    assert loaded == (scenario == "fallback")
    assert backend._load_cancel_request is None
    if loaded:
        assert backend.last_error == ""
        assert backend.model is backend.tokenizer
        assert backend.server_path == str(vulkan)
    else:
        assert not backend.is_loaded
        if scenario == "both_fail":
            assert "SYCL startup failed" in backend.last_error and "Vulkan startup failed" in backend.last_error
    backend.unload_model()


@pytest.fixture
def raw_t2_backend(machine, monkeypatch, tmp_path):
    from config.bonsai_models import GGUF_MTP_HASHES, CRACK_GGUF_FILE
    from core.engines import bonsai25_engine as module
    from core import bonsai_speed_tuning as tune
    monkeypatch.setattr(runtime, "get_portable_data_dir", lambda: str(tmp_path))
    server = tmp_path / "bonsai_native" / runtime.RELEASE / "bin-win-sycl-x64" / "llama-server.exe"
    server.parent.mkdir(parents=True)
    server.write_bytes(b"pinned runtime fixture")
    model = tmp_path / CRACK_GGUF_FILE
    model.write_bytes(b"model fixture")
    target = GGUF_MTP_HASHES[CRACK_GGUF_FILE]
    monkeypatch.setattr(module, "sha256_file", lambda *_: target)
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **k: SimpleNamespace(
        returncode=0, stdout="--spec-type draft-mtp --spec-draft-n-max --jinja", stderr=""))
    rows = ["SYCL0: Intel(R) Arc(TM) 140V GPU (16GB)"]
    monkeypatch.setattr(tune, "_devices", lambda _: list(rows))
    for key in ("GGML_SYCL_PTQ1_T2", "GGML_SYCL_DISABLE_XMX", "GGML_SYCL_FA_DEC_DPAS"):
        monkeypatch.delenv(key, raising=False)
    backend = module.Bonsai25ReasoningBackend(str(model), mode="none")
    backend.server_path = str(server)
    backend._managed_runtime_verified = True
    return backend, module, tune, rows, server


def test_raw_t2_scope_and_effective_fingerprint(raw_t2_backend, monkeypatch):
    backend, module, tune, rows, _ = raw_t2_backend
    backend.preflight()
    assert backend._runtime_env()["GGML_SYCL_PTQ1_T2"] == "all"
    assert "GGML_SYCL_PTQ1_T2" not in module.os.environ
    actual = tune._fingerprint(backend)
    assert actual
    backend._raw_t2_disabled = True
    backend._reset_native_profile(use_cache=False)
    backend.preflight()
    assert "GGML_SYCL_PTQ1_T2" not in backend._runtime_env()
    fallback = tune._fingerprint(backend)
    assert fallback and actual != fallback
    # An explicit override is never modified, including MTP.
    monkeypatch.setenv("GGML_SYCL_PTQ1_T2", "off")
    backend.mode = "mtp"
    backend._raw_t2_disabled = False
    backend._reset_native_profile(use_cache=False)
    backend.preflight()
    assert backend._runtime_env()["GGML_SYCL_PTQ1_T2"] == "off"
    assert not backend._raw_t2_auto
    monkeypatch.delenv("GGML_SYCL_PTQ1_T2")
    backend.preflight()
    assert "GGML_SYCL_PTQ1_T2" not in backend._runtime_env()


@pytest.mark.parametrize("scenario", ["mtp", "other_gpu", "mixed", "linux", "unverified", "explicit", "cpu", "pq2"])
def test_raw_t2_not_applied_outside_measured_scope(raw_t2_backend, monkeypatch, scenario):
    from config.bonsai_models import GGUF_MTP_HASHES
    backend, module, tune, rows, server = raw_t2_backend
    if scenario == "mtp":
        backend.mode = "auto"
    elif scenario == "other_gpu":
        rows[:] = ["SYCL0: Intel(R) Arc(TM) A770 GPU"]
    elif scenario == "mixed":
        rows.append("SYCL1: Intel(R) Arc(TM) A770 GPU")
    elif scenario == "linux":
        monkeypatch.setattr(module.platform, "system", lambda: "Linux")
    elif scenario == "unverified":
        backend._managed_runtime_verified = False
    elif scenario == "explicit":
        monkeypatch.setenv("SMARTAI_BONSAI_SERVER", str(server))
    elif scenario == "cpu":
        backend.n_gpu_layers = 0
    elif scenario == "pq2":
        target = next(value for filename, value in GGUF_MTP_HASHES.items() if "-PQ2_0-" in filename)
        monkeypatch.setattr(module, "sha256_file", lambda *_: target)
    backend.preflight()
    assert "GGML_SYCL_PTQ1_T2" not in backend._runtime_env()
    assert not backend._raw_t2_auto


@pytest.mark.parametrize("cancel", [False, True])
def test_raw_t2_startup_fallback_retains_same_sycl_and_respects_cancel(raw_t2_backend, monkeypatch, cancel):
    from core.engines.prism_speculative_engine import PrismSpeculativeReasoningBackend
    backend, module, _, rows, server = raw_t2_backend
    installs, launches = [], []
    def ensure(cancelled, *, prefer_sycl=None):
        installs.append(prefer_sycl)
        assert not cancelled()
        return str(server)
    monkeypatch.setattr(module, "ensure_bonsai_server", ensure)
    def start(self, cancelled_now, **kwargs):
        launches.append((self.server_path, self._runtime_env().get("GGML_SYCL_PTQ1_T2")))
        if len(launches) == 1:
            if cancel:
                self.cancel_generation()
            raise RuntimeError("T2 start failure")
        assert not cancelled_now()
        self.is_loaded = True
        return True
    monkeypatch.setattr(PrismSpeculativeReasoningBackend, "_start_verified_server", start)
    assert backend.load_model() is (not cancel)
    assert installs == [None]
    assert launches == [(str(server), "all")] + ([] if cancel else [(str(server), None)])
    backend.unload_model()


def test_bonsai_help_and_device_probe_hide_windows_console(raw_t2_backend, monkeypatch):
    backend, module, tune, _, _ = raw_t2_backend
    flag = 0x08000000
    monkeypatch.setattr(module.subprocess, "CREATE_NO_WINDOW", flag, raising=False)
    calls = []
    def run(command, **kwargs):
        calls.append((command[-1], kwargs["creationflags"]))
        return SimpleNamespace(returncode=0,
                               stdout="--spec-type draft-mtp --spec-draft-n-max --jinja" if command[-1] == "--help"
                               else "SYCL0: Intel(R) Arc(TM) 140V GPU (16GB) (18376 MiB, 6334 MiB free)",
                               stderr="")
    monkeypatch.setattr(module.subprocess, "run", run)
    monkeypatch.setattr(tune, "_devices", _actual_devices)
    backend.preflight()
    assert calls == [("--help", flag), ("--list-devices", flag)]
    assert backend._raw_t2_auto


def test_cuda_auto_probe_and_vulkan_fallback(machine, monkeypatch):
    monkeypatch.setattr(accelerator_runtime, "display_vendors", lambda: {"nvidia"})
    keys = []
    monkeypatch.setattr(runtime, "_ensure_pinned_server", lambda key, _: keys.append(key) or key)
    monkeypatch.setattr(runtime, "_probe_cuda", lambda *_: None, raising=False)
    assert runtime.ensure_bonsai_server() == "bin-win-cuda-12.4-x64.zip"
    assert keys == ["bin-win-cuda-12.4-x64.zip"]
    def no_cuda(*_):
        raise RuntimeError("no GPU")
    monkeypatch.setattr(runtime, "_probe_cuda", no_cuda, raising=False)
    assert runtime.ensure_bonsai_server() == "bin-win-vulkan-x64.zip"
    assert keys[-2:] == ["bin-win-cuda-12.4-x64.zip", "bin-win-vulkan-x64.zip"]
    monkeypatch.setenv("SMARTAI_BONSAI_NATIVE_VARIANT", "cuda")
    with pytest.raises(RuntimeError, match="no GPU"):
        runtime.ensure_bonsai_server()


@pytest.mark.parametrize("free,fail_compact,cap,expected", [
    (20.7, False, None, ["compact"]),
    (20.7, True, None, ["compact", "vulkan"]),
    (19.2, False, None, ["compact"]),
    (18.0, False, None, ["vulkan"]),
    (19.2, False, 21.0, ["compact"]),
    (18.0, True, 21.0, ["compact", "vulkan"]),
    (.4, False, 25.0, ["compact"]),
    (.4, True, 25.0, ["compact", "vulkan"]),
])
def test_compact_fallback_order_and_headroom(machine, monkeypatch, tmp_path, free, fail_compact, cap, expected):
    from config.bonsai_models import CRACK_GGUF_FILE
    from core.engines import bonsai25_engine as module
    from core.engines.prism_speculative_engine import PrismSpeculativeReasoningBackend
    monkeypatch.setattr(runtime, "get_portable_data_dir", lambda: str(tmp_path))
    base = tmp_path / "bonsai_native" / runtime.RELEASE
    servers = {"sycl": str(base / "bin-win-sycl-x64" / "llama-server.exe"),
               "compact": str(base / runtime.COMPACT_SYCL_DIR / "llama-server.exe"),
               "vulkan": str(base / "bin-win-vulkan-x64" / "llama-server.exe")}
    names = {v: k for k, v in servers.items()}
    starts = []
    monkeypatch.setattr(module, "ensure_bonsai_server", lambda cancelled, prefer_sycl=None:
                        servers["vulkan" if prefer_sycl is False else "sycl"])
    monkeypatch.setattr(module, "verified_compact_sycl_server", lambda *_: servers["compact"])
    monkeypatch.setattr(module, "available_ram_gib", lambda: free)
    monkeypatch.setattr(module.Bonsai25ReasoningBackend, "preflight", lambda self, cancelled: None)
    def start(self, cancelled_now, **kwargs):
        kind = names[self.server_path]
        starts.append(kind)
        if kind == "compact" and fail_compact:
            raise RuntimeError("memory pressure")
        self.is_loaded = True
        return True
    monkeypatch.setattr(PrismSpeculativeReasoningBackend, "_start_verified_server", start)
    backend = module.Bonsai25ReasoningBackend(str(tmp_path / CRACK_GGUF_FILE), n_ctx=65536,
                                               n_gpu_layers=-1, mode="mtp", memory_limit_gb=cap)
    assert backend.load_model()
    assert starts == expected
    assert backend._compact_text_only == (expected[-1] == "compact")
    backend.unload_model()


def test_compact_vision_review_switches_to_projected_runtime(machine, monkeypatch, tmp_path):
    from core.engines import bonsai25_engine as module
    backend = module.Bonsai25ReasoningBackend(str(tmp_path / "target.gguf"))
    backend._compact_text_only = True
    events = []
    def switch(*_, **__):
        events.append("projected")
        backend._compact_text_only = False
    monkeypatch.setattr(backend, "_switch_to_vulkan", switch)
    monkeypatch.setattr(backend, "prepare_request", lambda: events.append("prepare"))
    monkeypatch.setattr(module.GGUFReasoningBackend, "review_media_input", lambda *a: events.append("review"))
    backend.review_media_input("fixture.png", "image")
    assert events == ["projected", "prepare", "review"]


def test_compact_launch_keeps_context_and_defers_projector(tmp_path):
    from config.bonsai_models import CRACK_GGUF_FILE, GGUF_MTP_HASHES
    from core.engines import bonsai25_engine as module
    from core.speculative_runtime import SpeculativePlan
    target = str(tmp_path / CRACK_GGUF_FILE)
    backend = module.Bonsai25ReasoningBackend(target, mode="mtp", n_ctx=65536,
                                               n_gpu_layers=-1, mmproj_path="vision.gguf")
    backend._plan = SpeculativePlan("mtp", "mtp", GGUF_MTP_HASHES[CRACK_GGUF_FILE], None, 4)
    backend._compact_text_only = True
    command = backend._build_command(12345)
    assert "--no-mmproj" in command and "--mmproj" not in command
    assert command[command.index("--fit") + 1] == "off"
    assert command[command.index("-c") + 1] == "65536"
    assert command[command.index("--spec-draft-n-max") + 1] == "4"
    backend._compact_text_only = False
    command = backend._build_command(12345)
    assert command[command.index("--mmproj") + 1] == "vision.gguf"


def test_compact_start_failure_falls_back_to_vulkan(machine, monkeypatch, tmp_path):
    from config.bonsai_models import CRACK_GGUF_FILE
    from core.engines import bonsai25_engine as module
    from core.engines.prism_speculative_engine import PrismSpeculativeReasoningBackend
    monkeypatch.setattr(runtime, "get_portable_data_dir", lambda: str(tmp_path))
    base = tmp_path / "bonsai_native" / runtime.RELEASE
    sycl = str(base / "bin-win-sycl-x64" / "llama-server.exe")
    compact = str(base / runtime.COMPACT_SYCL_DIR / "llama-server.exe")
    vulkan = str(base / "bin-win-vulkan-x64" / "llama-server.exe")
    monkeypatch.setattr(module, "ensure_bonsai_server", lambda cancelled, prefer_sycl=None: vulkan if prefer_sycl is False else sycl)
    monkeypatch.setattr(module, "verified_compact_sycl_server", lambda *_: compact)
    monkeypatch.setattr(module, "available_ram_gib", lambda: 19.2)
    monkeypatch.setattr(module.Bonsai25ReasoningBackend, "preflight", lambda *a, **k: None)
    starts = []
    def start(self, cancelled_now, **kwargs):
        starts.append(self.server_path)
        if self.server_path == compact:
            raise RuntimeError("memory pressure")
        self.is_loaded = True
        return True
    monkeypatch.setattr(PrismSpeculativeReasoningBackend, "_start_verified_server", start)
    backend = module.Bonsai25ReasoningBackend(str(tmp_path / CRACK_GGUF_FILE), mode="mtp",
                                               n_ctx=65536, n_gpu_layers=-1)
    assert backend.load_model()
    assert starts == [compact, vulkan]
    assert not backend._compact_text_only
    backend.unload_model()


def test_live_memory_cap_uses_app_and_worker_total(monkeypatch, tmp_path):
    from core.engines import bonsai25_engine as module
    from core.memory_watchdog import SystemMemoryWatchdog
    backend = module.Bonsai25ReasoningBackend(str(tmp_path / "target.gguf"), memory_limit_gb=20)
    monkeypatch.setattr(module, "available_ram_gib", lambda: 1.2)
    monkeypatch.setattr(backend, "owned_process_ids", lambda: [123])
    used = [19.9]
    def stats(owned_pids):
        assert owned_pids == [123]
        return {"process_memory_known": True, "owned_memory_complete": True,
                "total_allocated_bytes": int(used[0]*1024**3)}
    monkeypatch.setattr(SystemMemoryWatchdog, "get_detailed_memory_breakdown", stats)
    assert backend._memory_guard_reason(sycl=True) is None
    used[0] = 20
    assert "20 GiB" in backend._memory_guard_reason(sycl=True)
    backend.speed_memory_limit_gb = 21
    assert backend._memory_guard_reason(sycl=True) is None
    backend.speed_memory_limit_gb = None
    assert "Automatic" in backend._memory_guard_reason(sycl=True)
    backend.speed_memory_limit_gb = 25
    monkeypatch.setattr(module, "available_ram_gib", lambda: .9)
    assert backend._memory_guard_reason(sycl=True) is None
    assert backend._compact_headroom_ok()


def test_emergency_kill_is_separate_from_cap_fallback(monkeypatch, tmp_path):
    import psutil
    from core.engines import bonsai25_engine as module
    backend = module.Bonsai25ReasoningBackend(str(tmp_path / "target.gguf"), memory_limit_gb=25)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(available=800*1024**2))
    assert not backend._critical_host_stop()
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(available=24*1024**2))
    assert backend._critical_host_stop()
    assert backend._compact_headroom_ok()  # not a routing threshold


@pytest.mark.parametrize("supported,expected", [(True, "vulkan"), (False, "sycl")])
def test_missing_compact_overlay_only_uses_full_on_unvalidated_devices(machine, monkeypatch, tmp_path, supported, expected):
    from config.bonsai_models import CRACK_GGUF_FILE
    from core.engines import bonsai25_engine as module
    from core.engines.prism_speculative_engine import PrismSpeculativeReasoningBackend
    monkeypatch.setattr(runtime, "get_portable_data_dir", lambda: str(tmp_path))
    base = tmp_path / "bonsai_native" / runtime.RELEASE
    sycl = str(base / "bin-win-sycl-x64" / "llama-server.exe")
    vulkan = str(base / "bin-win-vulkan-x64" / "llama-server.exe")
    monkeypatch.setattr(module, "ensure_bonsai_server", lambda cancelled, prefer_sycl=None: vulkan if prefer_sycl is False else sycl)
    monkeypatch.setattr(module, "verified_compact_sycl_server", lambda *_: None)
    monkeypatch.setattr(module, "compact_sycl_device_supported", lambda *_: supported)
    monkeypatch.setattr(module.Bonsai25ReasoningBackend, "preflight", lambda *a, **k: None)
    starts = []
    def start(self, cancelled_now, **kwargs):
        starts.append(self.server_path)
        self.is_loaded = True
        return True
    monkeypatch.setattr(PrismSpeculativeReasoningBackend, "_start_verified_server", start)
    backend = module.Bonsai25ReasoningBackend(str(tmp_path / CRACK_GGUF_FILE), mode="mtp", n_ctx=65536, n_gpu_layers=-1, memory_limit_gb=25)
    assert backend.load_model()
    assert starts == [vulkan if expected == "vulkan" else sycl]
    backend.unload_model()


def test_pinned_compact_download_installs_only_overlay_and_preserves_original(machine, monkeypatch, tmp_path):
    monkeypatch.setattr(runtime, "get_portable_data_dir", lambda: str(tmp_path))
    folder=tmp_path / "bonsai_native" / runtime.RELEASE / "bin-win-sycl-x64"
    folder.mkdir(parents=True)
    original=folder / "llama-server.exe"
    original.write_bytes(b"original native server")
    (folder / "ggml-sycl.dll").write_bytes(b"full DLL")
    (folder / "dependency.dll").write_bytes(b"support")
    compact=b"verified compact DLL"
    monkeypatch.setattr(runtime, "COMPACT_SYCL_DLL_SHA256", hashlib.sha256(compact).hexdigest())
    receipt=dict(runtime.COMPACT_SYCL_RECEIPT)
    def download(artifact, path, cancel):
        assert artifact == runtime.COMPACT_SYCL_ARCHIVE
        with zipfile.ZipFile(path,"w") as z:
            z.writestr("receipt.json",json.dumps(receipt)); z.writestr("LICENSE", "MIT")
            z.writestr("ggml-sycl.dll",compact);z.writestr("test-backend-ops.exe",b"unused")
    monkeypatch.setattr(runtime,"_download",download)
    monkeypatch.setattr(runtime,"_probe_sycl",lambda *_:"SYCL0: Intel(R) Arc(TM) 140V GPU (100 MiB free)")
    server=Path(runtime.verified_compact_sycl_server(original))
    assert server.parent.name==runtime.COMPACT_SYCL_DIR
    assert server.read_bytes()==original.read_bytes()
    assert server.with_name("ggml-sycl.dll").read_bytes()==compact
    assert (folder / "ggml-sycl.dll").read_bytes()==b"full DLL"
    assert server.with_name("dependency.dll").read_bytes()==b"support"
    assert not server.with_name("test-backend-ops.exe").exists()
    monkeypatch.setattr(runtime,"_download",lambda *a: pytest.fail("cached overlay must not redownload"))
    assert runtime.verified_compact_sycl_server(original)==str(server)


# Restart cache compatibility and one-shot restoration regression coverage.
from core.context_memory import ChatArchive
from core.native_restart_cache import save, restore, discard
from pathlib import Path


class _RestartCacheBackend:
    _native_disk_prompt_cache_enabled=True
    def __init__(self, tmp):
        self.server_path=str(tmp/'server');Path(self.server_path).write_bytes(b'worker-v1')
        self.restored=None
    def _slot_checkpoint_identity(self): return ('same model','same profile')
    def save_media_prefix(self,directory):
        file=Path(directory)/'slot.bin';file.write_bytes(b'actual cache')
        return (self._slot_checkpoint_identity(),file,8,file.stat().st_size)
    def restore_media_prefix(self, checkpoint):
        identity,file,tokens,size=checkpoint
        assert identity==self._slot_checkpoint_identity() and tokens==8
        self.restored=file.read_bytes();file.unlink();return True


def test_clean_restart_restores_verified_prefix_once(tmp_path):
    b=_RestartCacheBackend(tmp_path); a=ChatArchive(str(tmp_path/'memory.db'),'model');a.append({'role':'user','content':'hello'})
    assert save(b,a)
    c=ChatArchive(a.path,a.tab);c.append({'role':'user','content':'next'})
    assert restore(b,c) and b.restored==b'actual cache'
    assert not restore(b,c)


def test_different_runtime_and_reset_reject_cache(tmp_path):
    b=_RestartCacheBackend(tmp_path);a=ChatArchive(str(tmp_path/'memory.db'),'model')
    assert save(b,a);Path(b.server_path).write_bytes(b'worker-v2')
    assert not restore(b,a)
    assert save(b,a);a.clear();assert not restore(b,a)
    assert save(b,a);discard(a);assert not restore(b,a)


def test_disabled_persistent_cache_never_saves(tmp_path):
    b=_RestartCacheBackend(tmp_path);a=ChatArchive(str(tmp_path/'memory.db'),'model')
    b._native_disk_prompt_cache_enabled=False
    assert not save(b,a)
