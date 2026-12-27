"""Model-free coverage of the new model selection and actual MTP wiring."""
import hashlib
import inspect
import json
from pathlib import Path
import sys
import threading
from types import ModuleType, SimpleNamespace

import pytest

from config.bonsai_models import (
    BONSAI_MLX_REPO, BONSAI_MLX_REVISION, BONSAI_GGUF_REPO, CRACK_GGUF_REPO,
    CRACK_MLX_REPO, GGUF_MTP_HASHES, MLX_MTP_FILE, MMPROJ_SHA256, bonsai_model_info,
)
from core.engines.bonsai25_engine import Bonsai25ReasoningBackend, PUBLISHER_CONTRACT
from core.mlx_mtp import MLXMTP


def test_official_and_crack_presets_select_mtp_in_both_formats():
    for crack, mlx_repo, gguf_repo in ((False, BONSAI_MLX_REPO, BONSAI_GGUF_REPO),
                                       (True, CRACK_MLX_REPO, CRACK_GGUF_REPO)):
        mlx = bonsai_model_info(crack=crack)
        native = bonsai_model_info(crack=crack, is_apple_silicon=False)
        assert mlx["repo_id"] == mlx_repo
        assert native["repo_id"] == gguf_repo
        assert mlx["repo_revision"] and native["repo_revision"]
        assert mlx["mtp_file"] in mlx["download_required_files"]
        assert "runtime/mtp_artifact.py" in mlx["download_required_files"]
        assert native["gguf_file"].endswith("-mtp.gguf")
        assert native["gguf_sha256"] == GGUF_MTP_HASHES[native["gguf_file"]]
        assert native["mmproj_repo_id"] == BONSAI_GGUF_REPO
        assert native["input_modalities"] == ["text", "image", "video"]


def test_settings_match_current_model_defaults_without_mutating_other_presets():
    from config.settings import MODEL_PRESETS, Settings
    settings = Settings(backend="mlx", device="cpu")
    assert settings.mlx_model_path == BONSAI_MLX_REPO
    assert settings.gguf_model_path == BONSAI_GGUF_REPO
    assert MODEL_PRESETS["model_1"]["default_repo_id"] == BONSAI_MLX_REPO
    assert MODEL_PRESETS["model_2"]["default_repo_id"] == CRACK_MLX_REPO
    assert MODEL_PRESETS["model_3"]["default_repo_id"] == "SG161222/RealVisXL_V5.0"


def _mock_mlx_pack(tmp_path, monkeypatch, *, symlink=False):
    runtime = tmp_path / "pack" / "runtime"
    runtime.mkdir(parents=True)
    (runtime / "mtp_artifact.py").write_text(
        "def load_mtp_head(model, sidecar):\n"
        "    return {'target': model, 'sidecar': str(sidecar)}\n")
    head = tmp_path / "pack" / MLX_MTP_FILE
    head.parent.mkdir()
    raw = b"synthetic MTP tensor fixture; no MLX tensors or model execution"
    if symlink:
        blob = tmp_path / "shared-blob"
        blob.write_bytes(raw)
        head.symlink_to(blob)
    else:
        head.write_bytes(raw)
    generation = ModuleType("mlx_vlm.generate")
    generation.generate_step = lambda draft_model=None, draft_kind=None, draft_block_size=None: None
    monkeypatch.setitem(sys.modules, "mlx_vlm.generate", generation)
    info = {"mtp_file": MLX_MTP_FILE, "mtp_sha256": hashlib.sha256(raw).hexdigest()}
    return tmp_path / "pack", info


@pytest.mark.parametrize("symlink", [False, True])
def test_verified_sidecar_is_loaded_and_passed_to_native_mtp_api(tmp_path, monkeypatch, symlink):
    pack, info = _mock_mlx_pack(tmp_path, monkeypatch, symlink=symlink)
    target = object()
    mtp = MLXMTP()
    result = mtp.configure(target, pack, info, mode="auto")
    assert result["mode"] == "mtp"
    options = mtp.generation_kwargs()
    assert options["draft_model"]["target"] is target
    assert options["draft_kind"] == "mtp"
    assert options["draft_block_size"] == 5
    mtp.configure(target, pack, info, mode="mtp", max_draft_tokens=3)
    assert mtp.generation_kwargs()["draft_block_size"] == 4
    assert mtp.telemetry()["speedup"] is None
    mtp.configure(target, pack, info, mode="none")
    assert mtp.generation_kwargs() == {}
    assert mtp.head is None


def test_wrong_head_and_old_dflash_cannot_be_enabled(tmp_path, monkeypatch):
    pack, info = _mock_mlx_pack(tmp_path, monkeypatch)
    (pack / MLX_MTP_FILE).write_bytes(b"different head")
    mtp = MLXMTP()
    with pytest.raises(ValueError, match="checksum"):
        mtp.configure(object(), pack, info)
    assert mtp.head is None
    with pytest.raises(ValueError, match="DFlash2"):
        mtp.configure(object(), pack, info, mode="dflash2")
    with pytest.raises(ValueError, match="no verified MTP"):
        mtp.configure(object(), pack, {}, mode="mtp")
    assert mtp.configure(object(), pack, {}, mode="auto")["mode"] == "none"


def test_mlx_rejects_runtime_without_actual_mtp_api(tmp_path, monkeypatch):
    pack, info = _mock_mlx_pack(tmp_path, monkeypatch)
    sys.modules["mlx_vlm.generate"].generate_step = lambda: None
    with pytest.raises(RuntimeError, match="mlx-vlm 0.6.3"):
        MLXMTP().configure(object(), pack, info)


@pytest.mark.parametrize("mode", ["auto", "lookup", "dflash2"])
def test_mlx_without_a_sidecar_ignores_native_only_draft_preferences(mode):
    mtp = MLXMTP()
    result = mtp.configure(object(), None, {}, mode=mode)
    assert result["mode"] == "none"
    assert result["requested_mode"] == mode
    assert mtp.generation_kwargs() == {}


def test_saving_speed_preferences_on_an_unloaded_model_does_not_load_mtp():
    from core.lossless_speed_control import apply_loaded_options
    backend = SimpleNamespace(
        model=None,
        configure_lossless_speedups=lambda **options: options,
        configure_speculation=lambda **options: pytest.fail("Saving preferences must not load a draft head"),
    )
    engine = SimpleNamespace(active_backend="mlx", mlx_backend=backend)
    result = apply_loaded_options(engine, {"speculative_mode": "auto"})
    assert result["speculation"] is None


def test_mlx_speed_configuration_ignores_saved_native_draft_path():
    from core.lossless_speed_control import apply_loaded_options
    configured = []
    def configure(**options):
        configured.append(options)
        return {"mode": "mtp"}
    backend = SimpleNamespace(model=object(), configure_speculation=configure,
                              configure_lossless_speedups=lambda **options: options)
    engine = SimpleNamespace(active_backend="mlx", mlx_backend=backend)
    result = apply_loaded_options(engine, {"speculative_mode": "auto", "max_draft_tokens": 3,
                                          "draft_model_path": "/legacy/dflash.gguf"})
    assert configured == [{"mode": "auto", "max_draft_tokens": 3, "draft_model_path": None}]
    assert result["speculation"]["mode"] == "mtp"


def test_formatted_api_prompt_is_preserved_with_its_output_limit(monkeypatch):
    # This model-free contract verifies prompt identity, not installed MLX stream initialization.
    monkeypatch.setattr("core.mlx_thread_owner._bind_mlx_generation_streams", lambda: None)
    from core.mlx_engine import MLXReasoningBackend
    class Formatted(str):
        _smartai_formatted_chat = True
        _smartai_api_max_tokens = 11
    backend = MLXReasoningBackend(model_info={})
    prompt = Formatted("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n")
    try:
        assert backend._prepare_vlm_prompt(prompt) is prompt
    finally:
        backend.unload_model()


def _native_backend(tmp_path, monkeypatch, *, crack=False, mode="auto"):
    info = bonsai_model_info(crack=crack, is_apple_silicon=False)
    model, projector = tmp_path / "selected.gguf", tmp_path / "projector.gguf"
    model.write_bytes(b"synthetic target fixture")
    projector.write_bytes(b"synthetic projector fixture")
    def digest(path, cancelled=None):
        return info["gguf_sha256"] if path == str(model) else MMPROJ_SHA256
    monkeypatch.setattr("core.engines.bonsai25_engine.sha256_file", digest)
    monkeypatch.setattr("core.engines.bonsai25_engine.subprocess.run", lambda *a, **k: SimpleNamespace(
        returncode=0, stdout="--spec-type draft-mtp --spec-draft-n-max --jinja", stderr=""))
    return Bonsai25ReasoningBackend(str(model), str(tmp_path / "llama-server"),
        model_sha256=info["gguf_sha256"], mmproj_path=str(projector), mode=mode)


@pytest.mark.parametrize("crack", [False, True])
def test_native_target_verified_mtp_launch_preserves_selected_model_projector_and_context(tmp_path, monkeypatch, crack):
    backend = _native_backend(tmp_path, monkeypatch, crack=crack)
    monkeypatch.setattr("subprocess.Popen", lambda *a, **k: pytest.fail("preflight must not start a model"))
    assert backend.preflight()["plan"]["runtime_contract"] == PUBLISHER_CONTRACT
    command = backend._build_command(9000)
    assert command[command.index("-m") + 1] == backend.model_path
    assert command[command.index("--mmproj") + 1] == backend.mmproj_path
    assert command[command.index("--spec-type") + 1] == "draft-mtp"
    assert command[command.index("--spec-draft-n-max") + 1] == "4"
    assert command[command.index("-c") + 1] == "32768"
    assert command[command.index("-np") + 1] == "1"
    assert backend.get_speculative_telemetry()["runtime_contract"] == PUBLISHER_CONTRACT
    assert not backend.get_speculative_telemetry()["output_equivalence_measured"]


def test_native_wrong_model_and_incompatible_drafter_are_rejected(tmp_path, monkeypatch):
    backend = _native_backend(tmp_path, monkeypatch)
    backend._selected_model_sha256 = "incorrect hash"
    with pytest.raises(ValueError, match="checksum"):
        backend.preflight()
    backend.mode = "dflash2"
    with pytest.raises(ValueError, match="not compatible"):
        backend.preflight()


def test_native_off_and_cancelled_request_recovery(tmp_path, monkeypatch):
    backend = _native_backend(tmp_path, monkeypatch, mode="none")
    assert backend.preflight()["plan"]["active_mode"] == "none"
    backend.is_loaded = True
    backend._process = SimpleNamespace(poll=lambda: None)
    backend._cancelled.set()
    backend.prepare_request()
    assert not backend._cancelled.is_set()
    payload = backend._completion_payload("user_data = 1", 16, 0.7, 0.8)
    assert "\nuser" not in payload["stop"]


@pytest.mark.parametrize("bonsai25, mode, enabled", [
    (True, "auto", True), (True, "mtp", True), (True, "none", True),
    (True, "mtp", False), (False, "dflash2", True),
])
@pytest.mark.parametrize("included_runtime", [False, True])
def test_model_load_keeps_legacy_native_paths_out_of_bonsai25(tmp_path, monkeypatch, bonsai25, mode, enabled, included_runtime):
    from core import pro_engine
    from core import bundled_native
    from core.engines.prism_speculative_engine import PrismSpeculativeReasoningBackend
    info = bonsai_model_info(is_apple_silicon=False) if bonsai25 else {"model_type": "text"}
    model_path = str(tmp_path / "model.gguf")
    monkeypatch.setattr(pro_engine, "resolve_gguf_artifacts", lambda *args: (model_path, None))
    monkeypatch.setattr(PrismSpeculativeReasoningBackend, "load_model", lambda self, **kwargs: True)
    monkeypatch.setattr(PrismSpeculativeReasoningBackend, "training_ready", lambda self: False)
    engine = pro_engine.ProReasoningEngine.__new__(pro_engine.ProReasoningEngine)
    engine._model_lock = threading.Lock()
    engine.unload_model = lambda: None
    engine.settings = SimpleNamespace(use_mock=False, auto_download=False, learning_implementation="legacy")
    engine.lossless_speed_options = {
        "enabled": enabled, "speculative_mode": mode, "max_draft_tokens": 3,
        "bonsai_kv_precision": "q8_0",
        "speculative_server_path": str(tmp_path / "old-server"),
        "draft_model_path": str(tmp_path / "old-dflash.gguf"),
        "speculative_runtime_receipt_path": str(tmp_path / "old-receipt.json"),
    }
    if included_runtime:
        engine.lossless_speed_options.update(speculative_server_path=bundled_native.INCLUDED_RUNTIME,
                                             speculative_runtime_receipt_path=None)
        resolved = {"speculative_server_path": str(tmp_path / "moved app/runtime/native/llama-server"),
                    "speculative_runtime_receipt_path": str(tmp_path / "moved app/runtime/native/llama-server.smartai.json")}
        def discover(*args):
            if bonsai25:
                pytest.fail("Bonsai 2.5 must not inspect the older included runtime")
            return resolved
        monkeypatch.setattr(bundled_native, "bundled_runtime_options", discover)
    engine._context_budget_tokens = 65536
    # Exercise load routing without unrelated memory/tuning lifecycle wrappers.
    load = inspect.unwrap(pro_engine.ProReasoningEngine.load_model)
    result = load(engine, "Selected GGUF", model_path=model_path, backend="gguf", model_info=info)
    assert result["status"] == "loaded"
    backend = engine.gguf_backend
    assert backend.mode == (mode if enabled else "none")
    assert backend.max_draft_tokens == 3
    assert backend.n_ctx == 65536
    if bonsai25:
        assert isinstance(backend, Bonsai25ReasoningBackend)
        assert backend._managed_server is True
        assert backend.kv_cache_precision == "q8_0"
        assert backend.draft_model_path is None
        assert backend.runtime_receipt_path is None
    else:
        assert type(backend) is PrismSpeculativeReasoningBackend
        assert not hasattr(backend, "kv_cache_precision")
        selected = resolved if included_runtime else engine.lossless_speed_options
        assert backend.server_path == selected["speculative_server_path"]
        assert backend.draft_model_path == engine.lossless_speed_options["draft_model_path"]
        assert backend.runtime_receipt_path == selected["speculative_runtime_receipt_path"]


def test_snapshot_lookup_uses_exact_model_and_projector_revisions(monkeypatch, tmp_path):
    from core.controller_runtime import resolve_gguf_artifacts
    info = bonsai_model_info(is_apple_silicon=False)
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / info["gguf_file"]).write_bytes(b"fixture")
    (model_dir / info["mmproj_file"]).write_bytes(b"fixture")
    calls = []
    def resolve(identifier, revision=None, **options):
        calls.append((identifier, revision, options))
        return str(model_dir)
    monkeypatch.setattr("core.controller_runtime.resolve_local_snapshot", resolve)
    resolve_gguf_artifacts(info["repo_id"], info)
    selected = [info["gguf_file"]]
    if not info.get("mmproj_repo_id") or info["mmproj_repo_id"] == info["repo_id"]:
        selected.append(info["mmproj_file"])
    assert calls == [(info["repo_id"], info["repo_revision"],
                      {"allow_patterns": selected, "required_files": selected}),
                     (info["mmproj_repo_id"], info["mmproj_repo_revision"],
                      {"allow_patterns": [info["mmproj_file"]], "required_files": [info["mmproj_file"]]})]


@pytest.mark.parametrize("crack", [False, True])
@pytest.mark.parametrize("apple", [False, True])
def test_registry_overlay_preserves_each_bonsai_format_cache(tmp_path, monkeypatch, crack, apple):
    from config.settings import MODEL_PRESETS
    from core.hf_downloader import merge_model_artifact_selection, resolve_cached_model_path
    from core.controller_runtime import resolve_gguf_artifacts
    from core import hf_transfer
    selected = bonsai_model_info(crack=crack, is_apple_silicon=apple)
    preset = MODEL_PRESETS["model_2" if crack else "model_1"]
    merged = merge_model_artifact_selection(preset, selected)
    paths = {}
    model = tmp_path / ("models--" + selected["repo_id"].replace("/", "--")) / "snapshots" / selected["repo_revision"]
    model.mkdir(parents=True)
    files = selected.get("download_required_files") or [selected["gguf_file"]]
    for name in files:
        target = model / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"fixture")
    paths[selected["repo_id"]] = model
    if not apple:
        projector = tmp_path / ("models--" + selected["mmproj_repo_id"].replace("/", "--")) / "snapshots" / selected["mmproj_repo_revision"]
        projector.mkdir(parents=True, exist_ok=True)
        (projector / selected["mmproj_file"]).write_bytes(b"fixture")
        paths[selected["mmproj_repo_id"]] = projector
        assert not merged.get("download_required_files")
    def snapshot(**kwargs):
        assert kwargs["local_files_only"] is True
        return str(paths[kwargs["repo_id"]])
    monkeypatch.setattr(hf_transfer, "snapshot_download", snapshot)
    assert resolve_cached_model_path(merged, explicit_path=selected["repo_id"]) == str(model)
    if not apple:
        weights, mmproj = resolve_gguf_artifacts(str(model), merged)
        assert Path(weights) == model / selected["gguf_file"]
        assert Path(mmproj) == projector / selected["mmproj_file"]
        (projector / selected["mmproj_file"]).unlink()
        with pytest.raises(RuntimeError, match="projector|missing required artifact files.*mmproj"):
            resolve_gguf_artifacts(str(model), merged)


def test_unexpected_worker_exit_reloads_up_to_three_times(tmp_path, monkeypatch):
    backend = _native_backend(tmp_path, monkeypatch)
    backend.is_loaded = True
    backend._process = SimpleNamespace(poll=lambda: 19)
    attempts = []

    def restart(profile, cancelled, timeout):
        attempts.append(dict(profile))
        if len(attempts) < 3:
            raise RuntimeError('fixture startup failed')
        backend._process = SimpleNamespace(poll=lambda: None)
        backend.is_loaded = True

    monkeypatch.setattr(backend, '_restart_profile', restart)
    backend.prepare_request()
    assert len(attempts) == 3
    assert backend.is_loaded and backend._process.poll() is None


def test_unexpected_worker_exit_exhaustion_reports_actual_error(tmp_path, monkeypatch):
    backend = _native_backend(tmp_path, monkeypatch)
    backend.is_loaded = True
    backend._process = SimpleNamespace(poll=lambda: 23)
    attempts = []

    def restart(*args):
        attempts.append(1)
        raise RuntimeError('fixture startup failed')

    monkeypatch.setattr(backend, '_restart_profile', restart)
    with pytest.raises(RuntimeError, match='3 automatic reload attempts.*fixture startup failed'):
        backend.prepare_request()
    assert len(attempts) == 3
    assert not backend.is_loaded
    with pytest.raises(RuntimeError, match='3 automatic reload attempts'):
        backend.prepare_request()
    assert len(attempts) == 3


def test_intentional_unload_and_emergency_are_not_auto_reloaded(tmp_path, monkeypatch):
    backend = _native_backend(tmp_path, monkeypatch)
    monkeypatch.setattr(backend, '_restart_profile', lambda *args: pytest.fail('must not restart'))
    with pytest.raises(RuntimeError, match='not running'):
        backend.prepare_request()
    backend.is_loaded = True
    backend._process = SimpleNamespace(poll=lambda: 1)
    backend._native_emergency_stop = True
    with pytest.raises(RuntimeError, match='emergency'):
        backend.prepare_request()


def test_repeated_briefly_healthy_workers_share_three_attempt_budget(tmp_path, monkeypatch):
    backend = _native_backend(tmp_path, monkeypatch)
    backend.is_loaded = True
    attempts = []
    def restart(*args):
        attempts.append(1)
        backend._process = SimpleNamespace(poll=lambda: None)
        backend.is_loaded = True
    monkeypatch.setattr(backend, '_restart_profile', restart)
    for _ in range(3):
        backend._process = SimpleNamespace(poll=lambda: 7)
        backend.prepare_request()
    backend._process = SimpleNamespace(poll=lambda: 7)
    with pytest.raises(RuntimeError, match='3 automatic reload attempts'):
        backend.prepare_request()
    assert len(attempts) == 3 and not backend.is_loaded


def test_worker_recovery_cancel_is_not_retried(tmp_path, monkeypatch):
    backend = _native_backend(tmp_path, monkeypatch)
    backend.is_loaded = True
    backend._process = SimpleNamespace(poll=lambda: 13)
    attempts = []
    def restart(*args):
        attempts.append(1)
        backend.cancel_generation()
        raise RuntimeError('cancelled')
    monkeypatch.setattr(backend, '_restart_profile', restart)
    assert not backend.recover_dead_worker()
    assert len(attempts) == 1


def test_worker_crash_after_partial_output_is_not_replayed(tmp_path, monkeypatch):
    from core.engines.prism_speculative_engine import PrismSpeculativeReasoningBackend
    backend = _native_backend(tmp_path, monkeypatch)
    backend.is_loaded = True
    backend._process = SimpleNamespace(poll=lambda: None)
    def stream(owner, *args, **kwargs):
        yield 'partial content'
        owner._process = SimpleNamespace(poll=lambda: 17)
        raise RuntimeError('worker died')
    monkeypatch.setattr(PrismSpeculativeReasoningBackend, 'stream_generate_tokens', stream)
    monkeypatch.setattr(backend, '_restart_profile', lambda *a: pytest.fail('must not replay a partial answer'))
    response = backend.stream_generate_tokens('prompt')
    assert next(response) == 'partial content'
    with pytest.raises(RuntimeError, match='worker died'):
        next(response)


def test_real_worker_exit_is_reloaded_and_health_proven(tmp_path, monkeypatch):
    """Exercise actual process ownership, startup failures and loopback health."""
    backend = _native_backend(tmp_path, monkeypatch)
    backend.preflight()
    launches = []
    script = '''import http.server, sys
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(b'{"status":"ok"}')
    def log_message(self, *args): pass
http.server.HTTPServer(('127.0.0.1', int(sys.argv[1])), Handler).serve_forever()
'''
    def command(port):
        launches.append(port)
        if len(launches) in (2, 3):
            return [sys.executable, '-c', 'raise SystemExit(31)']
        return [sys.executable, '-c', script, str(port)]
    monkeypatch.setattr(backend, '_build_command', command)
    try:
        backend._start_verified_server(lambda: False, startup_timeout=5)
        initial = backend._process
        initial.terminate()
        initial.wait(timeout=5)
        assert backend.worker_recovery_needed()
        backend.prepare_request()
        assert len(launches) == 4 and backend._process is not initial
        assert backend._request('/health', timeout=2) == {'status': 'ok'}
        assert len(backend.owned_process_ids()) == 1
    finally:
        backend.unload_model()
    assert backend.owned_process_ids() == []

def test_q8_requires_explicit_runtime_support(tmp_path, monkeypatch):
    backend = _native_backend(tmp_path, monkeypatch)
    backend.kv_cache_precision = "q8_0"
    with pytest.raises(RuntimeError, match="does not support Q8"):
        backend.preflight()
    monkeypatch.setattr("core.engines.bonsai25_engine.subprocess.run", lambda *a, **k: SimpleNamespace(
        returncode=0, stdout="--spec-type draft-mtp --spec-draft-n-max --jinja --cache-type-k --cache-type-v --flash-attn q8_0 --spec-draft-type-k --spec-draft-type-v", stderr=""))
    assert backend.preflight()["status"] == "ready"

@pytest.mark.parametrize("server_variant", ["bin-win-sycl-compact-x64", "bin-win-sycl-x64", "bin-win-vulkan-x64", "bin-win-cuda-x64"])
def test_gpu_native_weight_loading_applies_to_supported_bonsai_variants(tmp_path, monkeypatch, server_variant):
    backend = _native_backend(tmp_path, monkeypatch)
    backend.server_path = str(tmp_path / server_variant / "llama-server")
    def probe(command, **kwargs):
        return SimpleNamespace(returncode=0, stdout=(
            "--spec-type draft-mtp --spec-draft-n-max --jinja --load-mode MODE\n- none: no special loading mode"
            if command[-1] == "--help" else "SYCL0: Intel Arc GPU"), stderr="")
    monkeypatch.setattr("core.engines.bonsai25_engine.subprocess.run", probe)
    backend.preflight()
    command = backend._build_command(9000)
    assert command[command.index("--load-mode") + 1] == "none"
    assert "--cache-type-k" in command and command[command.index("--cache-type-k") + 1] == "f16"
    assert backend.get_speculative_telemetry()["weight_load_mode"] == "unmapped"
