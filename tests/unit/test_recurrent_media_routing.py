"""Exercise Pro media handoffs and failure semantics without neural generation.

Numerical graph tests are separate local-only fixtures. These tests use real
codecs and the production routing path, with explicitly scripted model calls.
"""
from contextlib import contextmanager
from contextvars import copy_context
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from core import recurrent_depth as depth
from core.media_depth_policy import (
    current_media_passes, media_request_scope, record_media_execution,
    selected_media_request, validated_media_report,
)
from tests.unit.test_media_generation import media


def receipt(passes):
    return {"status": "executed", "executed": True, "requested_passes": passes,
            "actual_passes": passes, "backend": "scripted-routing-fixture"}


def test_selected_tool_retains_routed_budget_after_text_scope_closes(monkeypatch):
    from core.best_work import stream_best_work
    from tests.unit.test_best_work_tournament import make_controller

    @contextmanager
    def adapter(*_args):
        yield _args[1]

    monkeypatch.setattr(depth, "_scope_for", adapter)

    def respond(_model, call):
        if call["kind"] == "compare":
            return '{"winner":"A"}'
        if "ACTUAL selected file contents" in call["prompt"]:
            return "Finished."
        return '<tool_call>{"name":"read_file","arguments":{"path":"chosen.txt"}}</tool_call>'

    controller, _model, _probes, _actions = make_controller(respond, entropy=.5)
    controller.app.engine.router.pro_branches_mid = 4
    tools = controller.app.tools
    original, budgets = tools.execute_tool, []

    def execute(*args):
        assert depth.current_depth_policy() is None
        budgets.append(current_media_passes())
        record_media_execution(receipt(current_media_passes()), kind="image")
        return original(*args)

    tools.execute_tool = execute
    assert "".join(stream_best_work(controller, "Read chosen.txt", passes=2)).endswith("Finished.")
    assert budgets == [4]  # the extra temperature candidate must not make B=5
    assert controller.last_best_work_metadata["media_recurrent_depth"][0]["executions"][0]["actual_passes"] == 4
    assert current_media_passes() == 1


def test_media_budget_is_request_local_and_restores_on_failure():
    assert current_media_passes() == 1
    ordinary = copy_context()
    with pytest.raises(RuntimeError):
        with media_request_scope(8) as report:
            assert current_media_passes() == 8
            assert ordinary.run(current_media_passes) == 1
            with media_request_scope(2):
                assert current_media_passes() == 2
            assert current_media_passes() == 8
            raise RuntimeError("selected media failed")
    assert current_media_passes() == 1 and report["executions"] == []
    with selected_media_request({"branch_count": 17}) as evidence:
        assert evidence is None and current_media_passes() == 1


@pytest.mark.parametrize("value", [None, {}, {"executed": True, "actual_passes": 2},
                                  {"executed": True, "actual_passes": True},
                                  {"executed": False, "status": "completed"}])
def test_no_recurrent_success_without_matching_execution(value):
    with pytest.raises(RuntimeError):
        validated_media_report(value, 4)


def test_media_scope_preserves_steps_seed_and_output_codec(media):
    scopes = []

    @contextmanager
    def scope(pipe, passes, **_kwargs):
        scopes.append(passes)
        yield receipt(passes)

    media.monkeypatch.setitem(sys.modules, "core.recurrent_depth_media", SimpleNamespace(media_depth_scope=scope))
    repo = "SG161222/RealVisXL_V5.0"
    ordinary = media.engine.generate_image({"repo_id": repo, "seed": 73}, "panels", str(media.tmp / "ordinary.png"))
    assert not scopes and "recurrent_depth" not in ordinary
    with media_request_scope(4) as report:
        pro = media.engine.generate_image({"repo_id": repo, "seed": 73}, "panels", str(media.tmp / "pro.png"))
    assert pro["status"] == "success" and pro["recurrent_depth"]["actual_passes"] == 4
    assert scopes == [4] and media.calls[0] == media.calls[1]
    assert Path(pro["path"]).read_bytes() == Path(ordinary["path"]).read_bytes()
    assert report["executions"][0]["kind"] == "image"
    # A later request uses no previous Pro budget.
    media.engine.generate_image({"repo_id": repo}, "panels", str(media.tmp / "after.png"))
    assert scopes == [4]


def test_pipeline_failure_after_install_never_retries(media):
    cleanup = []

    @contextmanager
    def scope(*_args, **_kwargs):
        try:
            yield receipt(3)
        finally:
            cleanup.append(True)

    media.monkeypatch.setitem(sys.modules, "core.recurrent_depth_media", SimpleNamespace(media_depth_scope=scope))
    media.state.fail = TypeError("internal recurrent kernel failed")
    output = media.tmp / "failed.png"
    result = media.engine.generate_image({"repo_id": "SG161222/RealVisXL_V5.0"}, "panels",
                                        str(output), recurrent_passes=3)
    assert result["status"] == "error" and "internal recurrent" in result["error"]
    assert len(media.calls) == 1 and cleanup == [True] and not output.exists()


def test_unsupported_pipeline_falls_back_once_and_reports_it(media):
    from core.recurrent_depth import UnsupportedRecurrenceError

    @contextmanager
    def unsupported(*_args, **_kwargs):
        raise UnsupportedRecurrenceError("Unknown denoiser layout")
        yield

    media.monkeypatch.setitem(sys.modules, "core.recurrent_depth_media", SimpleNamespace(media_depth_scope=unsupported))
    result = media.engine.generate_image({"repo_id": "SG161222/RealVisXL_V5.0"}, "panels",
                                        str(media.tmp / "fallback.png"), recurrent_passes=4)
    assert result["status"] == "success" and len(media.calls) == 1
    assert result["recurrent_depth"]["status"] == "unsupported"
    assert result["recurrent_depth"]["executed"] is False


@pytest.mark.parametrize("passes", [1, 4])
def test_native_media_requires_receipt_only_in_pro(media, passes):
    received = []

    def native(_info, _prompt, output, **kwargs):
        from PIL import Image
        received.append(kwargs)
        Image.new("RGB", (16, 16), "red").save(output)
        return {"status": "success", "path": output}

    media.monkeypatch.setitem(sys.modules, "core.media_assets", SimpleNamespace(ensure_media_model_assets=lambda info, **kw: info))
    media.monkeypatch.setitem(sys.modules, "core.gguf_image_runtime", SimpleNamespace(generate_gguf_image=native))
    target = media.tmp / "native.png"
    result = media.engine.generate_image({"repo_id": "fixture/native", "image_backend": "gguf"},
                                        "panels", str(target), recurrent_passes=passes)
    if passes == 1:
        assert result["status"] == "success" and "recurrent_passes" not in received[0]
    else:
        assert result["status"] == "error" and "receipt" in result["error"]
        assert received[0]["recurrent_passes"] == 4 and not target.exists()


def test_audio_keeps_original_waveform_settings_and_restores_next_request(tmp_path, monkeypatch):
    import numpy as np
    from core.audio_engine import AudioGenerationEngine
    entered, calls = [], []

    @contextmanager
    def scope(_model, passes, **_kwargs):
        entered.append(passes)
        yield receipt(passes)

    monkeypatch.setitem(sys.modules, "core.recurrent_depth_media", SimpleNamespace(media_depth_scope=scope))
    def generate(**kwargs):
        calls.append(kwargs)
        return np.sin(np.arange(800, dtype=np.float32) / 13)

    engine = AudioGenerationEngine()
    engine.backend = "stable_audio_3"
    engine.model = SimpleNamespace(generate=generate, sample_rate=8000)
    baseline = engine.generate("tone", str(tmp_path / "ordinary.wav"), duration_seconds=.1, steps=8, cfg_scale=1)
    with media_request_scope(3) as report:
        pro = engine.generate("tone", str(tmp_path / "pro.wav"), duration_seconds=.1, steps=8, cfg_scale=1)
    assert pro["status"] == baseline["status"] == "success"
    assert entered == [3] and calls[0] == calls[1]
    assert Path(pro["path"]).read_bytes() == Path(baseline["path"]).read_bytes()
    assert pro["recurrent_depth"]["actual_passes"] == 3 and report["executions"][0]["kind"] == "audio"
    after = engine.generate("tone", str(tmp_path / "after.wav"), duration_seconds=.1, steps=8, cfg_scale=1)
    assert entered == [3] and "recurrent_depth" not in after


def test_pro_audio_does_not_replay_internal_type_error(tmp_path, monkeypatch):
    from core.audio_engine import AudioGenerationEngine
    calls, cleanup = [], []

    @contextmanager
    def scope(_engine, passes, **_kwargs):
        try:
            yield receipt(passes)
        finally:
            cleanup.append(True)

    def generate_audio(*, model, text, file_prefix, ref_audio=None):
        calls.append(text)
        raise TypeError("audio predictor kernel failed")

    monkeypatch.setitem(sys.modules, "core.recurrent_depth_audio", SimpleNamespace(autoregressive_audio_scope=scope))
    monkeypatch.setitem(sys.modules, "mlx_audio.tts.generate", SimpleNamespace(generate_audio=generate_audio))
    engine = AudioGenerationEngine()
    engine.backend, engine.model = "mlx_audio", object()
    result = engine.generate("one attempt", str(tmp_path / "error.wav"), recurrent_passes=4)
    assert result["status"] == "error" and "audio predictor kernel" in result["error"]
    assert calls == ["one attempt"] and cleanup == [True]


def test_unexecuted_audio_scope_cannot_overwrite_existing_output(tmp_path, monkeypatch):
    import numpy as np
    from core.audio_engine import AudioGenerationEngine

    @contextmanager
    def unused(*_args, **_kwargs):
        yield {"status": "unexecuted", "executed": False, "actual_passes": 0}

    monkeypatch.setitem(sys.modules, "core.recurrent_depth_media", SimpleNamespace(media_depth_scope=unused))
    engine = AudioGenerationEngine()
    engine.backend = "stable_audio_3"
    engine.model = SimpleNamespace(sample_rate=8000, generate=lambda **kw: np.zeros(800, dtype=np.float32))
    target = tmp_path / "saved.wav"
    target.write_bytes(b"previous completed waveform")
    result = engine.generate("tone", str(target), recurrent_passes=4)
    assert result["status"] == "error" and target.read_bytes() == b"previous completed waveform"
    assert not list(tmp_path.glob(".smartai-audio-depth-*"))
