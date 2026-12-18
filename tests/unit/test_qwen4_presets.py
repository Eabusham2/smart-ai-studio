"""Qwen4 catalog checks without loading or downloading any model."""
from config.qwen4_models import QWEN4_PRESETS, qwen4_preset


def test_qwen4_options_are_separate_and_opt_in():
    assert list(QWEN4_PRESETS) == ["qwen4_ternary_server", "qwen4_uncensored_server"]
    for key in QWEN4_PRESETS:
        preset = qwen4_preset(key)
        assert preset["key"] == key and preset["qwen4_server"] is True
        assert preset["inference_only"] is True
        assert "repo_id" not in preset and "model_path" not in preset
        assert preset["checkpoint_filename"].endswith(".gguf")
        assert preset["projector_filename"].endswith(".gguf")
        assert preset["model_id"].startswith("smartai-qwen4-")
        assert len(preset["weights_revision"]) == 40
        assert qwen4_preset(key) is not preset


def test_abliterated_profile_reuses_actual_ternary_weights_and_vision():
    stock, alt = map(qwen4_preset, QWEN4_PRESETS)
    assert stock["ternary"] and alt["ternary"]
    assert not stock["uncensored"] and alt["uncensored"]
    assert stock["model_id"] != alt["model_id"]
    assert "lora_filename" not in stock and alt["lora_filename"].endswith("LoRA.gguf")
    for field in ("weights_repo", "weights_revision", "checkpoint_filename", "projector_filename"):
        assert stock[field] == alt[field]


def test_loader_refuses_unmatched_target_before_touching_current_model(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from core.pro_engine import ProReasoningEngine
    from core.engines import qwen4_server_engine as transport

    preset = qwen4_preset("qwen4_ternary_server")
    cfg = transport.Qwen4ServerConfig("http://127.0.0.1:8081", "untested.gguf",
                                       preset["model_id"], preset["projector_filename"])
    backend = Mock(side_effect=AssertionError("unverified selection must not connect"))
    monkeypatch.setattr(transport, "Qwen4ServerReasoningBackend", backend)
    engine = SimpleNamespace(unload_model=Mock())
    result = ProReasoningEngine._load_qwen4_server(engine, preset["name"], {**preset, "qwen4_connection": cfg})
    assert result["status"] == "error"
    engine.unload_model.assert_not_called()
    backend.assert_not_called()


def test_accepted_text_server_does_not_advertise_unverified_vision(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from core.pro_engine import ProReasoningEngine
    from core.engines import qwen4_server_engine as transport

    preset = qwen4_preset("qwen4_ternary_server")
    cfg = transport.Qwen4ServerConfig("http://127.0.0.1:8081", preset["checkpoint_filename"],
                                       preset["model_id"], preset["projector_filename"])
    remote = SimpleNamespace(load_model=Mock(return_value=True),
                             supports_media_input=Mock(return_value=False))
    monkeypatch.setattr(transport, "Qwen4ServerReasoningBackend", Mock(return_value=remote))
    engine = SimpleNamespace(unload_model=Mock(return_value={"status":"unloaded"}), _context_budget_tokens=8192)
    result = ProReasoningEngine._load_qwen4_server(engine, preset["name"], {**preset, "qwen4_connection": cfg})
    assert result["status"] == "loaded" and not result["trainable"]
    assert engine.controller_backend is remote and engine.active_input_modalities == {"text"}
    assert remote.load_model.call_args.kwargs["context_tokens"] == 8192
