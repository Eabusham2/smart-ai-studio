"""The two EAGLE-4 paths never change a previous model or drafting preference."""
from unittest.mock import Mock

from tests.unit.test_gui_lossless_speedups import make_app
from tests.unit.test_strata_context import app as context_app, apply_context


def test_old_drafting_options_and_config_button_are_independent(monkeypatch, tmp_path):
    app, _ = make_app(monkeypatch, tmp_path)
    app._open_lossless_speedups()
    from core.gui_lossless_speedups import _MODES
    assert _MODES == ("none", "auto", "lookup", "mtp", "dflash2", "eagle4_gguf")
    assert app._speedups_variables["speculative_mode"].get() == "auto"
    assert app._speedups_eagle4_button.cget("text") == "Configure EAGLE-4 server…"
    # Separate fields ensure the new local mode cannot overwrite old executable/head paths.
    values = app._speedups_variables
    assert values["eagle4_gguf_server_path"] is not values["speculative_server_path"]
    assert values["eagle4_gguf_draft_path"] is not values["draft_model_path"]
    assert not app.engine.configure_calls
    values["speculative_server_path"].set("/old/llama-server")
    values["draft_model_path"].set("/old/draft.gguf")
    values["eagle4_gguf_server_path"].set("/new/llama-server")
    values["eagle4_gguf_draft_path"].set("/new/eagle4.gguf")
    for mode in ("eagle4_gguf", "dflash2"):
        values["speculative_mode"].set(mode)
        app._speedups_save_button.cget("command")()
        saved = app.engine.configure_calls[-1]
        assert saved["speculative_mode"] == mode
        assert saved["speculative_server_path"] == "/old/llama-server"
        assert saved["draft_model_path"] == "/old/draft.gguf"
        assert saved["eagle4_gguf_server_path"] == "/new/llama-server"
        assert saved["eagle4_gguf_draft_path"] == "/new/eagle4.gguf"


def test_config_editor_saves_only_on_request_and_never_connects(monkeypatch, tmp_path):
    from core import gui_eagle4 as gui
    app, mod = make_app(monkeypatch, tmp_path)
    path = tmp_path / "preferences.json"
    path.write_text('{"lossless_speedups":{"speculative_mode":"dflash2"}}')
    probe = Mock(side_effect=AssertionError("Saving EAGLE-4 settings must not contact a server"))
    monkeypatch.setattr("core.eagle4_config.probe_eagle4", probe)
    gui.open_eagle4_settings(app, path, tk=mod.tk)
    dialog = app._eagle4_dialog
    gui.open_eagle4_settings(app, path, tk=mod.tk)
    assert app._eagle4_dialog is dialog and dialog.lifted
    assert app._eagle4_values["base_url"].get() == "http://127.0.0.1:30000"
    assert gui.load_eagle4_preferences(path) is None
    app._eagle4_values["base_url"].set("https://elsewhere.example/")
    app._eagle4_save_button.cget("command")()
    assert gui.load_eagle4_preferences(path) is None
    assert "not saved" in app._eagle4_status.cget("text").lower()
    app._eagle4_values["base_url"].set("http://127.0.0.1:3311")
    app._eagle4_save_button.cget("command")()
    assert gui.load_eagle4_preferences(path).base_url == "http://127.0.0.1:3311"
    assert path.read_text() == '{"lossless_speedups":{"speculative_mode":"dflash2"}}'
    assert app.engine.configure_calls == []
    probe.assert_not_called()


def test_picker_entry_requires_explicit_saved_config_and_preserves_catalog(tmp_path):
    from config.eagle4_preset import EAGLE4_MODEL_ID, eagle4_preset
    from core.gui_eagle4 import eagle4_load_info
    from core.eagle4_config import Eagle4Config, DEFAULT_BASE_URL, DEFAULT_TARGET_MODEL, DEFAULT_DRAFT_MODEL, save_eagle4_preferences
    import pytest
    info = eagle4_preset()
    path = tmp_path / "preferences.json"
    assert info["id"] == EAGLE4_MODEL_ID and info["inference_only"]
    assert not info.get("repo_id") and not info.get("model_path")
    with pytest.raises(ValueError, match="Configure"):
        eagle4_load_info(info, path)
    cfg = Eagle4Config(DEFAULT_BASE_URL, DEFAULT_TARGET_MODEL, DEFAULT_DRAFT_MODEL)
    save_eagle4_preferences(path, cfg)
    bound = eagle4_load_info(info, path)
    assert bound["eagle4_config"] == cfg and "eagle4_config" not in info


def test_eagle4_context_shows_verified_connection_limit_not_mlx_training(context_app):
    from types import SimpleNamespace
    from config.eagle4_preset import eagle4_preset
    # Exercise the same desktop integration as the trainable and Strata controls.
    app = context_app
    app.active_tab_id = "eagle4_server"
    app.models_config["eagle4_server"] = eagle4_preset()
    app.engine.controller_backend = SimpleNamespace(runtime="eagle4", is_loaded=True, n_ctx=8192)
    app._refresh_context_model_note()
    apply_context(app, "65536")  # cannot enlarge a server or change a different model's settings
    assert app.generation_cap_var.get() == "8192"
    assert "server" in app.lbl_generation_cap_reason.options["text"].lower()
    assert "consolidated into weights" not in app.lbl_generation_cap_reason.options["text"]
    assert app.engine._context_budget_tokens == 32768
    assert app.engine.mlx_backend.context_budget_tokens == 12345
