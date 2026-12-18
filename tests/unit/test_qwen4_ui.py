"""Qwen4 desktop settings and actual image-call guards need no real server."""
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from config.qwen4_models import QWEN4_PRESETS, qwen4_preset
from tests.unit.test_gui_lossless_speedups import make_app
from tests.unit.test_strata_gui import app as desktop_app


TERNARY = "qwen4_ternary_server"


def test_picker_requires_separately_saved_loopback_connections(monkeypatch, tmp_path):
    from core import gui_qwen4 as gui
    app, mod = make_app(monkeypatch, tmp_path)
    path = tmp_path / "prefs.json"
    path.write_text('{"lossless_speedups":{"speculative_mode":"mtp"}}')
    ternary = qwen4_preset(TERNARY)
    entries = [ternary]
    # Exercise independent preferences when more than one vetted preset exists,
    # without silently adding a second preset to the runtime's vetted catalog.
    alternate = "qwen4_test_vetted_second"
    monkeypatch.setitem(QWEN4_PRESETS, alternate,
                         {**QWEN4_PRESETS[TERNARY], "model_id": "smartai-qwen4-test",
                          "checkpoint_filename": "Qwen4-test-second.gguf"})
    entries.append(qwen4_preset(alternate))
    with pytest.raises(ValueError, match="Configure"):
        gui.qwen4_load_info(ternary, path)
    assert not list(tmp_path.glob("qwen4*"))

    for info, origin in zip(entries, ("http://127.0.0.1:8011", "http://127.0.0.1:8012")):
        gui.open_qwen4_settings(app, info, path, tk=mod.tk)
        window, value, save, status = app._qwen4_dialogs[info["id"]]
        assert value.get() == ""  # never preselect a service, alias or password
        value.set("https://example.com")
        save.cget("command")()
        assert "not saved" in status.cget("text")
        assert not (tmp_path / f'{info["id"]}.json').exists()
        value.set(origin)
        save.cget("command")()
        assert "Saved" in status.cget("text")
        assert "qwen4_connection" not in info  # editor never mutates live model metadata
        assert not app.engine.configure_calls
        window.destroy()

    for info, origin in zip(entries, ("http://127.0.0.1:8011", "http://127.0.0.1:8012")):
        # A copy can select a preset, but it cannot substitute a checkpoint or alias.
        cfg = gui.qwen4_load_info({**info, "checkpoint_filename": "substituted.gguf", "model_id": "generic"}, path)[
            "qwen4_connection"
        ]
        assert cfg.base_url == origin and cfg.checkpoint_filename == info["checkpoint_filename"]
        assert cfg.model_id == info["model_id"]
    assert path.read_text() == '{"lossless_speedups":{"speculative_mode":"mtp"}}'
    with pytest.raises(ValueError, match="available built-in"):
        gui.qwen4_load_info({**ternary, "key": "unpublished", "id": "unpublished"}, path)


def test_image_guard_requires_the_loaded_verified_backend_before_calling(tmp_path):
    from core.gui_qwen4 import qwen4_image_available, qwen4_review_image
    stop = Event()
    hook = Mock(return_value={"perception_available": True, "review": "Blue square."})
    backend = SimpleNamespace(runtime="qwen4_server", is_loaded=True, supports_media_input=lambda kind: False,
                              review_media_input=hook)
    engine = SimpleNamespace(controller_backend=backend, active_backend="controller")
    image = str(tmp_path / "image.png")
    assert not qwen4_image_available(engine)
    with pytest.raises(ValueError, match="not verified"):
        qwen4_review_image(engine, image, "What color?", stop)
    hook.assert_not_called()

    backend.supports_media_input = lambda kind: kind == "image"
    assert qwen4_image_available(engine)
    assert qwen4_review_image(engine, image, "What color?", stop)["review"] == "Blue square."
    call = hook.call_args.kwargs
    assert call["path"] == image and call["kind"] == "image" and call["prompt"] == "What color?"
    stop.set()
    assert call["cancelled"]()
    hook.reset_mock()
    with pytest.raises(InterruptedError):
        qwen4_review_image(engine, image, "What color?", stop)
    hook.assert_not_called()



@pytest.mark.parametrize("verified", [False, True])
def test_desktop_image_chip_calls_only_attested_runtime(desktop_app, tmp_path, verified, monkeypatch):
    # The adapter's own tests prove decodable file/transport semantics. This
    # exercises deterministic Tk handoff and cancellation without a real GPU.
    app = desktop_app
    namespace = type(app)._on_send_message.__globals__
    monkeypatch.setattr(namespace["threading"], "Thread",
                        lambda target, args=(), kwargs=None, **unused:
                        SimpleNamespace(start=lambda: app.pending.append(lambda: target(*args, **(kwargs or {})))))
    image = tmp_path / "photo.png"
    image.write_bytes(b"test-only fake; adapter is replaced by a strict proof stub")
    app.active_tab_id = TERNARY
    app.models_config[TERNARY] = qwen4_preset(TERNARY)
    app.chat_history[TERNARY] = []
    app.attached_file_path = str(image)
    app.txt_input.text = "What shape is visible?"
    app._on_remove_attachment = lambda: setattr(app, "attached_file_path", None)
    image_reply = Mock(return_value={"perception_available": True, "review": "A square."})
    app.engine.active_backend = "controller"
    app.engine.controller_backend = SimpleNamespace(
        runtime="qwen4_server", is_loaded=True, n_ctx=4096, supports_media_input=lambda kind: verified,
        review_media_input=image_reply,
    )

    app._on_send_message()
    if not verified:
        assert not app.pending
        assert app.attached_file_path == str(image)
        assert "not verified" in app._append_ai_message.call_args.args[0]
        image_reply.assert_not_called()
    else:
        assert app.attached_file_path is None
        app.pending.pop(0)()
        app.root.drain()
        assert image_reply.call_args.kwargs["path"] == str(image)
        assert image_reply.call_args.kwargs["prompt"] == "What shape is visible?"
        assert app._append_ai_message.call_args.args[0] == "A square."
    app.multimodal.handle_command.assert_not_called()
    app.multimodal.stream_solve.assert_not_called()
