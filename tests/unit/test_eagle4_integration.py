"""Application routing contracts for the explicit EAGLE-4 server selection.

These tests run the real Pro engine + production wrappers with lightweight
backends. No weights are loaded, model tokens generated, external server
contacted, benchmark run, or hardware speedup inferred. OS parametrization tests
client dispatch only, not native CUDA/ROCm/Metal support.
"""
from __future__ import annotations

import copy
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from core.lossless_speed_control import DEFAULT_OPTIONS
from tests.unit.test_lossless_app_integration import pro_module, engine_for


class FixtureBackend:
    runtime = "eagle4"
    can_train = False
    direct_torch_generation = False
    is_mlx_available = False
    supports_entropy = False

    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs
        self.model = self.tokenizer = None
        self.is_loaded = False
        self.last_error = ""
        self.last_usage = {}
        self.last_generation = {}
        self.memory_placement = {}
        self._cancelled = threading.Event()
        self.cancel_current_request = Mock(side_effect=self._cancelled.set)
        self.cancel_generation = self.cancel_current_request

    def load_model(self, **kwargs):
        self.is_loaded = True
        self.model = self
        self.tokenizer = SimpleNamespace(
            encode=lambda text, **options: [1, 2, 3],
            apply_chat_template=Mock(return_value="exact-fixture-template"),
        )
        return True

    def prepare_chat_prompt(self, messages):
        self.prepared_messages = copy.deepcopy(messages)
        return "exact-fixture-template"

    def unload_model(self):
        self.is_loaded = False
        self.model = self.tokenizer = None

    def training_ready(self):
        return False

    def n_ctx(self):
        return 8192

    def get_speculative_telemetry(self):
        return {"mode": "eagle4", "speedup_measured": False}


def config():
    from core.eagle4_config import Eagle4Config
    return Eagle4Config(base_url="http://127.0.0.1:30000", target_model="Qwen/Qwen3.8-27B",
                        draft_model="EAGLE-Corp/Qwen3.8-27B-EAGLE4")


def selected_info():
    return {"eagle4_server": True, "eagle4_config": config(), "controller_runtime": "eagle4",
            "backend_family": "eagle4", "input_modalities": ["text"]}


def prevent_generic_loaders(module, monkeypatch):
    for name in ("UniversalControllerBackend", "ensure_model_available", "MLXReasoningBackend",
                 "GGUFReasoningBackend", "PrismGGUFReasoningBackend", "BitNetCppReasoningBackend"):
        monkeypatch.setattr(module, name, Mock(side_effect=AssertionError(f"Unexpected {name}")))


@pytest.mark.parametrize("system,machine", [("Darwin", "arm64"), ("Windows", "AMD64"), ("Linux", "x86_64")])
def test_explicit_selection_uses_the_same_server_client_on_each_desktop(pro_module, monkeypatch, system, machine):
    import core.engines.eagle4_engine as adapter
    created = []

    class Backend(FixtureBackend):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            created.append(self)

    monkeypatch.setattr(adapter, "Eagle4ReasoningBackend", Backend)
    monkeypatch.setattr(pro_module, "platform", SimpleNamespace(system=lambda: system, machine=lambda: machine))
    prevent_generic_loaders(pro_module, monkeypatch)
    engine, _ = engine_for(pro_module, loaded=False)
    before = copy.deepcopy(engine.lossless_speed_options)
    result = engine.load_model("eagle4_server", model_info=selected_info())
    assert result["status"] == "loaded", result
    assert engine.active_backend == "controller"
    assert engine.controller_backend is created[0] and engine.controller_backend.runtime == "eagle4"
    assert engine.is_model_loaded
    assert not result.get("trainable", False)
    assert engine.lossless_speed_options == before
    assert len(created) == 1


def test_missing_configuration_fails_before_contact_or_any_model_download(pro_module, monkeypatch):
    import core.engines.eagle4_engine as adapter
    create = Mock(side_effect=AssertionError("No endpoint may be guessed"))
    monkeypatch.setattr(adapter, "Eagle4ReasoningBackend", create)
    prevent_generic_loaders(pro_module, monkeypatch)
    engine, _ = engine_for(pro_module, loaded=False)
    result = engine.load_model("eagle4_server", model_info={"eagle4_server": True})
    assert result["status"] == "error", result
    assert not engine.is_model_loaded
    create.assert_not_called()


def test_rejected_server_cannot_silently_load_a_local_model(pro_module, monkeypatch):
    import core.engines.eagle4_engine as adapter

    class Rejected(FixtureBackend):
        def load_model(self, **kwargs):
            self.last_error = "Server reports plain decoding, not EAGLE_HARNESS."
            return False

    monkeypatch.setattr(adapter, "Eagle4ReasoningBackend", Rejected)
    prevent_generic_loaders(pro_module, monkeypatch)
    engine, _ = engine_for(pro_module, loaded=False)
    result = engine.load_model("eagle4_server", model_info=selected_info())
    assert result["status"] == "error", result
    assert "EAGLE_HARNESS" in result.get("error", "")
    assert not engine.is_model_loaded


def test_ordinary_gguf_selection_never_initializes_eagle_and_preserves_old_options(pro_module, monkeypatch):
    import core.engines.eagle4_engine as adapter
    create = Mock(side_effect=AssertionError("Local selection must not contact EAGLE"))
    monkeypatch.setattr(adapter, "Eagle4ReasoningBackend", create)
    monkeypatch.setattr(pro_module, "resolve_gguf_artifacts", lambda path, info: (path, None))

    class LegacyBackend(FixtureBackend):
        runtime = "gguf"
        is_gguf_available = True

    monkeypatch.setattr(pro_module, "GGUFReasoningBackend", LegacyBackend)
    engine, _ = engine_for(pro_module, loaded=False)
    engine.lora_adapter_path = None
    engine.lossless_speed_options.update({"enabled": False, "speculative_mode": "dflash2",
                                          "max_draft_tokens": 5, "draft_model_path": "old-head.gguf"})
    before = copy.deepcopy(engine.lossless_speed_options)
    result = engine.load_model("Unrelated local fixture", model_path="old.gguf",
                               model_info={"backend_family": "gguf"})
    assert result["status"] == "loaded", result
    assert result["backend"] == "gguf" and engine.active_backend == "gguf"
    assert engine.lossless_speed_options == before
    create.assert_not_called()


def test_return_to_local_model_detaches_eagle_without_altering_legacy_settings(pro_module, monkeypatch):
    import core.engines.eagle4_engine as adapter
    monkeypatch.setattr(adapter, "Eagle4ReasoningBackend", FixtureBackend)
    engine, _ = engine_for(pro_module, loaded=False)
    engine.lora_adapter_path = None
    before = copy.deepcopy(engine.lossless_speed_options)
    assert engine.load_model("eagle4_server", model_info=selected_info())["status"] == "loaded"
    owner = engine.controller_backend
    owner.unload_model = Mock(wraps=owner.unload_model)
    monkeypatch.setattr(pro_module, "resolve_gguf_artifacts", lambda path, info: (path, None))

    class LegacyBackend(FixtureBackend):
        runtime = "gguf"
        is_gguf_available = True

    monkeypatch.setattr(pro_module, "GGUFReasoningBackend", LegacyBackend)
    result = engine.load_model("Local fixture", model_path="local.gguf", model_info={"backend_family": "gguf"})
    assert result["status"] == "loaded", result
    assert engine.active_backend == "gguf" and engine.controller_backend is None
    assert not owner.is_loaded
    owner.unload_model.assert_called_once()
    assert engine.lossless_speed_options == before


@pytest.mark.parametrize("outcome", ["empty", "failed", "cancelled"])
def test_eagle_stream_never_retries_as_solve_or_another_backend(pro_module, monkeypatch, outcome):
    import core.engines.eagle4_engine as adapter
    monkeypatch.setattr(adapter, "Eagle4ReasoningBackend", FixtureBackend)
    engine, _ = engine_for(pro_module, loaded=False)
    assert engine.load_model("eagle4_server", model_info=selected_info())["status"] == "loaded"
    backend = engine.controller_backend
    calls, closed = [], []
    event = threading.Event()

    def stream(*args, **kwargs):
        calls.append((args, kwargs))
        try:
            if outcome == "failed":
                backend.last_generation = {"status": "error"}
                raise RuntimeError("Synthetic disconnected transport")
            if outcome == "cancelled":
                event.set()
                backend._cancelled.set()
            backend.last_generation = {"status": outcome if outcome != "empty" else "completed", "usage": {}}
            return
            yield
        finally:
            closed.append(True)

    backend.stream_generate_tokens = stream
    engine.solve = Mock(side_effect=AssertionError("Server failure must not restart via solve"))
    if outcome == "failed":
        with pytest.raises(RuntimeError, match="Synthetic disconnected"):
            list(engine.stream_solve("test-fixture", cancel_event=event))
    else:
        assert list(engine.stream_solve("test-fixture", cancel_event=event)) == []
    assert len(calls) == 1 and closed == [True]
    engine.solve.assert_not_called()
    engine._generate_fallback_branches.assert_not_called()


def test_eagle_does_not_change_legacy_speed_mode_names_or_defaults():
    from core.gui_lossless_speedups import _MODES
    assert _MODES[:5] == ("none", "auto", "lookup", "mtp", "dflash2")
    assert DEFAULT_OPTIONS["speculative_mode"] == "auto"
    assert DEFAULT_OPTIONS["persistent_cache"] is False
    assert DEFAULT_OPTIONS["metal_warmup"] is False
    assert DEFAULT_OPTIONS["native_branch_count"] == 1


def test_rejected_server_keeps_previous_local_owner_and_selection(pro_module, monkeypatch):
    import core.engines.eagle4_engine as adapter

    class Rejected(FixtureBackend):
        def load_model(self, **kwargs):
            self.last_error = "The endpoint is not EAGLE-4."
            return False

    monkeypatch.setattr(adapter, "Eagle4ReasoningBackend", Rejected)
    engine, owner = engine_for(pro_module, loaded=True)
    old_name, old_path, old_backend = engine.active_model_name, engine.active_model_path, engine.active_backend
    owner.unload_model = Mock(side_effect=AssertionError("Rejected connection must retain previous model"))
    result = engine.load_model("eagle4_server", model_info=selected_info())
    assert result["status"] == "error"
    assert engine.gguf_backend is owner and owner.model is not None
    assert (engine.active_model_name, engine.active_model_path, engine.active_backend) == (old_name, old_path, old_backend)
    owner.unload_model.assert_not_called()


@pytest.mark.parametrize("when", ["before", "during"])
def test_cancelled_connection_does_not_replace_local_owner(pro_module, monkeypatch, when):
    import core.engines.eagle4_engine as adapter
    engine, owner = engine_for(pro_module, loaded=True)
    event = threading.Event()
    created = []
    engine._model_load_cancelled = event.is_set
    if when == "before":
        event.set()

    class Backend(FixtureBackend):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            created.append(self)

        def load_model(self, **kwargs):
            result = super().load_model(**kwargs)
            event.set()
            return result

    monkeypatch.setattr(adapter, "Eagle4ReasoningBackend", Backend)
    owner.unload_model = Mock(side_effect=AssertionError("Cancelled connection must retain previous model"))
    result = engine.load_model("eagle4_server", model_info=selected_info())
    assert result["status"] == "cancelled", result
    assert engine.gguf_backend is owner and owner.model is not None
    owner.unload_model.assert_not_called()
    if when == "before":
        assert created == []
    else:
        assert len(created) == 1 and not created[0].is_loaded


def test_server_template_receives_complete_history_and_excludes_ui_only_fields(pro_module, monkeypatch):
    import core.engines.eagle4_engine as adapter
    monkeypatch.setattr(adapter, "Eagle4ReasoningBackend", FixtureBackend)
    engine, _ = engine_for(pro_module, loaded=False)
    assert engine.load_model("eagle4_server", model_info=selected_info())["status"] == "loaded"
    history = [{"role": "system", "content": "  Keep spacing.\n"},
               {"role": "assistant", "content": "answer", "display_thoughts": [{"text": "display-only"}]},
               {"role": "user", "content": ""}]
    before = copy.deepcopy(history)
    packed = engine._format_prompt_with_history("continue ", history)
    assert packed == "exact-fixture-template"
    assert engine.controller_backend.prepared_messages == [
        {"role": "system", "content": "  Keep spacing.\n"},
        {"role": "assistant", "content": "answer"},
        {"role": "user", "content": ""},
        {"role": "user", "content": "continue "}]
    assert history == before


def test_server_template_failure_is_not_silently_replaced_with_chatml(pro_module, monkeypatch):
    import core.engines.eagle4_engine as adapter
    monkeypatch.setattr(adapter, "Eagle4ReasoningBackend", FixtureBackend)
    engine, _ = engine_for(pro_module, loaded=False)
    assert engine.load_model("eagle4_server", model_info=selected_info())["status"] == "loaded"
    engine.controller_backend.prepare_chat_prompt = Mock(side_effect=RuntimeError("Template unavailable"))
    engine.controller_backend.stream_generate_tokens = Mock(side_effect=AssertionError("Cannot send guessed template"))
    with pytest.raises(RuntimeError, match="Template unavailable"):
        list(engine.stream_solve("hello"))
    engine.controller_backend.stream_generate_tokens.assert_not_called()


@pytest.fixture
def synthetic_sglang():
    """An in-process HTTP protocol fixture, never an inference server."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import json
    state = {"algorithm": "EAGLE_HARNESS", "target": "Qwen/Qwen3.8-27B"}
    requests = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args):
            pass

        def reply(self, value, content_type="application/json"):
            body = value if isinstance(value, bytes) else json.dumps(value).encode()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            requests.append((self.path, None))
            if self.path == "/server_info":
                self.reply({"speculative_algorithm": state["algorithm"],
                            "model_path": state["target"],
                            "speculative_draft_model_path": "EAGLE-Corp/Qwen3.8-27B-EAGLE4"})
            elif self.path == "/model_info":
                self.reply({"model_path": state["target"], "is_generation": True})
            else:
                self.reply({"object": "list", "data": [{"id": "EAGLE-4"}]})

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, payload))
            if self.path == "/tokenize":
                self.reply({"tokens": [11, 22], "count": 2, "max_model_len": 8192})
            elif self.path == "/detokenize":
                self.reply({"text": "fixture-only-template"})
            elif self.path == "/v1/completions":
                event = {"id": "fixture-completion", "created": 0, "object": "text_completion",
                         "model": state["target"], "choices": [
                    {"index": 0, "text": "synthetic HTTP fixture", "finish_reason": "stop"}],
                         "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}}
                self.reply(("data: " + json.dumps(event) + "\n\ndata: [DONE]\n\n").encode(),
                           "text/event-stream")
            else:
                self.reply({"error": "Unexpected synthetic request"})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    from core.eagle4_config import Eagle4Config
    selected = Eagle4Config(f"http://127.0.0.1:{server.server_port}", "Qwen/Qwen3.8-27B",
                           "EAGLE-Corp/Qwen3.8-27B-EAGLE4")
    try:
        yield selected, requests, state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(2)


def test_actual_app_adapter_rejects_generic_endpoint_without_generation(pro_module, synthetic_sglang):
    selected, requests, state = synthetic_sglang
    state["algorithm"] = None  # /v1/models still advertises an EAGLE-4 display name.
    engine, owner = engine_for(pro_module, loaded=True)
    owner.unload_model = Mock(side_effect=AssertionError("Rejected endpoint must leave local selection intact"))
    result = engine.load_model("eagle4_server", model_info={"eagle4_server": True, "eagle4_config": selected})
    assert result["status"] == "error" and "EAGLE_HARNESS" in result["error"]
    assert requests == [("/server_info", None)]
    assert engine.gguf_backend is owner
    owner.unload_model.assert_not_called()


def test_actual_app_adapter_streams_exact_template_ids_with_selected_context(pro_module, synthetic_sglang):
    selected, requests, _state = synthetic_sglang
    engine, _ = engine_for(pro_module, loaded=False)
    engine.settings.max_new_tokens = 0
    engine._context_budget_tokens = 4096
    assert requests == []
    result = engine.load_model("eagle4_server", model_info={"eagle4_server": True, "eagle4_config": selected})
    assert result["status"] == "loaded", result
    assert "/v1/completions" not in [path for path, _ in requests]
    history = [{"role": "system", "content": "  fixture policy\\n"},
               {"role": "assistant", "content": "earlier fixture"}]
    text = "".join(engine.stream_solve("continue fixture", history=history))
    assert text == "synthetic HTTP fixture"
    posts = [(path, data) for path, data in requests if data is not None]
    formatted = [data for path, data in posts if path == "/tokenize" and "messages" in data][-1]
    assert formatted["messages"] == history + [{"role": "user", "content": "continue fixture"}]
    sent = [data for path, data in posts if path == "/v1/completions"]
    assert len(sent) == 1
    assert sent[0]["prompt"] == [11, 22]
    assert sent[0]["max_tokens"] == 4094
    assert sent[0]["model"] == "Qwen/Qwen3.8-27B"
    assert engine.controller_backend.last_generation["usage"] == {
        "prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}


def test_changed_server_is_rejected_before_private_history_or_generation(pro_module, synthetic_sglang):
    selected, requests, state = synthetic_sglang
    engine, _ = engine_for(pro_module, loaded=False)
    assert engine.load_model("eagle4_server", model_info={"eagle4_server": True, "eagle4_config": selected})["status"] == "loaded"
    requests.clear()
    state["target"] = "different/target-after-hot-swap"
    with pytest.raises(RuntimeError, match="target model does not match"):
        list(engine.stream_solve("private synthetic fixture"))
    assert all(payload is None for _path, payload in requests)
    assert not any(path == "/v1/completions" for path, _ in requests)


from tests.unit.test_strata_gui import app as gui_app


def test_desktop_connect_and_disconnect_use_saved_explicit_selection(pro_module, gui_app, synthetic_sglang, tmp_path, monkeypatch):
    from config.eagle4_preset import EAGLE4_MODEL_ID, eagle4_preset
    from core.eagle4_config import save_eagle4_preferences
    selected, requests, _state = synthetic_sglang
    app = gui_app
    app.engine, _ = engine_for(pro_module, loaded=False)
    app.active_tab_id = EAGLE4_MODEL_ID
    app.models_config[EAGLE4_MODEL_ID] = eagle4_preset()
    app.chat_history[EAGLE4_MODEL_ID] = []
    app.is_model_loaded = False
    app._update_telemetry = Mock()
    path = tmp_path / "app_preferences.json"
    save_eagle4_preferences(path, selected)
    monkeypatch.setitem(type(app)._on_toggle_load_unload.__globals__, "APP_PREFS_FILE", str(path))
    assert requests == []
    app._on_toggle_load_unload()
    assert app.is_model_loaded
    assert app.engine.controller_backend.runtime == "eagle4"
    assert app.engine.controller_backend.config == selected
    assert "Connected" in app.lbl_model_status.cget("text")
    assert not any(p == "/v1/completions" for p, _ in requests)
    assert not app._loaded_text_can_train
    app._on_download_hf_model.assert_not_called()
    requests.clear()
    app._on_toggle_load_unload()
    assert app.engine.controller_backend is None
    assert not app.is_model_loaded
    assert requests == []  # Detaches the client; never shuts down the external server.
