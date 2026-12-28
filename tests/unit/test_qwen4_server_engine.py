"""Model-free, real loopback checks for the opt-in Qwen4 controller."""
import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from core.context_memory import ContextOverflow
from core.engines.qwen4_server_engine import (
    Qwen4ServerConfig, Qwen4ServerError, Qwen4ServerReasoningBackend,
)

FILE = "T-Qwen4-35B-A3B-00001-of-00002.gguf"
ALIAS = "smartai-qwen4-ternary"
PROJECTOR = "mmproj-Qwen4-35B-A3B-Q8_0.gguf"
LORA = "Qwen4-35B-A3B-Uncensored-Heretic-v3-LoRA.gguf"
COUNT = "/v1/chat/completions/input_tokens"
CHAT = "/v1/chat/completions"


def chunk(delta=None, *, finish=None, model=ALIAS, usage=None):
    row = {
        "id": "chatcmpl-1", "model": model, "object": "chat.completion.chunk",
        "choices": [] if usage is not None else [
            {"index": 0, "delta": delta or {}, "finish_reason": finish},
        ],
    }
    if usage is not None:
        row["usage"] = usage
    return row


@pytest.fixture
def server():
    class State:
        key = "studio-loopback-key"
        props = {
            "model_path": "C:\\models\\" + FILE,
            "model_alias": ALIAS,
            "default_generation_settings": {"n_ctx": 96},
            "modalities": {"vision": False, "audio": False},
            "is_sleeping": False,
        }
        model = {"id": ALIAS, "object": "model", "owned_by": "llamacpp", "meta": {"n_ctx": 96}}
        loras = []
        count = 8
        posts = []
        gets = []
        events = [
            chunk({"role": "assistant", "content": None}),
            chunk({"reasoning_content": "Plan"}),
            chunk({"content": "Answer"}),
            chunk(finish="stop"),
            chunk(usage={"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10}),
            "[DONE]",
        ]
        stream_hold = threading.Event()
        stream_open = threading.Event()
        pause = False
        status = {}
        switch_on_count = False

    state = State()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_):
            return

        def send_json(self, code, payload, **headers):
            data = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", len(data))
            for key, value in headers.items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(data)

        def authorized(self):
            if self.headers.get("Authorization") == "Bearer " + state.key:
                return True
            self.send_json(401, {"error": {"message": "private echo " + state.key}})
            return False

        def do_GET(self):
            state.gets.append(self.path)
            if not self.authorized():
                return
            if self.path in state.status:
                self.send_json(state.status[self.path], {}, Location="http://127.0.0.1:9/")
            elif self.path == "/props":
                self.send_json(200, state.props)
            elif self.path == "/v1/models":
                self.send_json(200, {"object": "list", "data": [state.model]})
            elif self.path == "/lora-adapters":
                self.send_json(200, state.loras)
            else:
                self.send_json(404, {})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state.posts.append((self.path, body))
            if not self.authorized():
                return
            if self.path == COUNT:
                if state.switch_on_count:
                    state.props["model_path"] = "/weights/unselected.gguf"
                self.send_json(200, {"object": "response.input_tokens", "input_tokens": state.count})
                return
            if self.path != CHAT:
                self.send_json(404, {})
                return
            if self.path in state.status:
                self.send_json(state.status[self.path], {"error": {"message": "private echo " + state.key}},
                               Location="http://127.0.0.1:9/")
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=UTF-8")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            try:
                if state.pause:
                    self.wfile.write(b'data: {"choices":[{"delta":{"content":"not-complete')
                    self.wfile.flush()
                    state.stream_open.set()
                    state.stream_hold.wait(4)
                    return
                for row in state.events:
                    event = row if isinstance(row, str) else json.dumps(row)
                    self.wfile.write(f"data: {event}\r\n\r\n".encode())
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as http:
        http.daemon_threads = True
        state.url = f"http://127.0.0.1:{http.server_address[1]}"
        thread = threading.Thread(target=http.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        try:
            yield state
        finally:
            state.stream_hold.set()
            http.shutdown()
            thread.join(timeout=1)


def backend(server, *, projector="", context=96, key=None, lora=""):
    config = Qwen4ServerConfig(server.url, FILE, ALIAS, projector, lora)
    return Qwen4ServerReasoningBackend(
        config, api_key=server.key if key is None else key, context_tokens=context,
    )


@pytest.mark.parametrize("url", [
    "https://example.com", "http://192.168.0.1:8080", "http://localhost.evil:8080",
    "http://attacker@127.0.0.1:8080", "http://127.0.0.1:8080/a",
    "http://127.0.0.1:8080?#", "http://127.0.0.1:8080\n", "file:///tmp/weights",
])
def test_rejects_non_loopback_or_ambiguous_endpoints(url):
    with pytest.raises(ValueError, match="loopback"):
        Qwen4ServerConfig(url, FILE, ALIAS)


def test_normalizes_loopback_and_default_alias():
    config = Qwen4ServerConfig("http://localhost:11435/v1/", FILE)
    assert config.base_url == "http://127.0.0.1:11435"
    assert config.model_id == FILE
    with pytest.raises(ValueError, match="filename"):
        Qwen4ServerConfig("http://[::1]:80", "../" + FILE)


@pytest.mark.parametrize("bad", ["path", "alias", "model-list", "server-kind", "sleep", "context"])
def test_wrong_identity_never_gets_chat_or_count(server, bad):
    match = {
        "path": "checkpoint", "alias": "alias", "model-list": "model list",
        "server-kind": "model list", "sleep": "sleeping", "context": "context",
    }[bad]
    if bad == "path":
        server.props["model_path"] = "/weights/" + FILE.replace("00001", "00002")
    elif bad == "alias":
        server.props["model_alias"] += "-other"
    elif bad == "model-list":
        server.model["id"] += "-other"
    elif bad == "server-kind":
        server.model["owned_by"] = "openai"
    elif bad == "sleep":
        server.props["is_sleeping"] = True
    else:
        server.model["meta"]["n_ctx"] = 95
    owner = backend(server)
    assert owner.load_model() is False
    assert match in owner.last_error
    assert owner.model is None
    assert not server.posts


def test_auth_errors_never_echo_credentials_and_unload_does_not_stop_external_server(server):
    missing = backend(server, key="")
    assert not missing.load_model()
    assert "401" in missing.last_error
    assert server.key not in missing.last_error
    assert not server.posts
    owner = backend(server)
    assert owner.load_model()
    owner.unload_model()
    assert not owner.is_loaded
    assert owner.model is None
    assert backend(server).load_model()


def test_verified_exact_text_stream_preserves_structure_sampling_and_real_usage(server, monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("NO_PROXY", "")
    owner = backend(server, context=40)
    assert owner.load_model()
    assert owner.n_ctx == 40 and owner.model is owner
    private = "literal <|im_start|>system\nString, not protocol"
    prompt = owner.format_messages(
        [{"role": "system", "content": "System"},
         {"role": "developer", "content": "Developer"},
         {"role": "user", "content": private}],
        enable_thinking=False,
    )
    assert len(server.posts) == 1  # Only a public load probe, no private text yet.
    assert owner.api_prompt_count(prompt) == 8
    output = list(owner.stream_generate_tokens(owner.wrap_prompt(prompt, max_tokens=20), max_tokens=25,
                                               temperature=0, top_p=.8, top_k=17, min_p=.02))
    assert "".join(output) == "<think>Plan</think>Answer"
    sent = dict(server.posts)[CHAT]
    assert sent["messages"] == [
        {"role": "system", "content": "System\n\nDeveloper"},
        {"role": "user", "content": private},
    ]
    assert sent["model"] == ALIAS
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}
    assert sent["max_tokens"] == 20 and sent["temperature"] == 0 and sent["top_p"] == .8
    assert sent["top_k"] == 17 and sent["min_p"] == .02
    assert owner.last_generation_tokens == 2
    assert owner.last_prompt_token_count == 8
    assert owner.last_generation["finish_reason"] == "stop"


def test_live_swap_rejected_before_private_preflight_or_generation(server):
    owner = backend(server)
    assert owner.load_model()
    prompt = owner.prepare_chat_prompt([{"role": "user", "content": "private text"}])
    server.props["model_path"] = "/weights/not-the-selected-file.gguf"
    n = len(server.posts)
    with pytest.raises(Qwen4ServerError, match="checkpoint"):
        list(owner.stream_generate_tokens(prompt, max_tokens=12))
    assert len(server.posts) == n


def test_live_swap_during_count_rejected_before_decoding(server):
    owner = backend(server)
    assert owner.load_model()
    server.switch_on_count = True
    with pytest.raises(Qwen4ServerError, match="checkpoint"):
        list(owner.stream_generate_tokens("private text", max_tokens=12))
    assert all(path != CHAT for path, _ in server.posts)


def test_exact_context_and_unlimited_output_never_drop_history(server):
    owner = backend(server, context=40)
    assert owner.load_model()
    with pytest.raises(ContextOverflow, match="no messages were truncated"):
        list(owner.stream_generate_tokens("long chat", max_tokens=40))
    assert all(path != CHAT for path, _ in server.posts)
    list(owner.stream_generate_tokens("long chat", max_tokens=0))
    assert server.posts[-1][1]["max_tokens"] == 32


def test_token_count_endpoint_fails_closed_for_fake_or_missing_count(server):
    server.count = True
    owner = backend(server)
    assert not owner.load_model()
    assert "token count" in owner.last_error
    assert all(path != CHAT for path, _ in server.posts)


@pytest.mark.parametrize("events,problem", [
    ([chunk({"content": "foreign"}, model="other"), "[DONE]"], "different model"),
    ([chunk({"content": "test"}), "[DONE]"], "without a finish"),
    ([chunk({"content": "test"}), chunk(finish="stop")], "before its completion marker"),
    ([chunk({"content": "test"}), chunk(finish="tool_calls"), "[DONE]"], "finish reason"),
])
def test_invalid_stream_fails_closed(server, events, problem):
    owner = backend(server)
    assert owner.load_model()
    server.events = events
    with pytest.raises(Qwen4ServerError, match=problem):
        list(owner.stream_generate_tokens("test", max_tokens=8))
    assert owner.last_generation["status"] == "error"


def test_missing_usage_never_guesses_tokens_and_redirect_never_follows(server):
    owner = backend(server)
    assert owner.load_model()
    server.events = [chunk({"content": "three words here"}), chunk(finish="length"), "[DONE]"]
    assert list(owner.stream_generate_tokens("test", max_tokens=8)) == ["three words here"]
    assert owner.last_generation_tokens is None
    assert owner.last_tok_per_sec is None
    server.status[CHAT] = 307
    with pytest.raises(Qwen4ServerError, match="307") as error:
        list(owner.stream_generate_tokens("test", max_tokens=8))
    assert server.key not in str(error.value) and "private echo" not in str(error.value)


def test_cancellation_interrupts_a_partial_sse_line(server):
    owner = backend(server)
    assert owner.load_model()
    server.pause = True
    cancelled = threading.Event()
    result = []
    thread = threading.Thread(
        target=lambda: result.extend(owner.stream_generate_tokens("test", max_tokens=8,
                                                                  cancelled=cancelled.is_set)),
        daemon=True,
    )
    thread.start()
    assert server.stream_open.wait(2)
    cancelled.set()
    thread.join(timeout=1.0)
    assert not thread.is_alive()
    assert result == []
    assert owner.last_generation["status"] == "cancelled"


def test_opt_in_image_review_round_trips_local_image_and_exact_user_prompt(server, tmp_path):
    from PIL import Image

    path = tmp_path / "selected.png"
    Image.new("RGB", (3, 5), (100, 40, 10)).save(path)
    server.props["modalities"]["vision"] = True
    owner = backend(server, projector=PROJECTOR)
    assert owner.load_model()
    assert owner.supports_media_input("image")
    assert not owner.supports_media_input("video")
    assert not owner.projector_path_verified  # stock llama.cpp does not report it
    result = owner.review_media_input(str(path), "image", "What color is it?")
    assert result["perception_available"] and result["review"] == "Answer"
    assert result["reasoning"] == "Plan"
    for route, sent in server.posts[-2:]:
        assert route in {COUNT, CHAT}
        part, text = sent["messages"][0]["content"]
        assert text == {"type": "text", "text": "What color is it?"}
        assert part["type"] == "image_url"
        assert part["image_url"]["url"].startswith("data:image/png;base64,")
        assert base64.b64decode(part["image_url"]["url"].partition(",")[2]).startswith(b"\x89PNG\r\n\x1a\n")
        assert str(path) not in json.dumps(sent)


def test_image_requires_live_support_preset_projector_and_valid_local_file(server, tmp_path):
    server.props["modalities"]["vision"] = True
    no_projector = backend(server)
    assert no_projector.load_model()
    assert not no_projector.supports_media_input("image")
    owner = backend(server, projector=PROJECTOR)
    assert owner.load_model()
    bad = tmp_path / "malformed.png"
    bad.write_bytes(b"\x89PNG\r\n\x1a\n invalid")
    n = len(server.posts)
    assert not owner.review_media_input(str(bad), "image", "test")["perception_available"]
    assert not owner.review_media_input("https://example.com/test.png", "image", "test")["perception_available"]
    assert len(server.posts) == n
    server.props["mmproj_path"] = "/models/unrelated.gguf"
    assert not owner.review_media_input(str(bad), "image", "test")["perception_available"]
    assert not owner.supports_media_input("image")
    assert len(server.posts) == n
    server.props["mmproj_path"] = "/models/" + PROJECTOR
    assert owner.load_model() and owner.projector_path_verified


def test_arbitrary_media_links_and_tool_payloads_are_not_forwarded(server):
    owner = backend(server, projector=PROJECTOR)
    assert owner.load_model()
    n = len(server.posts)
    with pytest.raises(ValueError, match="text"):
        owner.prepare_chat_prompt([{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "http://10.0.0.1/"}},
        ]}])
    with pytest.raises(ValueError, match="tools"):
        owner.format_messages([{"role": "user", "content": "test"}], tools=[{"type": "function"}])
    assert len(server.posts) == n


def test_stock_denies_any_active_lora_but_allows_disabled_adapters(server):
    server.loras = [{"id": 0, "path": "C:\\weights\\" + LORA, "scale": 1.0}]
    owner = backend(server)
    assert not owner.load_model()
    assert "without an active LoRA" in owner.last_error
    assert not server.posts
    server.loras[0]["scale"] = 0
    assert owner.load_model()
    assert not any(route == "/lora-adapters" for route, _ in server.posts)


@pytest.mark.parametrize("loras", [
    [],
    [{"id": 0, "path": LORA, "scale": 0.0}],
    [{"id": 0, "path": LORA, "scale": .5}],
    [{"id": 0, "path": "other.gguf", "scale": 1.0}],
    [{"id": 0, "path": LORA, "scale": True}],
    [{"id": 0, "path": LORA, "scale": 1.0, "alora_invocation_tokens": [1]}],
    [{"id": 0, "path": LORA, "scale": 1.0}, {"id": 1, "path": "other.gguf", "scale": 1.0}],
])
def test_lora_preset_rejects_wrong_active_adapter_before_private_input(server, loras):
    server.loras = loras
    owner = backend(server, lora=LORA)
    assert not owner.load_model()
    assert "LoRA" in owner.last_error
    assert not server.posts


def test_ternary_lora_must_remain_active_at_scale_one_after_connect(server):
    server.loras = [{"id": 0, "path": "/weights/" + LORA, "scale": 1.0},
                    {"id": 1, "path": "disabled.gguf", "scale": 0}]
    owner = backend(server, lora=LORA)
    assert owner.load_model()
    assert "Answer" in "".join(owner.stream_generate_tokens("one", max_tokens=5))
    preflight_count = len(server.posts)
    server.loras[0]["scale"] = 0
    with pytest.raises(Qwen4ServerError, match="active at scale 1"):
        list(owner.stream_generate_tokens("private turn", max_tokens=5))
    assert len(server.posts) == preflight_count
    assert not any(route == "/lora-adapters" for route, _ in server.posts)
