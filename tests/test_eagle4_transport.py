"""Protocol tests only: no downloaded model or fabricated performance result."""
import json
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from core.eagle4_config import Eagle4Config
from core.engines.eagle4_engine import Eagle4Prompt, Eagle4ReasoningBackend


@contextmanager
def server(*, mode="normal", algorithm="EAGLE_HARNESS"):
    calls = []
    release = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_):
            pass

        def send_json(self, body, status=200):
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            calls.append((self.path, None, self.headers.get("Authorization")))
            if self.path in {"/server_info", "/get_server_info"}:
                self.send_json({"model_path": "Qwen/Qwen3.8-27B", "speculative_algorithm": algorithm,
                                "speculative_draft_model_path": "EAGLE-Corp/Qwen3.8-27B-EAGLE4"})
            elif self.path in {"/model_info", "/get_model_info"}:
                self.send_json({"model_path": "Qwen/Qwen3.8-27B", "served_model_name": "studio-test",
                                "is_generation": True})
            else:
                self.send_json({}, 404)

        def do_POST(self):
            value = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, value, self.headers.get("Authorization")))
            if self.path == "/tokenize":
                if mode == "bad_tokenizer":
                    self.send_json({"tokens": [True]})
                else:
                    self.send_json({"tokens": [1, 2, 3], "count": 3, "max_model_len": 1000})
            elif self.path == "/detokenize":
                self.send_json({"text": "<server-template>"})
            elif self.path == "/v1/completions":
                if mode == "redirect":
                    self.send_response(307)
                    self.send_header("Location", "http://example.invalid/stolen")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                if mode == "stall":
                    self.wfile.write(b'data: {"choices":')
                    self.wfile.flush()
                    release.wait(4)
                    self.close_connection = True
                    return
                events = [
                    {"choices": [{"index": 0, "text": "hello ", "finish_reason": None}]},
                    {"choices": [{"index": 0, "text": "world", "finish_reason": "stop"}]},
                ]
                if mode != "no_usage":
                    events.append({"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}})
                for event in events:
                    event.update(model="studio-test", object="text_completion")
                    self.wfile.write(("data: " + json.dumps(event) + "\n\n").encode())
                if mode != "truncated":
                    self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                self.close_connection = True
            else:
                self.send_json({}, 404)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_port}", calls, release
    finally:
        release.set()
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=2)


def backend(url, **kwargs):
    return Eagle4ReasoningBackend(Eagle4Config(url, "Qwen/Qwen3.8-27B", "EAGLE-Corp/Qwen3.8-27B-EAGLE4"),
                                 api_key="test-secret", n_ctx=500, **kwargs)


def test_import_and_construction_do_not_contact_server():
    engine = backend("http://127.0.0.1:1")
    assert not engine.is_loaded
    assert not engine.supports_entropy
    assert not engine.supports_learning_modes


def test_load_refuses_generic_server_without_generation():
    with server(algorithm="EAGLE3") as (url, calls, _):
        engine = backend(url)
        assert engine.load_model() is False
        assert not engine.is_loaded
        assert not any(path == "/v1/completions" for path, _, _ in calls)


def test_native_server_template_preserves_exact_ids_and_auth():
    with server() as (url, calls, _):
        engine = backend(url)
        assert engine.load_model()
        messages = [{"role": "user", "content": "keep exactly"}]
        prompt = engine.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        assert isinstance(prompt, Eagle4Prompt)
        prompt = engine.wrap_prompt(prompt, max_tokens=8, api_request=True)
        assert engine.api_prompt_count(prompt) == 3
        assert "".join(engine.stream_generate_tokens(prompt, max_tokens=8, temperature=0, top_p=.9, seed=42)) == "hello world"
        submitted = next(data for path, data, _ in calls if path == "/v1/completions")
        assert submitted["prompt"] == [1, 2, 3]
        assert submitted["model"] == "studio-test"
        assert submitted["temperature"] == 0
        assert submitted["top_p"] == .9
        assert submitted["seed"] == 42
        assert all(auth == "Bearer test-secret" for _, _, auth in calls)
        assert engine.last_generation["usage"]["completion_tokens"] == 2
        assert engine.last_generation_tokens == 2


def test_unsupported_sampling_and_context_overflow_do_not_generate():
    with server() as (url, calls, _):
        engine = backend(url)
        assert engine.load_model()
        with pytest.raises(ValueError, match="sampling"):
            list(engine.stream_generate_tokens("x", max_tokens=4, samplers=["magic"]))
        with pytest.raises(ValueError, match="context"):
            list(engine.stream_generate_tokens("x", max_tokens=501))
        assert not any(path == "/v1/completions" for path, _, _ in calls)


def test_cancellation_interrupts_partial_sse_line_and_releases_lock():
    with server(mode="stall") as (url, calls, release):
        engine = backend(url, timeout=3)
        assert engine.load_model()
        event = threading.Event()
        errors = []
        def generate():
            try:
                list(engine.stream_generate_tokens("x", max_tokens=4, cancelled=event.is_set))
            except Exception as e:
                errors.append(e)
        thread = threading.Thread(target=generate)
        thread.start()
        deadline = time.monotonic() + 2
        while not any(path == "/v1/completions" for path, _, _ in calls) and time.monotonic() < deadline:
            time.sleep(.01)
        event.set()
        thread.join(timeout=.8)
        assert not thread.is_alive()
        assert not errors
        assert engine.last_generation["status"] == "cancelled"
        release.set()
        engine.unload_model()
        assert not engine.is_loaded and engine.model is None


def test_redirect_is_not_followed_or_exposed_as_success():
    with server(mode="redirect") as (url, _, _):
        engine = backend(url)
        assert engine.load_model()
        with pytest.raises(RuntimeError, match="307"):
            list(engine.stream_generate_tokens("x", max_tokens=4))
        assert engine.last_generation["status"] == "failed"


def test_text_chunks_do_not_become_token_counts():
    with server(mode="no_usage") as (url, _, _):
        engine = backend(url)
        assert engine.load_model()
        assert "".join(engine.stream_generate_tokens("x", max_tokens=4)) == "hello world"
        assert engine.last_generation["usage"] is None
        assert engine.last_generation_tokens is None
        assert engine.last_tok_per_sec is None


def test_missing_done_marker_is_not_a_complete_answer():
    with server(mode="truncated") as (url, _, _):
        engine = backend(url)
        assert engine.load_model()
        with pytest.raises(RuntimeError, match="completion marker"):
            list(engine.stream_generate_tokens("x", max_tokens=4))
        assert engine.last_generation["status"] == "failed"


def test_malformed_tokenizer_ids_rejected_during_load():
    with server(mode="bad_tokenizer") as (url, calls, _):
        engine = backend(url)
        assert not engine.load_model()
        assert not any(path == "/v1/completions" for path, _, _ in calls)


def test_unlimited_output_uses_remaining_exact_context():
    with server() as (url, calls, _):
        engine = backend(url)
        assert engine.load_model()
        prompt = engine.prepare_chat_prompt([{"role": "user", "content": "x"}])
        list(engine.stream_generate_tokens(prompt, max_tokens=0))
        submitted = next(data for path, data, _ in calls if path == "/v1/completions")
        assert submitted["max_tokens"] == 497


def test_pre_cancel_sends_no_generation_request_and_no_fake_usage():
    with server() as (url, calls, _):
        engine = backend(url)
        assert engine.load_model()
        assert list(engine.stream_generate_tokens("x", max_tokens=4, cancelled=lambda: True)) == []
        assert not any(path == "/v1/completions" for path, _, _ in calls)
        assert engine.last_generation == {"status": "cancelled", "usage": None}


def test_prompt_identity_cannot_cross_target_servers():
    with server() as (url, _, _):
        engine = backend(url)
        assert engine.load_model()
        wrong = Eagle4Prompt("x", [1, 2, 3], ("http://127.0.0.1:1", "other", "other"))
        with pytest.raises(ValueError, match="another server"):
            list(engine.stream_generate_tokens(wrong, max_tokens=4))


def test_qwen_systems_merged_tool_arguments_preserved_without_mutation():
    with server() as (url, calls, _):
        engine = backend(url)
        assert engine.load_model()
        messages = [{"role": "system", "content": "first"}, {"role": "user", "content": "question"},
                    {"role": "developer", "content": "second"},
                    {"role": "assistant", "content": None, "tool_calls": [{"type": "function", "id": "id1",
                         "function": {"name": "example", "arguments": '{"x": 3}'}}]},
                    {"role": "tool", "content": "result", "tool_call_id": "id1"}]
        engine.prepare_chat_prompt(messages)
        submitted = [data for path, data, _ in calls if path == "/tokenize"][-1]["messages"]
        assert submitted[0] == {"role": "system", "content": "first\n\nsecond"}
        assert submitted[-2]["tool_calls"][0]["function"]["arguments"] == {"x": 3}
        assert messages[-2]["tool_calls"][0]["function"]["arguments"] == '{"x": 3}'


@pytest.mark.parametrize("messages", [[], [{"role": "unknown", "content": "x"}],
    [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.invalid/x"}}]}],
    [{"role": "user", "content": "x"}, {"role": "assistant", "content": "prefill"}]])
def test_invalid_or_unsupported_history_does_not_reach_tokenizer(messages):
    with server() as (url, calls, _):
        engine = backend(url)
        assert engine.load_model()
        before = len([p for p, _, _ in calls if p == "/tokenize"])
        with pytest.raises(ValueError):
            engine.prepare_chat_prompt(messages)
        assert len([p for p, _, _ in calls if p == "/tokenize"]) == before


def test_verified_serving_limit_can_be_lower_than_tokenizer_limit(monkeypatch):
    from types import SimpleNamespace
    import core.engines.eagle4_engine as module
    monkeypatch.setattr(module, "probe_eagle4", lambda *a, **kw: SimpleNamespace(
        available=True, reason="fixture", served_model="studio-test", context_limit=20))
    with server() as (url, calls, _):
        engine = backend(url)
        assert engine.load_model()
        list(engine.stream_generate_tokens("x", max_tokens=None))
        sent = next(data for path, data, _ in calls if path == "/v1/completions")
        assert sent["max_tokens"] == 17
