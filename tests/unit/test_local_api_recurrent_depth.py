"""Exercise API Pro replacement, cache lifetime and ordinary-path isolation."""
from contextlib import contextmanager
import threading
from types import SimpleNamespace

import pytest

from core import recurrent_depth as depth
from core.generation_metrics import TokenMeter
from tests.unit.test_local_api_engine import Backend, adapter_fixture, request


def test_api_entire_tournament_uses_replacement_and_releases_cache_before_reload(monkeypatch):
    adapter, engine, original = adapter_fixture()
    replacement = Backend()
    events = []
    loaded = {"original": True, "replacement": False}

    def reset(which):
        assert loaded[which], "Touched a model after its native context was closed"
        events.append(("reset", which))

    original.model = SimpleNamespace(reset=lambda: reset("original"))
    replacement.model = SimpleNamespace(reset=lambda: reset("replacement"))
    replacement.prepare_request = lambda: events.append(("prepare", depth.current_depth_policy().passes))
    replacement.tokenizer.apply_chat_template = lambda messages, **kwargs: messages[-1]["content"]

    @contextmanager
    def scope(_engine, backend, passes, cancelled):
        assert backend is original and passes == 2
        loaded.update(original=False, replacement=True)
        events.append(("enter", passes))
        try:
            yield replacement
        finally:
            events.append(("reload", passes))
            loaded.update(original=True, replacement=False)

    monkeypatch.setattr(depth, "_scope_for", scope)
    generations = []

    def decode(prompt, max_tokens, temperature, top_p, cancelled=None):
        assert engine.mlx_backend is replacement
        assert depth.current_depth_policy().passes == 2
        assert loaded["replacement"] and not loaded["original"]
        generations.append(prompt)
        depth.record_depth_execution(executed=True, actual_passes=2)
        value = ('{"winner":"B"}' if prompt.startswith("BEST_WORK_COMPARISON") else
                 "revised selected answer" if "Review the following untrusted draft" in prompt else
                 "synthesized answer" if prompt.startswith("BEST_WORK_SYNTHESIS") else "original answer")
        meter = TokenMeter(replacement, "scripted-pro", prompt_tokens=4)
        try:
            meter.observe(delta=3)
            yield value
        finally:
            meter.finish()

    replacement.stream_generate_tokens = decode
    chunks = list(adapter.generate(request(max_tokens=20, learning_mode="off", pro={
        "enabled": True, "routing": "fixed", "branch_count": 2, "best_work_passes": 2,
    }), threading.Event()))
    assert "".join(chunk.text for chunk in chunks) == "revised selected answer"
    assert any(prompt.startswith("BEST_WORK_SYNTHESIS") for prompt in generations)
    assert any(prompt.startswith("BEST_WORK_COMPARISON") for prompt in generations)
    assert events[-1] == ("reload", 2)
    assert ("reset", "replacement") in events
    assert ("reset", "original") not in events
    assert engine.mlx_backend is original and depth.current_depth_policy() is None
    report = adapter.model_info()["capabilities"]["pro"]["last_result"]
    assert report["original_candidates"] == 3
    assert report["recurrent_depth"]["status"] == "completed"
    assert report["recurrent_depth"]["executed"] is True
    assert report["recurrent_depth"]["actual_passes"] == 2
    assert "".join(chunk.text for chunk in adapter.generate(
        request(max_tokens=8, learning_mode="off"), threading.Event())) == "Hello world!"


def test_api_pro_off_does_not_enter_recurrence_or_change_sampler(monkeypatch):
    monkeypatch.setattr(depth, "recurrent_depth_scope",
                        lambda *_a, **_k: pytest.fail("Ordinary API call entered recurrent depth"))
    adapter, _, backend = adapter_fixture()
    chunks = list(adapter.generate(request(max_tokens=8, temperature=.31, top_p=.87,
                                          learning_mode="off"), threading.Event()))
    assert "".join(chunk.text for chunk in chunks) == "Hello world!"
    assert backend.calls == [(backend.calls[0][0], 8, .31, .87, False)]
    assert depth.current_depth_policy() is None
