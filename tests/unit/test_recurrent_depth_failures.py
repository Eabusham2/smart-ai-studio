"""Model-free error contracts for the normal and Pro generation entry points."""
from contextlib import contextmanager
import sys
import threading
from types import SimpleNamespace

import pytest

from core import recurrent_depth as depth
from core.inference_fork import inference_cycle
from tests.unit.test_best_work_tournament import make_controller


def test_raw_torch_pro_preserves_decoder_error_and_off_uses_ordinary_fallback(monkeypatch):
    controller, _, _, _ = make_controller(lambda *_: pytest.fail("unexpected GGUF call"))
    engine = controller.app.engine
    engine.active_backend, engine.gguf_backend = "torch", None
    engine.model = object()
    engine._format_prompt_with_history = lambda text, history: text

    def fail_tokenization(*args, **kwargs):
        raise ValueError("selected decoder rejected the prompt")

    engine.tokenizer = fail_tokenization
    # The failure is before tensor allocation. Exercise both paths even on
    # installations that do not include the optional Torch runtime.
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    with inference_cycle(engine), pytest.raises(ValueError, match="selected decoder rejected"):
        engine.generate_parallel_branches("input", branch_count=1)
    assert not getattr(engine, "_best_work_inference_read_only", False)
    with pytest.raises(RuntimeError, match="every real generation backend returned no candidates"):
        engine.generate_parallel_branches("input", branch_count=1)


def test_desktop_solve_cancelled_while_entering_depth_scope(monkeypatch):
    controller, _, _, _ = make_controller(lambda *_: pytest.fail("cancelled request reached decoder"))
    engine = controller.app.engine
    engine._best_work_select_candidates = lambda **_: pytest.fail("cancelled request reached selector")
    stop = threading.Event()

    def cancel_adapter(*_):
        stop.set()
        raise InterruptedError("cancelled preparing the recurrent model")

    monkeypatch.setattr(depth, "_scope_for", cancel_adapter)
    answer, report = engine.solve("input", force_branch_count=2, cancel_event=stop)
    assert answer == "" and report["cancelled"]
    assert report["raw_branches"] == []
    assert depth.current_depth_policy() is None


@pytest.mark.parametrize("when", ["prepare", "restore"])
def test_failed_preparation_or_restoration_reports_failure_and_unbinds_policy(monkeypatch, when):
    backend = SimpleNamespace(model=object())
    engine = SimpleNamespace(active_backend="controller", controller_backend=backend)
    replacement = SimpleNamespace(model=object())
    report = {}

    @contextmanager
    def adapter(*_):
        if when == "prepare":
            raise OSError("prepare failed")
        yield replacement
        raise OSError("restore failed")

    monkeypatch.setattr(depth, "_scope_for", adapter)
    with pytest.raises(OSError, match=f"{when} failed"):
        with depth.recurrent_depth_scope(engine, 2, report=report):
            assert when == "restore" and engine.controller_backend is replacement
    assert report["status"] == "failed"
    assert engine.controller_backend is backend
    assert depth.current_depth_policy() is None
    assert depth.current_depth_report() is None
