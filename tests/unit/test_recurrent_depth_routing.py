"""Pro-stage isolation and budgets through the production Best Work pipeline.

Responses here are scripted. Actual neural arithmetic/cache equivalence lives
in the Python/native recurrence tests; these tests never claim answer quality.
"""
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from core import recurrent_depth as depth
from core.best_work import stream_best_work
from tests.unit.test_best_work_tournament import make_controller


@pytest.mark.parametrize("routed", [2, 4, 8])
def test_one_stage_budget_reaches_every_branch_revision_merge_and_judge(monkeypatch, routed):
    events, scopes = [], []

    @contextmanager
    def adapter(engine, backend, passes, cancelled):
        scopes.append(("enter", passes, backend.model))
        try:
            yield backend
        finally:
            scopes.append(("exit", passes, backend.model))

    monkeypatch.setattr(depth, "_scope_for", adapter)

    def respond(model, call):
        policy = depth.current_depth_policy()
        assert policy is not None
        events.append((call["kind"], policy.passes))
        if call["kind"] == "compare":
            return '{"winner":"A"}'
        return "SYNTHESIZED" if call["kind"] == "synthesis" else "Complete answer."

    controller, model, probes, _ = make_controller(respond, entropy=0.5)
    controller.app.engine.router.pro_branches_mid = routed
    weights = model.weights
    answer = "".join(stream_best_work(controller, "Explain the result", passes=2))

    assert answer == "Complete answer."
    assert {kind for kind, _ in events} == {"original", "refine", "synthesis", "compare"}
    assert all(passes == routed for _, passes in events)
    assert sum(kind == "original" for kind, _ in events) == routed + 1
    assert sum(kind == "refine" for kind, _ in events) == routed + 2
    assert scopes == [("enter", routed, model), ("exit", routed, model)]
    assert model.weights is weights
    assert len(probes) == 1
    assert depth.current_depth_policy() is None
    assert controller.last_best_work_metadata["recurrent_depth"]["requested_passes"] == routed
    assert controller.last_best_work_metadata["recurrent_depth"]["executed"] is False


def test_pro_off_never_enters_the_recurrence_adapter(monkeypatch):
    def forbidden(*_args, **_kwargs):
        pytest.fail("Ordinary chat entered recurrent inference")

    monkeypatch.setattr(depth, "_scope_for", forbidden)
    observations = []

    def respond(model, call):
        observations.append((depth.current_depth_policy(), dict(call)))
        return "Exact ordinary output."

    controller, model, _, _ = make_controller(respond, entropy=0.85)
    engine = controller.app.engine
    engine._gui_force_single_stream = True
    result = "".join(engine.stream_solve("Keep normal chat", history=[]))
    assert result == "Exact ordinary output."
    assert len(observations) == 1 and observations[0][0] is None
    assert observations[0][1]["temperature"] == .65
    assert depth.current_depth_report() is None


def test_policy_is_rerouted_only_after_a_real_tool_result(monkeypatch):
    budgets, seen = [], []

    @contextmanager
    def adapter(engine, backend, passes, cancelled):
        budgets.append(passes)
        yield backend

    monkeypatch.setattr(depth, "_scope_for", adapter)

    def respond(model, call):
        final = "ACTUAL selected file contents" in call["prompt"]
        policy = depth.current_depth_policy()
        seen.append((final, policy.passes if policy else None))
        if call["kind"] == "compare":
            return '{"winner":"A"}'
        if final:
            return "Final answer."
        return '<tool_call>{"name":"read_file","arguments":{"path":"chosen.txt"}}</tool_call>'

    controller, _, _, actions = make_controller(
        respond, entropy=lambda prompt: .85 if "ACTUAL selected file contents" in prompt else .5)
    controller.app.engine.router.pro_branches_mid = 2
    controller.app.engine.router.pro_branches_high = 4
    result = "".join(stream_best_work(controller, "Read chosen.txt and answer", passes=2))
    assert result.endswith("Final answer.")
    assert budgets == [2, 4]
    assert all(passes == (4 if final else 2) for final, passes in seen)
    assert actions == [("read_file", {"path": "chosen.txt"})]
    assert depth.current_depth_policy() is None


def test_replacement_and_policy_restore_after_failure(monkeypatch):
    original = SimpleNamespace(model=object(), runtime="ordinary")
    replacement = SimpleNamespace(model=object(), runtime="recurrent")
    engine = SimpleNamespace(active_backend="controller", controller_backend=original)
    cleaned = []

    @contextmanager
    def adapter(*_args):
        try:
            yield replacement
        finally:
            cleaned.append(True)

    monkeypatch.setattr(depth, "_scope_for", adapter)
    report = {}
    with pytest.raises(RuntimeError, match="decoder failed"):
        with depth.recurrent_depth_scope(engine, 4, report=report) as active:
            assert active is replacement and engine.controller_backend is replacement
            assert depth.current_depth_policy().passes == 4
            raise RuntimeError("decoder failed")
    assert cleaned == [True]
    assert engine.controller_backend is original
    assert depth.current_depth_policy() is None and depth.current_depth_report() is None
    assert report["status"] == "failed"


def test_unsupported_architecture_keeps_text_best_work_without_claiming_loops(monkeypatch):
    original = SimpleNamespace(model=object(), runtime="unsupported_architecture")
    engine = SimpleNamespace(active_backend="controller", controller_backend=original)

    @contextmanager
    def adapter(*_args):
        raise depth.UnsupportedRecurrenceError("No validated cache adapter for this architecture")
        yield

    monkeypatch.setattr(depth, "_scope_for", adapter)
    report = {}
    with depth.recurrent_depth_scope(engine, 8, report=report) as active:
        assert active is original
        assert report["status"] == "unsupported"
        assert report["executed"] is False
    assert report["status"] == "unsupported"
    assert "No validated cache adapter" in report["reason"]
    assert depth.current_depth_policy() is None


def test_one_branch_retains_original_model_without_adapter_setup(monkeypatch):
    original = SimpleNamespace(model=object(), runtime="ordinary")
    engine = SimpleNamespace(active_backend="controller", controller_backend=original)
    monkeypatch.setattr(depth, "_scope_for", lambda *_: pytest.fail("B=1 rebuilt a decoder"))
    before = dict(vars(original))
    report = {}
    with depth.recurrent_depth_scope(engine, 1, report=report) as active:
        assert active is original and vars(original) == before
    assert vars(original) == before
    assert report["status"] == "single_pass"


def test_external_unload_is_not_overwritten_when_scoped_backend_restores(monkeypatch):
    original = SimpleNamespace(model=object(), runtime="ordinary")
    replacement = SimpleNamespace(model=object(), runtime="recurrent")
    engine = SimpleNamespace(active_backend="controller", controller_backend=original)

    @contextmanager
    def adapter(*_args):
        yield replacement

    monkeypatch.setattr(depth, "_scope_for", adapter)
    with depth.recurrent_depth_scope(engine, 2):
        engine.controller_backend = None
    assert engine.controller_backend is None
    assert depth.current_depth_policy() is None
