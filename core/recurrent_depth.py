"""Request-local recurrent depth for Pro candidates, revisions and selection.

Nothing installs a hook on ordinary chat.  The Pro caller enters this scope
after routing, while its existing inference-cycle lock freezes the checkpoint.
The routed branch count is retained for the entire stage: a one-candidate
revision or synthesis call must not accidentally reduce it to one.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass


class UnsupportedRecurrenceError(RuntimeError):
    """The selected architecture/runtime cannot execute verified depth loops."""


@dataclass(frozen=True)
class DepthPolicy:
    passes: int
    method: str = "anchored-euler"
    anchor: float = 0.5

    def __post_init__(self):
        if type(self.passes) is not int or self.passes < 1:
            raise ValueError("Recurrent passes must be a positive integer")


_POLICY = ContextVar("smartai_pro_recurrent_depth", default=None)
_REPORT = ContextVar("smartai_pro_recurrent_report", default=None)


def current_depth_policy():
    """Return the immutable policy, or None outside the owning Pro stage."""
    return _POLICY.get()


def current_depth_report():
    value = _REPORT.get()
    return None if value is None else dict(value)


def record_depth_execution(**details):
    """Add backend-confirmed facts; request parameters alone prove no execution."""
    value = _REPORT.get()
    if value is not None:
        value.update(details)


def resolve_depth_window(depth):
    """Choose a middle quarter of the current decoder, excluding both ends.

The range is half-open.  Width describes layers, not hidden-vector channels.
Models with no genuine middle block are explicitly unsupported for extra loops.
"""
    if type(depth) is not int or depth < 0:
        raise ValueError("Decoder depth must be a nonnegative integer")
    if depth < 3:
        raise UnsupportedRecurrenceError("This decoder has no middle layer window")
    width = min(depth - 2, max(1, depth // 4))
    start = (depth - width) // 2
    return start, start + width


def _check_cancelled(cancelled):
    if callable(cancelled) and cancelled():
        raise InterruptedError("Pro recurrent depth cancelled")


def _scope_for(engine, backend, passes, cancelled):
    runtime = str(getattr(backend, "runtime", "") or "").lower()
    if runtime in {"strata", "tensorfold_mlx"}:
        from core.recurrent_depth_sidecar import sidecar_depth_scope
        return sidecar_depth_scope(backend, passes, cancelled=cancelled)
    native = (backend is getattr(engine, "gguf_backend", None)
              or backend is getattr(engine, "bitnet_backend", None)
              or runtime in {"gguf", "prism_speculative", "prism_gguf", "bitnet"})
    if native:
        from core.recurrent_depth_native import native_depth_scope
        return native_depth_scope(backend, passes, cancelled=cancelled)
    from core.recurrent_depth_python import python_depth_scope
    return python_depth_scope(backend, passes, cancelled=cancelled)


@contextmanager
def _active_backend(engine, original, replacement):
    """Keep all existing call sites on the same scoped replacement, if needed."""
    if replacement is original:
        yield
        return
    names = tuple(name for name in ("controller_backend", "gguf_backend", "bitnet_backend",
                                   "mlx_backend", "mlx_engine")
                  if getattr(engine, name, None) is original)
    if not names:
        raise UnsupportedRecurrenceError("This engine cannot bind a separate recurrent runtime")
    previous = {name: getattr(engine, name) for name in names}
    try:
        for name in names:
            setattr(engine, name, replacement)
        yield
    finally:
        for name, value in previous.items():
            # An explicit unload/switch may have cleared this slot while the
            # request was being cancelled. Never resurrect its old selection.
            if getattr(engine, name, None) is replacement:
                setattr(engine, name, value)


@contextmanager
def recurrent_depth_scope(engine, passes, cancelled=None, *, report=None):
    """Run a complete Pro stage with B recurrent passes for its routed B.

The caller must already own inference_cycle's model/update guards.  Backends
own their cache layouts, model-owner threads and runtime cleanup.  Unsupported
architectures are reported explicitly and retain ordinary text-based Best
Work; they are never reported as executing hidden-state refinement.
"""
    policy = DepthPolicy(passes)
    _check_cancelled(cancelled)
    from core.awake_auto_hook import _active_trainable_backend
    backend = _active_trainable_backend(engine)
    details = report if report is not None else {}
    details.update(requested_passes=passes, routed_branches=passes,
                   method=policy.method, anchor=policy.anchor,
                   status="preparing", executed=False)
    policy_token = _POLICY.set(policy)
    report_token = _REPORT.set(details)
    try:
        if passes == 1:
            details.update(status="single_pass", executed=False,
                           reason="One routed branch uses the original decoder")
            yield backend
            return
        if getattr(getattr(engine, "settings", None), "use_mock", False):
            details.update(status="mock", executed=False,
                           reason="Mock responses do not execute a neural decoder")
            yield backend
            return
        if backend is None:
            details.update(status="unsupported", executed=False,
                           reason="This adapter exposes no local decoder; ordinary Best Work remains active")
            yield backend
            return
        details["source_runtime"] = str(getattr(backend, "runtime", None)
                                        or getattr(engine, "active_backend", None)
                                        or type(backend).__name__)
        # Only capability refusal at entry falls back.  A failure once a neural
        # pass has begun must propagate; silently replaying could repeat tools
        # or misreport failed arithmetic as successful generation.
        try:
            context = _scope_for(engine, backend, passes, cancelled)
            replacement = context.__enter__()
        except UnsupportedRecurrenceError as error:
            details.update(status="unsupported", executed=False, reason=str(error))
            yield backend
            return
        except BaseException as error:
            details["status"] = "cancelled" if isinstance(error, (InterruptedError, GeneratorExit)) else "failed"
            raise
        replacement = backend if replacement is None else replacement
        try:
            details.update(status="active", runtime=str(getattr(replacement, "runtime", None)
                                                        or type(replacement).__name__))
            with _active_backend(engine, backend, replacement):
                _check_cancelled(cancelled)
                yield replacement
        except BaseException as error:
            details.update(status="cancelled" if isinstance(error, (InterruptedError, GeneratorExit)) else "failed")
            if not context.__exit__(type(error), error, error.__traceback__):
                raise
        else:
            try:
                context.__exit__(None, None, None)
            except BaseException:
                details["status"] = "failed"
                raise
            details["status"] = "completed"
    finally:
        _REPORT.reset(report_token)
        _POLICY.reset(policy_token)
