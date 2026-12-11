"""Carry a selected Pro stage's depth budget across its media tool boundary.

No model hooks are installed here. A tool runs only after selection, when the
text decoder's scope has already closed. The immutable routed budget survives
that handoff without reading a GUI setting or a previous request's state.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

from core.recurrent_depth import DepthPolicy


_MEDIA_REQUEST = ContextVar("smartai_pro_media_request", default=None)
_MEDIA_HANDOFFS = ContextVar("smartai_pro_media_handoffs", default=None)


@contextmanager
def media_handoff_scope(reports, *, cancelled=None):
    """Collect media evidence in the current Best Work request's own context."""
    token = _MEDIA_HANDOFFS.set((reports, cancelled))
    try:
        yield
    finally:
        _MEDIA_HANDOFFS.reset(token)


@contextmanager
def selected_media_tool(metadata):
    handoff = _MEDIA_HANDOFFS.get()
    if handoff is None:
        yield
        return
    with selected_media_request(metadata, cancelled=handoff[1]) as report:
        yield
    if report and report["executions"]:
        handoff[0].append(report)


def current_media_passes():
    request = _MEDIA_REQUEST.get()
    return request[0].passes if request is not None else 1


def current_media_cancellation():
    request = _MEDIA_REQUEST.get()
    return request[2] if request is not None else None


def resolve_media_passes(passes=None):
    return DepthPolicy(current_media_passes() if passes is None else passes).passes


@contextmanager
def media_request_scope(passes, *, report=None, cancelled=None):
    """Bind B to this tool and its candidate/review calls, then always reset it."""
    policy = DepthPolicy(passes)
    evidence = report if report is not None else {}
    evidence.update(requested_passes=passes, routed_branches=passes, executions=[])
    token = _MEDIA_REQUEST.set((policy, evidence, cancelled))
    try:
        yield evidence
    finally:
        _MEDIA_REQUEST.reset(token)


@contextmanager
def selected_media_request(metadata, *, cancelled=None):
    """Use only this stage's frozen router decision, never its candidate total.

Temperature policy may append a candidate, and revisions generate one at a
time; neither changes B. Stream-only adapters with no such decision remain on
their existing route. Tool arguments cannot choose or inflate this budget.
"""
    depth = metadata.get("recurrent_depth", {}) if isinstance(metadata, dict) else {}
    passes = depth.get("routed_branches", depth.get("requested_passes", 1))
    if type(passes) is not int or passes < 1:
        raise ValueError("The selected Pro stage has an invalid recurrent budget")
    if passes == 1:
        yield None
        return
    with media_request_scope(passes, cancelled=cancelled) as report:
        yield report


def validated_media_report(value, passes):
    """An output file or command flag alone does not prove neural execution."""
    passes = DepthPolicy(passes).passes
    if hasattr(value, "as_dict"):
        value = value.as_dict()
    if not isinstance(value, dict):
        raise RuntimeError("Pro media runtime returned no recurrent execution receipt")
    evidence = dict(value)
    requested = evidence.get("requested_passes", passes)
    if type(requested) is not int or requested != passes:
        raise RuntimeError("Pro media runtime used a different recurrent budget")
    if evidence.get("executed") is True:
        actual = evidence.get("actual_passes")
        if type(actual) is not int or actual != passes:
            raise RuntimeError("Pro media runtime did not execute the routed number of passes")
    elif not (evidence.get("executed") is False and evidence.get("status") == "unsupported"
              and str(evidence.get("reason") or "").strip()):
        raise RuntimeError("Pro media runtime did not confirm recurrent model execution")
    evidence.setdefault("requested_passes", passes)
    evidence.setdefault("routed_branches", passes)
    evidence.setdefault("method", "anchored-euler")
    evidence.setdefault("anchor", 0.5)
    return evidence


def record_media_execution(evidence, *, kind=None):
    request = _MEDIA_REQUEST.get()
    if request is not None:
        row = dict(evidence)
        if kind is not None:
            row["kind"] = kind
        request[1]["executions"].append(row)


def unsupported_media_report(error, passes):
    return {"status": "unsupported", "executed": False,
            "requested_passes": passes, "routed_branches": passes,
            "reason": str(error), "method": "anchored-euler"}
