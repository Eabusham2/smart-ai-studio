"""Admission and request-local decoder state for one resident model."""
from contextlib import ExitStack, contextmanager
from contextvars import copy_context
from copy import copy
from functools import wraps
import threading

from core.memory_watchdog import track_context


def slots_for(engine):
    # One gate per set of resident weights, not per endpoint, client or agent.
    return vars(engine).setdefault("_generation_slots", _Slots())


class _Slots:
    def __init__(self):
        self.condition = threading.Condition()
        self.limit = None
        self.used = self.readers = self.waiting_writers = 0
        self.writing = False

    def configure(self, limit):
        with self.condition:
            if limit and self.used:
                raise RuntimeError("Wait for the current generation to finish.")
            self.limit = limit
            self.condition.notify_all()

    def try_acquire(self):
        with self.condition:
            if self.limit and self.used >= self.limit:
                return False
            self.used += 1
            return True

    def release(self):
        with self.condition:
            self.used -= 1
            self.condition.notify_all()

    @contextmanager
    def native(self, cancel):
        with self.condition:
            while not self.try_acquire():
                self._wait(cancel)
        try:
            yield
        finally:
            self.release()

    def _wait(self, cancel):
        if cancel.is_set():
            raise InterruptedError("Generation cancelled")
        self.condition.wait(0.05)

    @contextmanager
    def decoder(self, engine, cancel, exclusive):
        """Share only an isolated decoder. Writers include Pro hooks and learning."""
        with self.condition:
            while self.writing:
                self._wait(cancel)
            backend = getattr(engine, "mlx_backend", None)
            owner = getattr(backend, "_mlx_owner", None)
            shared = (not exclusive and getattr(engine, "active_backend", "") == "mlx"
                      and owner is not None and getattr(backend, "model", None) is not None
                      and (getattr(backend, "_vlm_runtime", None) is None or hasattr(backend.model, "language_model")))
            if shared:
                while True:
                    if not self.writing and not self.waiting_writers:
                        if self.readers:
                            break
                        # A learning-mode switch ahead of us may have reloaded the model.
                        owner = engine.mlx_backend._mlx_owner
                        self.guard = owner.call(_freeze_weights, engine)
                        if self.guard is not None:
                            break
                    self._wait(cancel)
                self.readers += 1
            else:
                self.waiting_writers += 1
                try:
                    while self.writing or self.readers:
                        self._wait(cancel)
                    self.writing = True
                finally:
                    self.waiting_writers -= 1
        try:
            if cancel.is_set():
                raise InterruptedError("Generation cancelled")
            if shared:
                with _mlx_session(engine, owner) as private, track_context(private, cancel):
                    yield private
            else:
                with track_context(engine, cancel):
                    yield engine
        finally:
            with self.condition:
                if shared:
                    self.readers -= 1
                    if not self.readers:
                        owner.call(self.guard.close)
                else:
                    self.writing = False
                self.condition.notify_all()


def _freeze_weights(engine):
    """First and last readers may be different workers. Own RLocks on Metal's lane.

    Never wait for a lock on this lane: its holder may itself need the lane.
    Keep one outer wired limit so out-of-order generator closes restore it once.
    """
    service = getattr(engine, "awake_consolidator", None)
    with ExitStack() as stack:
        for lock in (getattr(engine, "_model_lock", None), getattr(service, "_update_lock", None)):
            if lock is not None:
                if not lock.acquire(blocking=False):
                    return None
                stack.callback(lock.release)
        if getattr(service, "is_consolidating", False):
            return None
        try:
            import mlx.core as mx
        except ImportError:  # Model-free owner fixtures have no Metal runtime.
            pass
        else:
            if mx.metal.is_available():
                old = mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
                stack.callback(mx.set_wired_limit, old)
                stack.callback(mx.synchronize)
        return stack.pop_all()


class _InterleavedOwner:
    """Advance one generator step at a time on its existing Metal owner thread."""
    def __init__(self, owner):
        self.call, self.is_owner = owner.call, owner.is_owner

    def stream(self, fn, *args, **kwargs):
        context, end = copy_context(), object()
        iterator = self.call(context.run, fn, *args, **kwargs)
        try:
            while True:
                piece = self.call(context.run, next, iterator, end)
                if piece is end:
                    return
                yield piece
        finally:
            self.call(context.run, iterator.close)


@contextmanager
def _mlx_session(engine, owner):
    from core.inference_fork import inference_fork
    from core.mlx_warmup import SafeMLXWarmup
    private = copy(engine)
    private._model_lock = threading.RLock()
    backend = private.mlx_engine = private.mlx_backend = copy(engine.mlx_backend)
    backend._mlx_owner = _InterleavedOwner(owner)

    def isolate():
        # Shallow copies keep the weights. Per-prompt VLM position state, draft
        # state and mutable tokenizer controls must not leak across decodes.
        backend._metal_warmup = SafeMLXWarmup(enabled=backend._lossless_speedups["metal_warmup"])
        backend._mtp = copy(backend._mtp)
        backend._mtp.head = copy(backend._mtp.head)
        if backend._vlm_runtime is not None:
            backend.model = copy(backend.model)
            backend.model.language_model = copy(backend.model.language_model)
            backend.processor = copy(backend.processor)
            backend.tokenizer = copy(backend.tokenizer)
            if hasattr(backend.processor, "tokenizer"):
                backend.processor.tokenizer = backend.tokenizer

    try:
        owner.call(isolate)
        with inference_fork(private):
            backend._prompt_prefixes.memory_admission = backend._prefix_copy_allowed
            yield private
    finally:
        # Release owner-only draft and positional tensors on their original OS thread.
        owner.call(vars(backend).clear)


@contextmanager
def native_session(engine, cancel_event, *, pro=False, main=False):
    """A child's solver flags, settings and automatic learner are never the parent's."""
    slots = slots_for(engine)
    child = copy(engine)
    child.settings = copy(getattr(engine, "settings", None))
    if not main:
        child.memory_auto_recall = False
        child._best_work_inference_read_only = True
        child.awake_consolidator = None
    original = child.stream_solve

    @wraps(original)
    def stream(*args, **kwargs):
        # Release the lane before a tool runs or waits on a different participant.
        service = getattr(engine, "awake_consolidator", None)
        # The initial archive projection is already complete. Preserve the main
        # chat's automatic memory routing on an exclusive lane when needed.
        exclusive = pro or (main and service is not None and (
            getattr(service, "learning_implementation", None) != "legacy"
            or not (slots.limit or slots.used or getattr(child, "_best_work_route_with_history", False))))
        with slots.native(cancel_event), slots.decoder(engine, cancel_event, exclusive) as session:
            from core.inference_fork import _attributes
            changes = {name: getattr(session, name) for name in (
                "_model_lock", "mlx_backend", "mlx_engine", "gguf_backend", "controller_backend", "bitnet_backend"
            ) if hasattr(session, name)}
            if session is not engine:
                changes.update(_best_work_inference_read_only=True, memory_auto_recall=False)
            if main:
                changes["awake_consolidator"] = getattr(session, "awake_consolidator", None)
            with _attributes(child, changes):
                yield from original(*args, **kwargs)

    child.stream_solve = stream
    try:
        yield child
    finally:
        del child.stream_solve
