"""Shared-weight recurrent depth inside image, audio and video denoisers."""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
from functools import wraps
import importlib
import json
import threading
from weakref import WeakValueDictionary
from pathlib import Path

if __package__:
    from .recurrent_depth import UnsupportedRecurrenceError, resolve_depth_window
else:
    # Private interpreters receive only the publisher's dependencies. Loading
    # the sibling math module directly avoids running the chat application's
    # core package initializer, and uses the same window and exception contract.
    import runpy
    _depth = runpy.run_path(str(Path(__file__).with_name("recurrent_depth.py")))
    UnsupportedRecurrenceError = _depth["UnsupportedRecurrenceError"]
    resolve_depth_window = _depth["resolve_depth_window"]


def _unsupported(reason):
    raise UnsupportedRecurrenceError(reason)


def _check_passes(passes):
    if type(passes) is not int or passes < 1:
        raise ValueError("Media recurrent passes must be a positive integer.")


def _family(model):
    cls = type(model)
    return cls.__module__, cls.__name__


_BLOCK_CLASSES = {
    "Flux2Transformer2DModel": "Flux2SingleTransformerBlock",
    "Flux2Transformer": "Flux2SingleTransformerBlock",
    "Flux2KleinFastTransformer": "SingleFlux2Block",
    "WanTransformer3DModel": "WanTransformerBlock",
    "CogVideoXTransformer3DModel": "CogVideoXBlock",
    "UNet2DConditionModel.mid_block": "BasicTransformerBlock",
    "MiniMaxH3DiT": "TransformerBlock",
    "MOSS.WanAudioModel": "DiTBlock",
    "stable_audio_3.models.transformer": "TransformerBlock",
    "stable_audio_tools.models.transformer": "TransformerBlock",
    "mlx_audio.music.models.stable_audio_3.dit": "TransformerBlock",
}


class MediaDepthReceipt:
    def __init__(self, passes):
        _check_passes(passes)
        self.passes = passes
        self.backend = None
        self.window = None
        self.completed = 0

    def prepare(self, backend, window):
        if self.backend and (self.backend != backend or self.window != window):
            _unsupported("The media stages use different recurrent network layouts.")
        self.backend, self.window = backend, window

    def as_dict(self):
        return {"status": "executed" if self.completed else "single_pass" if self.passes == 1 else "unexecuted",
                "executed": bool(self.completed), "actual_passes": self.passes if self.completed else 0,
                "requested_passes": self.passes, "method": "anchored-euler", "backend": self.backend,
                "window": list(self.window) if self.window else None, "completed_windows": self.completed}

    def verify(self):
        if self.passes > 1 and not self.completed:
            raise RuntimeError("The generator did not execute the selected recurrent media blocks.")


def _materialize(state):
    if any(type(x).__module__ == "mlx.core" for x in state if x is not None):
        import mlx.core as mx
        mx.eval(*(x for x in state if x is not None))


class _MediaWindow:
    """Capture layer-specific conditioning once, replay the same physical weights on the evolving hidden state."""
    def __init__(self, start, stop, fields, receipt, cancelled):
        self.start, self.stop, self.fields = start, stop, fields
        self.receipt, self.cancelled = receipt, cancelled
        self.clear()

    def clear(self):
        self.calls = []
        self.anchor = None

    def _check(self):
        if self.cancelled and self.cancelled():
            raise InterruptedError("Media recurrent depth cancelled.")

    def _output(self, value):
        result = value if len(self.fields) > 1 else (value,)
        if not isinstance(result, tuple) or len(result) != len(self.fields):
            raise RuntimeError("The denoiser changed its hidden-stream return contract.")
        for x, anchor in zip(result, self.anchor):
            if (x is None) != (anchor is None) or (x is not None and
                   (x.shape != anchor.shape or x.dtype != anchor.dtype)):
                raise RuntimeError("The recurrent denoiser changed hidden-state shape or dtype.")
        return result

    def call(self, index, call, args, kwargs, replay=None):
        self._check()
        if index == self.start:
            if self.calls:
                raise RuntimeError("A recurrent media window restarted before its terminal block.")
        elif index != self.start + len(self.calls):
            raise RuntimeError("The denoiser skipped or reordered a recurrent media block.")
        # Retain conditioning, positions, masks, and modulation, but never the
        # intermediate hidden tensors from inside the physical window.
        attention = kwargs.get("joint_attention_kwargs") or {}
        if any(options.get(key) is not None for options in (kwargs, attention) for key in ("kv_cache", "kv_cache_mode")):
            raise RuntimeError("Recurrent image refinement needs a fresh uncached denoiser pass.")
        a, k = list(args), dict(kwargs)
        fields = []
        initial = []
        for i, name in enumerate(self.fields):
            if name in k:
                initial.append(k.pop(name))
                fields.append(name)
            elif i < len(a):
                initial.append(a[i])
                a[i] = None
                fields.append(i)
            else:
                raise RuntimeError(f"Missing denoiser hidden argument {name}.")
        if index == self.start:
            self.anchor = tuple(initial)
        self.calls.append((replay or call, a, k, fields))
        try:
            first = call(*args, **kwargs)
        except BaseException:
            self.clear()
            raise
        if index + 1 < self.stop:
            return first
        try:
            ordinary = self._output(first)
            _materialize(ordinary)
            state = self.anchor
            evaluated = ordinary
            for step in range(self.receipt.passes):
                self._check()
                if step:
                    evaluated = state
                    for fn, old_args, old_kwargs, slots in self.calls:
                        self._check()
                        for slot, hidden in zip(slots, evaluated):
                            if type(slot) is int:
                                old_args[slot] = hidden
                            else:
                                old_kwargs[slot] = hidden
                        try:
                            evaluated = self._output(fn(*old_args, **old_kwargs))
                        finally:
                            for slot in slots:
                                if type(slot) is int:
                                    old_args[slot] = None
                                else:
                                    old_kwargs.pop(slot, None)
                        # The streaming LTX provider may evict and rebind the
                        # single packed block object at the next physical index.
                        _materialize(evaluated)
                state = tuple(None if h is None else h + (y - h) / self.receipt.passes
                              for h, y in zip(state, evaluated))
                _materialize(state)
            result = tuple(None if h is None else original * 0.5 + h * 0.5
                           for original, h in zip(ordinary, state))
            _materialize(result)
            self.receipt.completed += 1
            return result[0] if len(result) == 1 else result
        finally:
            self.clear()


def _replace(stack, obj, name, value):
    # Preserve instance overrides, including Accelerate's device-offload forward.
    if name in vars(obj):
        stack.callback(setattr, obj, name, getattr(obj, name))
    else:
        stack.callback(delattr, obj, name)
    setattr(obj, name, value)


def _patch_mlx_call(stack, block, patched):
    # Python resolves __call__ on the class. Keep the same MLX Module instance
    # in the published parameter tree so quantized weights and LoRA stay visible.
    original = type(block)
    class ScopedBlock(original):
        def __call__(self, *args, **kwargs):
            return patched(*args, **kwargs)
    object.__setattr__(block, "__class__", ScopedBlock)
    stack.callback(object.__setattr__, block, "__class__", original)


def _install_layers(stack, net, attr, kind, fields, receipt, cancelled, *,
                    offset=0, mid_block=False, method=None):
    layers = getattr(net, attr, ())
    size = len(layers)
    if not size:
        _unsupported(f"{kind} has no compatible denoising blocks.")
    depth = offset + size
    start, stop = (0, size) if mid_block and size <= 2 else resolve_depth_window(depth)
    if start < offset:
        _unsupported(f"{kind} has no uniform hidden representation across its middle window.")
    if len({id(layer) for layer in layers}) != size:
        _unsupported(f"{kind} reuses a physical block at multiple depth indices.")
    expected = _BLOCK_CLASSES.get(kind)
    if expected and any(type(layers[i - offset]).__name__ != expected for i in range(start, stop)):
        _unsupported(f"{kind} has an unverified block in its recurrent window.")
    receipt.prepare(kind, (start, stop))
    win = _MediaWindow(start, stop, fields, receipt, cancelled)
    stack.callback(win.clear)
    enabled = ContextVar("media_depth_owner", default=False)
    token = enabled.set(True)
    stack.callback(enabled.reset, token)
    for physical in range(start, stop):
        j = physical - offset
        block = layers[j]
        name = method or ("forward" if hasattr(block, "forward") else "__call__")
        original = getattr(block, name)

        def wrap(index, fn):
            @wraps(fn)
            def run(*args, **kwargs):
                if not enabled.get():
                    return fn(*args, **kwargs)
                return win.call(index, fn, args, kwargs)
            return run

        patched = wrap(physical, original)
        if name == "__call__":
            _patch_mlx_call(stack, block, patched)
        else:
            _replace(stack, block, name, patched)


def _audio_net(model):
    # Both Stable Audio publisher generations build this same wrapper hierarchy.
    for path in (("dit", "model", "transformer"), ("dit", "transformer"), ("model", "model", "transformer"),
                 ("model", "transformer"), ("transformer",), ()):
        net = model
        for name in path:
            net = getattr(net, name, None)
        if net is not None and _family(net) in {
            ("stable_audio_3.models.transformer", "ContinuousTransformer"),
            ("stable_audio_tools.models.transformer", "ContinuousTransformer"),
            ("mlx_audio.music.models.stable_audio_3.dit", "ContinuousTransformer"),
        }:
            return net


def _install_moss_forward(stack, engine, net, receipt):
    # The publisher normally calls a torch.compile(fullgraph=True) function
    # directly on dit.blocks. Use its original eager function in this request,
    # keeping the ordinary caller's compiled function and cache intact.
    compiled = engine.model_fn
    eager = getattr(compiled, "_torchdynamo_orig_callable", compiled)
    modules = {"moss_soundeffect_v2.diffsynth.pipelines.wan_audio", "diffsynth.pipelines.wan_audio"}
    if getattr(eager, "__name__", "") != "model_fn_wan_video" or eager.__module__ not in modules:
        _unsupported("MOSS uses an unverified denoising entry point.")
    enabled = ContextVar("moss_depth_owner", default=False)
    token = enabled.set(True)
    stack.callback(enabled.reset, token)

    @wraps(compiled)
    def forward(*args, **kwargs):
        if not enabled.get():
            return compiled(*args, **kwargs)
        if kwargs.get("dit") is not net or any(kwargs.get(name) is not None for name in
                ("tea_cache", "vace_context", "sliding_window_size")):
            raise RuntimeError("The MOSS recurrent pass requires the selected uncached audio denoiser.")
        before = receipt.completed
        value = eager(*args, **kwargs)
        if receipt.completed == before:
            raise RuntimeError("The MOSS denoiser skipped its recurrent window.")
        return value

    _replace(stack, engine, "model_fn", forward)


def _install_network(stack, model, receipt, cancelled):
    net = getattr(model, "transformer", None)
    if net is None:
        net = model
    module, name = _family(net)
    if module.startswith("diffusers.models.transformers."):
        if getattr(net, "is_cache_enabled", False):
            _unsupported(f"{name} has an active denoiser cache that skips physical evaluations.")
        if name == "Flux2Transformer2DModel":
            return _install_layers(stack, net, "single_transformer_blocks", name, ("hidden_states",), receipt,
                                   cancelled, offset=len(net.transformer_blocks))
        if name == "WanTransformer3DModel":
            return _install_layers(stack, net, "blocks", name, ("hidden_states",), receipt, cancelled)
        if name == "CogVideoXTransformer3DModel":
            return _install_layers(stack, net, "transformer_blocks", name, ("hidden_states", "encoder_hidden_states"),
                                   receipt, cancelled)
    unet = getattr(model, "unet", model)
    if _family(unet) == ("diffusers.models.unets.unet_2d_condition", "UNet2DConditionModel"):
        attention = getattr(unet.mid_block, "attentions", ())
        if len(attention) != 1 or type(attention[0]).__name__ != "Transformer2DModel":
            _unsupported("This UNet has no verified spatial transformer bottleneck.")
        return _install_layers(stack, attention[0], "transformer_blocks", "UNet2DConditionModel.mid_block",
                               ("hidden_states",), receipt, cancelled, mid_block=True)
    if module.startswith("mflux.models.flux2.model.flux2_transformer."):
        if name == "Flux2Transformer":
            return _install_layers(stack, net, "single_transformer_blocks", name, ("hidden_states",), receipt,
                                   cancelled, offset=len(net.transformer_blocks))
        if name == "Flux2KleinFastTransformer":
            return _install_layers(stack, net.megakernel, "single_blocks", name, ("hidden_states",), receipt, cancelled,
                                   offset=len(net.megakernel.double_blocks), method="forward_from_modulation")
    if (module, name) == ("minimax_h3_mlx.dit", "MiniMaxH3DiT"):
        return _install_layers(stack, net, "blocks", name, ("x",), receipt, cancelled)
    if name == "WanAudioModel" and module in {"moss_soundeffect_v2.diffsynth.models.wan_audio_dit",
                                               "diffsynth.models.wan_audio_dit"}:
        engine = getattr(model, "engine", None)
        if engine is not None:
            if getattr(engine, "dit2", None) is not None:
                _unsupported("The selected MOSS generator has a second unverified denoiser.")
            _install_moss_forward(stack, engine, net, receipt)
        return _install_layers(stack, net, "blocks", "MOSS.WanAudioModel", ("x",), receipt, cancelled)
    audio = _audio_net(model)
    if audio is not None:
        return _install_layers(stack, audio, "layers", type(audio).__module__, ("x",), receipt, cancelled)
    _unsupported(f"No recurrent denoising graph for {type(model).__name__} ({module}.{name}).")


# Two Pro requests sharing the same live model cannot independently install
# and remove hooks out of order. Ordinary callers bypass the scoped hooks.
_model_locks = WeakValueDictionary()
_model_locks_guard = threading.Lock()


@contextmanager
def _model_lock(model, cancelled):
    root = getattr(model, "transformer", None)
    if root is None:
        root = getattr(model, "unet", model)
    with _model_locks_guard:
        lock = _model_locks.get(id(root))
        if lock is None:
            lock = threading.Lock()
            _model_locks[id(root)] = lock
    if cancelled and cancelled():
        raise InterruptedError("Media recurrent depth cancelled.")
    while not lock.acquire(timeout=0.1):
        if cancelled and cancelled():
            raise InterruptedError("Media recurrent depth cancelled.")
    try:
        yield
    finally:
        lock.release()


@contextmanager
def media_depth_scope(model, passes, *, cancelled=None):
    receipt = MediaDepthReceipt(passes)
    if passes == 1:
        yield receipt
        return
    with _model_lock(model, cancelled), ExitStack() as stack:
        _install_network(stack, model, receipt, cancelled)
        second = getattr(model, "transformer_2", None)
        if second is not None and second is not getattr(model, "transformer", None):
            _install_network(stack, second, receipt, cancelled)
        yield receipt
        receipt.verify()


def _ltx_forward(original, model, args, kwargs, receipt, cancelled):
    provider = kwargs.get("block_provider")
    if provider is None or kwargs.get("block_stack_override") is not None or model.gradient_checkpointing:
        _unsupported("LTX recurrence requires the selected inference block-streaming provider.")
    # The publisher may re-enter its forward to retry an overflow in fp32.
    # Its call arguments contain the previous wrapper; recover the physical provider.
    provider = getattr(provider, "_studio_physical_provider", provider)
    start, stop = resolve_depth_window(model.config.num_layers)
    receipt.prepare("ltx_core_mlx.LTXModel", (start, stop))
    win = _MediaWindow(start, stop, ("video_hidden", "audio_hidden"), receipt, cancelled)
    def recurrent_provider(index):
        block = provider(index)
        if not start <= index < stop:
            return block
        # Rebind just this same physical block on each revisit. Using the
        # captured block without rebinding would run the last layer's weights.
        def run(*a, **k):
            def replay(*ra, **rk):
                return provider(index)(*ra, **rk)
            return win.call(index, block, a, k, replay)
        return run
    recurrent_provider._studio_physical_provider = provider
    try:
        return original(model, *args, **{**kwargs, "block_provider": recurrent_provider})
    finally:
        win.clear()


_WORKER_ENTRY = {
    "mflux": ("mflux.models.flux2.model.flux2_transformer.transformer", "Flux2Transformer", "__call__"),
    "bonsai_mlx": ("mflux.models.flux2.model.flux2_transformer.klein_fast.transformer", "Flux2KleinFastTransformer", "__call__"),
    "ltx_mlx": ("ltx_core_mlx.model.transformer.model", "LTXModel", "__call__"),
    "minimax_mlx": ("minimax_h3_mlx.dit", "MiniMaxH3DiT", "__call__"),
    "mlx_audio": ("mlx_audio.music.models.stable_audio_3.dit", "DiT", "__call__"),
    "stable_audio_3": ("stable_audio_3.models.dit", "DiffusionTransformer", "forward"),
}


def run_media_worker(kind, passes, receipt_path, run):
    """Install only in an isolated generation process and publish evidence after a complete generation."""
    receipt = MediaDepthReceipt(passes)
    path = Path(receipt_path)
    if passes < 2 or path.exists():
        raise ValueError("A recurrent worker needs multiple passes and a fresh receipt.")
    entered = False
    try:
        module, name, method = _WORKER_ENTRY[kind]
        # MLX's compile cache is process-wide. The isolated Pro child needs
        # eager layer dispatch to evaluate/evict live tensors between passes.
        if kind != "stable_audio_3":
            import mlx.core as mx
            mx.disable_compile()
        try:
            cls = getattr(importlib.import_module(module), name)
        except (AttributeError, ImportError) as exc:
            _unsupported(f"Cannot load the selected {kind} generator graph: {exc}")
        original = getattr(cls, method)
        @wraps(original)
        def forward(model, *args, **kwargs):
            nonlocal entered
            before = receipt.completed
            if kind == "ltx_mlx":
                result = _ltx_forward(original, model, args, kwargs, receipt, None)
            else:
                with ExitStack() as scope:
                    _install_network(scope, model, receipt, None)
                    entered = True
                    result = original(model, *args, **kwargs)
            if receipt.completed == before:
                raise RuntimeError("A denoiser forward skipped the recurrent media window.")
            entered = True
            return result
        with ExitStack() as scope:
            _replace(scope, cls, method, forward)
            result = run()
        receipt.verify()
    except UnsupportedRecurrenceError as exc:
        if entered or receipt.completed:
            raise RuntimeError(str(exc)) from exc
        path.write_text(json.dumps({"status": "unsupported", "executed": False, "reason": str(exc),
                                    "requested_passes": passes}), encoding="utf-8")
        return
    path.write_text(json.dumps(receipt.as_dict()), encoding="utf-8")
    return result


def configure_media_worker(request, passes, job):
    _check_passes(passes)
    request.update(recurrent_passes=passes, depth_receipt=str(Path(job) / "media-depth.json"))


def read_media_depth_receipt(path, passes):
    """Validate the job's measured neural block count before its media file can be published."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        raise RuntimeError("The media worker did not return valid recurrent execution evidence.") from exc
    if not isinstance(data, dict) or data.get("requested_passes") != passes:
        raise RuntimeError("The media worker responded for a different recurrent policy.")
    if data.get("status") == "unsupported" and data.get("executed") is False:
        _unsupported(data.get("reason") or "This media worker cannot execute the selected network.")
    window = data.get("window")
    if (data.get("status") != "executed" or data.get("executed") is not True
            or type(data.get("actual_passes")) is not int or data["actual_passes"] != passes
            or type(data.get("completed_windows")) is not int or data["completed_windows"] < 1
            or data.get("method") != "anchored-euler" or not data.get("backend")
            or not isinstance(window, list) or len(window) != 2
            or any(type(i) is not int for i in window) or not 0 <= window[0] < window[1]):
        raise RuntimeError("The media worker did not verify a complete recurrent hidden-state window.")
    return data


def media_depth_command(command, passes, receipt_path):
    """Run the existing Flux2 CLI with its original model, adapters, options and local interpreter."""
    _check_passes(passes)
    if passes == 1:
        return command
    if list(command[1:3]) != ["-m", "mflux.models.flux2.cli.flux2_generate"]:
        _unsupported("Unknown image CLI for recurrent execution.")
    return [command[0], str(Path(__file__).resolve()), str(passes), str(receipt_path), *command[3:]]


if __name__ == "__main__":
    import runpy
    import sys
    p, receipt_file = int(sys.argv[1]), sys.argv[2]
    module = "mflux.models.flux2.cli.flux2_generate"
    sys.argv = [module, *sys.argv[3:]]
    run_media_worker("mflux", p, receipt_file, lambda: runpy.run_module(module, run_name="__main__"))
