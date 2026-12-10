"""Request-scoped shared-weight recurrence for Python language decoders.

The native decoder computes the first evaluation of the central window. Its
original blocks then evaluate the same window on successive latent states, with
the native masks, positions and per-layer conditioning from this forward. Each
extra pass owns a separate cache for the entire autoregressive request.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from copy import deepcopy
from functools import wraps
import inspect
from weakref import WeakKeyDictionary

from core.recurrent_depth import UnsupportedRecurrenceError


# These decoders thread the residual stream through ordinary language blocks.
# Models with cross-layer KV sharing, skip tapes, or global state need a
# dedicated adapter. Merely finding an attribute named "layers" is insufficient.
_TORCH_FAMILIES = frozenset("""
    bart bitnet cohere cohere2 deepseek_v2 deepseek_v3 gemma gemma2 gemma3
    glm glm4 glm4_moe gpt2 gpt_neox granite granitemoe llama mistral mixtral
    mllama olmo olmo2 opt phi phi3 qwen2 qwen2_moe qwen2_vl qwen2_5_vl
    qwen3 qwen3_moe qwen3_next qwen3_5 qwen3_5_moe qwen3_vl qwen3_vl_moe
    t5 whisper
""".split())
_MLX_FAMILIES = frozenset("""
    bitnet deepseek deepseek_v2 deepseek_v3 gemma gemma2 gemma3 gemma3_text
    glm4 glm4_moe gpt2 granite llama mistral mixtral phi phi3 qwen2 qwen2_moe
    qwen2_vl qwen2_5_vl qwen3 qwen3_moe qwen3_vl qwen3_vl_moe
    qwen3_next qwen3_5 qwen3_5_moe
""".split())


def _decoder(model):
    """Follow language-only paths, including dispatched PEFT and VLM wrappers."""
    base = getattr(model, "get_base_model", None)
    root = base() if callable(base) else model
    queue, seen = [root], set()
    while queue:
        owner = queue.pop(0)
        if id(owner) in seen:
            continue
        seen.add(id(owner))
        module = type(owner).__module__.split(".")
        if len(module) >= 3 and module[1] == "models":
            torch = module[0] == "transformers" and module[2] in _TORCH_FAMILIES
            mlx = module[0] in ("mlx_lm", "mlx_vlm") and module[2] in _MLX_FAMILIES
            if torch or mlx:
                for name in ("layers", "h", "block"):
                    layers = getattr(owner, name, None)
                    # MLX-LM outer models expose read-only forwarding properties.
                    if layers is None or isinstance(getattr(type(owner), name, None), property):
                        continue
                    if len(layers) and all(callable(block) for block in layers):
                        return owner, name, layers, torch
        for name in ("language_model", "text_model", "decoder", "model", "transformer", "gpt_neox"):
            child = getattr(owner, name, None)
            if child is not None:
                queue.append(child)
    name = f"{type(root).__module__}.{type(root).__qualname__}"
    raise UnsupportedRecurrenceError(
        f"{name} has no verified recurrent language-block and per-pass cache adapter"
    )


def _hidden(output):
    value = output[0] if isinstance(output, tuple) else output
    if not hasattr(value, "shape"):
        raise RuntimeError("Recurrent depth requires a decoder block with a residual tensor output")
    return value


class _Window:
    def __init__(self, start, end, passes, torch, config, cancelled):
        self.start, self.end, self.passes = start, end, passes
        self.torch, self.config, self.cancelled = torch, config, cancelled
        # Let generator close/OOM recovery release the latent KVs immediately,
        # including when a later candidate starts in the same stage.
        self.caches = WeakKeyDictionary()
        self.calls = []
        self.completed = 0
        self.replaying = False

    def clear(self):
        self.calls.clear()
        self.caches.clear()
        self.anchor = self.previous = None

    def _latent_caches(self, index, source):
        if source is None:
            return (None,) * (self.passes - 1)
        banks = self.caches.get(source)
        if banks is not None:
            return banks

        if self.torch:
            from transformers.cache_utils import DynamicCache, EncoderDecoderCache
            def empty_cache(original):
                if type(original) is DynamicCache:
                    # "dynamic_full" creates its physical layers lazily; the
                    # configured layout can instead mix sliding and SSM state.
                    config = None if original.layer_class_to_replicate else self.config
                    return DynamicCache(config=config, offloading=original.offloading,
                                        offload_only_non_sliding=getattr(original, "only_non_sliding", False))
                if type(original) is EncoderDecoderCache:
                    return EncoderDecoderCache(empty_cache(original.self_attention_cache),
                                               empty_cache(original.cross_attention_cache))
                raise RuntimeError(f"Unsupported recurrent Transformers cache {type(original).__name__}")
            physical = getattr(source, "self_attention_cache", source)
            slots = getattr(physical, "layers", ())
            if index < len(slots):
                slot = slots[index]
                if getattr(slot, "is_initialized", False) or getattr(slot, "has_previous_state", False):
                    raise RuntimeError("Recurrent depth requires a fresh Transformers prompt cache")
            extras = [empty_cache(source) for _ in range(self.passes - 1)]
        else:
            # Copy only fresh empty native state (including sliding-window and
            # quantization settings). An initialized prompt lacks its latent KVs.
            empty = getattr(source, "empty", None)
            if not (empty() if callable(empty) else getattr(source, "offset", None) == 0):
                raise RuntimeError("Recurrent depth requires a fresh native MLX layer cache")
            extras = [deepcopy(source) for _ in range(self.passes - 1)]
            if len({id(cache) for cache in [source, *extras]}) != self.passes:
                raise RuntimeError("Native MLX cache did not provide independent state")
        self.caches[source] = extras
        return extras

    def wrap(self, index, forward, block):
        try:
            signature = inspect.signature(forward)
        except (TypeError, ValueError) as exc:
            raise UnsupportedRecurrenceError(f"Opaque forward on {type(block).__name__}") from exc
        names = tuple(signature.parameters)
        cache_name = next((name for name in (
            "past_key_values", "past_key_value", "cache", "layer_past", "cache_params"
        ) if name in names), None)
        if not names or cache_name is None:
            raise UnsupportedRecurrenceError(f"Unsupported recurrent cache interface on {type(block).__name__}")
        hidden_name = names[0]

        @wraps(forward)
        def wrapped(*args, **kwargs):
            if self.replaying:
                return forward(*args, **kwargs)
            if self.cancelled and self.cancelled():
                raise InterruptedError("Pro recurrent generation cancelled")
            if index == self.start:
                self.calls.clear()
            if index != self.start + len(self.calls):
                raise RuntimeError("Language decoder did not visit the selected depth window in order")
            bound = signature.bind(*args, **kwargs)
            source = bound.arguments.get(cache_name)
            caches = self._latent_caches(index, source)
            h = bound.arguments[hidden_name]
            if index == self.start:
                self.anchor = h
            elif h is not self.previous:
                raise RuntimeError("Unsupported residual connection between recurrent decoder blocks")
            try:
                output = forward(*args, **kwargs)
            except BaseException:
                self.clear()
                raise
            self.previous = _hidden(output)
            # Retain only masks, positions and conditioning while replaying.
            del bound.arguments[hidden_name]
            self.calls.append((block, bound, hidden_name, cache_name, caches))
            if index + 1 != self.end:
                return output
            first = self.previous
            state = self.anchor.to(first.device) if self.torch else self.anchor
            self.replaying = True
            try:
                state = state + (first - state) / self.passes
                for step in range(self.passes - 1):
                    updated = state
                    for layer, call, hidden, key, banks in self.calls:
                        if self.cancelled and self.cancelled():
                            raise InterruptedError("Pro recurrent generation cancelled")
                        call.arguments[hidden] = updated
                        call.arguments[key] = banks[step]
                        updated = _hidden(layer(*call.args, **call.kwargs))
                    state = state + (updated - state) / self.passes
                result = 0.5 * first + 0.5 * state
                self.completed += 1
                return (result, *output[1:]) if isinstance(output, tuple) else result
            finally:
                self.replaying = False
                self.calls.clear()
                self.anchor = self.previous = None

        return wrapped


def _replace(stack, owner, name, value):
    old = getattr(owner, name)
    stack.callback(setattr, owner, name, old)
    setattr(owner, name, value)


def _scope_mlx_caches(stack, backend):
    if hasattr(backend, "_lossless_speedups"):
        # Native prefix snapshots contain only the ordinary physical layer slots.
        # Keep standard-request cache stores intact across a Pro stage.
        from core.prompt_reuse import ExactPrefixStore
        from core.vlm_prompt_reuse import NativeVLMCacheReuse
        flags = dict(backend._lossless_speedups, prompt_reuse=False,
                     persistent_cache=False, branch_prefill=False)
        _replace(stack, backend, "_lossless_speedups", flags)
        _replace(stack, backend, "kv_cache_manager", None)
        _replace(stack, backend, "_prompt_prefixes", ExactPrefixStore())
        _replace(stack, backend, "_vlm_prefixes", NativeVLMCacheReuse())
    mtp = getattr(backend, "_mtp", None)
    if mtp is not None and mtp.head is not None:
        # Speculative rejection would roll back only the physical cache.
        _replace(stack, mtp, "head", None)


@contextmanager
def _installed_depth(backend, passes, cancelled, *, verify=True):
    if type(passes) is not int or passes < 1:
        raise ValueError("Recurrent pass count must be a positive integer")
    if passes == 1:
        yield
        return
    from core.recurrent_depth import resolve_depth_window
    model = getattr(backend, "model", None)
    decoder, name, layers, torch = _decoder(model)
    start, end = resolve_depth_window(len(layers))
    window = _Window(start, end, passes, torch, getattr(decoder, "config", None), cancelled)
    with ExitStack() as stack:
        stack.callback(window.clear)
        if torch:
            if any(type(layer).__name__ == "MllamaCrossAttentionDecoderLayer" for layer in layers[start:end]):
                raise UnsupportedRecurrenceError("This window includes an optional Mllama vision-only block")
            if getattr(model, "training", False):
                raise UnsupportedRecurrenceError("Recurrent generation requires inference-mode Transformers weights")
            getter = getattr(model, "get_base_model", None)
            target = getter() if callable(getter) else model
            generation = getattr(target, "generation_config", None)
            if generation is not None:
                mode = generation.get_generation_mode()
                if mode not in ("greedy_search", "sample"):
                    raise UnsupportedRecurrenceError(f"Recurrent depth cannot reorder or roll back {mode} caches")
                implementation = getattr(generation, "cache_implementation", None)
                if implementation not in (None, "dynamic", "dynamic_full", "offloaded"):
                    raise UnsupportedRecurrenceError(f"Recurrent depth has no per-pass {implementation} cache")
            for i in range(start, end):
                block = layers[i]
                # Preserve Accelerate's dispatched forward and module hooks.
                original = block.forward
                wrapped = window.wrap(i, original, block)
                if "forward" in vars(block):
                    stack.callback(setattr, block, "forward", original)
                else:
                    stack.callback(delattr, block, "forward")
                block.forward = wrapped
        else:
            import mlx.nn as nn
            class RecurrentBlock(nn.Module):
                def __init__(self, index, original):
                    super().__init__()
                    self.original = original
                    self.evaluate = window.wrap(index, original.__call__, original)

                def __getattr__(self, attribute):
                    try:
                        return super().__getattr__(attribute)
                    except AttributeError:
                        original = self.get("original")
                        if original is None:
                            raise
                        return getattr(original, attribute)

                def __call__(self, *args, **kwargs):
                    return self.evaluate(*args, **kwargs)

            _scope_mlx_caches(stack, backend)
            scoped_layers = list(layers)
            for i in range(start, end):
                scoped_layers[i] = RecurrentBlock(i, layers[i])
            _replace(stack, decoder, name, scoped_layers)
        yield
        if window.completed:
            from core.recurrent_depth import record_depth_execution
            record_depth_execution(executed=True, actual_passes=passes, window=[start, end])
        elif verify and not (cancelled and cancelled()):
            raise RuntimeError("Generation did not execute the installed recurrent depth window")


@contextmanager
def python_depth_scope(backend, passes, cancelled=None):
    """Own one Pro stage and keep MLX arrays on their persistent native thread."""
    owner = getattr(backend, "_mlx_owner", None)
    if type(passes) is int and passes == 1:
        yield
        return
    if owner is None:
        from core.native_speed import runtime_lock
        with runtime_lock(backend), _installed_depth(backend, passes, cancelled):
            yield
        return

    # The UI dispatches many independent calls during a stage. Installing
    # layers across idle periods on the owner queue would leak them to unrelated
    # tasks. Install only while this request runs, inside the native RLock.
    from core.native_speed import runtime_lock
    def preflight():
        with runtime_lock(backend), _installed_depth(backend, passes, cancelled, verify=False):
            pass
    owner.call(preflight)
    active = ContextVar("mlx_recurrent_stage", default=False)
    token = active.set(True)
    native_branches = backend.generate_branches
    native_stream = backend.stream_generate_tokens

    def owned_branches(*args, **kwargs):
        with runtime_lock(backend), _installed_depth(backend, passes, cancelled):
            return native_branches(*args, **kwargs)

    @wraps(native_branches)
    def branches(*args, **kwargs):
        if not active.get():
            return native_branches(*args, **kwargs)
        return owner.call(owned_branches, *args, **kwargs)

    def owned_stream(*args, **kwargs):
        if "api_speedups" in kwargs:
            # The public API can re-enable prefix reuse inside the stream.
            # Its physical-layer snapshots cannot restore latent caches.
            kwargs["api_speedups"] = dict(kwargs["api_speedups"] or {},
                                          prompt_reuse=False, speculative_mode="none")
        with runtime_lock(backend), _installed_depth(backend, passes, cancelled):
            yield from native_stream(*args, **kwargs)

    @wraps(native_stream)
    def stream(*args, **kwargs):
        if not active.get():
            yield from native_stream(*args, **kwargs)
            return
        yield from owner.stream(owned_stream, *args, **kwargs)

    with ExitStack() as stack:
        stack.callback(active.reset, token)
        for name, method in (("generate_branches", branches), ("stream_generate_tokens", stream)):
            if name in vars(backend):
                stack.callback(setattr, backend, name, getattr(backend, name))
            else:
                stack.callback(delattr, backend, name)
            setattr(backend, name, method)
        yield
