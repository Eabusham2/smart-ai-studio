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
from weakref import WeakKeyDictionary, ref

from core.recurrent_depth import UnsupportedRecurrenceError


# These decoders thread the residual stream through ordinary language blocks.
# Cross-layer KV producers/consumers use a layer-indexed native dependency map.
# Other skip tapes or global state need a dedicated adapter. Merely finding an attribute named "layers" is insufficient.
_TORCH_FAMILIES = frozenset("""
    bart bitnet cohere cohere2 deepseek_v2 deepseek_v3 gemma gemma2 gemma3 gemma3n gemma4
    glm glm4 glm4_moe gpt2 gpt_neox gpt_neo gptj starcoder2 granite granitemoe llama mistral mixtral
    mllama olmo olmo2 opt phi phi3 qwen2 qwen2_moe qwen2_vl qwen2_5_vl
    qwen3 qwen3_moe qwen3_next qwen3_5 qwen3_5_moe qwen3_vl qwen3_vl_moe
    t5 whisper
""".split())
_MLX_FAMILIES = frozenset("""
    bitnet deepseek deepseek_v2 deepseek_v3 gemma gemma2 gemma3 gemma3_text gemma3n gemma4 gemma4_text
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


class _MllamaCrossCache:
    """Mllama tests sequence length without specifying its cross-attention slot."""
    def __init__(self, cache, layer):
        self.cache, self.layer = cache, layer

    def get_seq_length(self, layer_idx=None):
        return self.cache.get_seq_length(self.layer if layer_idx is None else layer_idx)

    def __getattr__(self, name):
        return getattr(self.cache, name)


class _SharedReadKV:
    """Read a Gemma3n producer's KV with the query chunk's starting position."""
    def __init__(self, cache, length):
        self.cache = cache
        self.offset = cache.offset - length

    def __getattr__(self, name):
        return getattr(self.cache, name)


class _Window:
    def __init__(self, start, end, passes, torch, config, cancelled, *, shared_sources=None, shared_cache_reads=False):
        self.start, self.end, self.passes = start, end, passes
        self.torch, self.config, self.cancelled = torch, config, cancelled
        # Let generator close/OOM recovery release the latent KVs immediately,
        # including when a later candidate starts in the same stage.
        self.caches = WeakKeyDictionary()
        self.convertible = WeakKeyDictionary()
        self.shared_sources = shared_sources or {}
        self.shared_cache_reads = shared_cache_reads
        self.exported = {}
        self.calls = []
        self.completed = 0
        self.replaying = False
        self.active_indices = None

    def clear(self):
        self.calls.clear()
        for cache, method in list(self.convertible.items()):
            if vars(cache).get("to_quantized") is method:
                del cache.to_quantized
        self.convertible.clear()
        self.caches.clear()
        self.exported.clear()
        self.anchor = self.previous = None

    def _latent_caches(self, index, source):
        if source is None:
            return (None,) * (self.passes - 1)
        banks = self.caches.get(source)
        if banks is not None:
            return banks

        if self.torch:
            from transformers.cache_utils import DynamicCache, EncoderDecoderCache, StaticCache
            def empty_cache(original):
                if type(original) is DynamicCache:
                    # "dynamic_full" creates its physical layers lazily; the
                    # configured layout can instead mix sliding and SSM state.
                    config = None if original.layer_class_to_replicate else self.config
                    return DynamicCache(config=config, offloading=original.offloading,
                                        offload_only_non_sliding=getattr(original, "only_non_sliding", False))
                if type(original) is StaticCache:
                    # Hybrid caches can mix bounded sliding slots, full slots, and
                    # GDN state which has no max_cache_len attribute.
                    length = max((getattr(layer, "max_cache_len", 0) for layer in original.layers), default=0)
                    if length <= 0:
                        raise UnsupportedRecurrenceError("No addressable attention slots in static cache")
                    return StaticCache(self.config, max_cache_len=length, offloading=original.offloading,
                                       offload_only_non_sliding=getattr(original, "only_non_sliding", True))
                if type(original) is EncoderDecoderCache:
                    return EncoderDecoderCache(empty_cache(original.self_attention_cache),
                                               empty_cache(original.cross_attention_cache))
                raise RuntimeError(f"Unsupported recurrent Transformers cache {type(original).__name__}")
            physical = getattr(source, "self_attention_cache", source)
            slots = getattr(physical, "layers", ())
            if index < len(slots):
                slot = slots[index]
                length = getattr(slot, "get_seq_length", None)
                if (callable(length) and length() > 0) or getattr(slot, "has_previous_state", False):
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
        if not self.torch and type(source).__module__ == "mlx_lm.models.cache" and type(source).__name__ == "KVCache":
            self._follow_mlx_quantization(source)
        return extras

    def _follow_mlx_quantization(self, cache):
        # mlx_lm.generate replaces each physical KVCache when it reaches the
        # configured quantization threshold. Convert corresponding latent KVs
        # at that same token boundary, using their own contents and quantizer.
        if "to_quantized" in vars(cache):
            raise UnsupportedRecurrenceError("Custom MLX cache conversion cannot preserve latent history")
        cache_ref = ref(cache)
        convert = type(cache).to_quantized

        def quantize(*args, **kwargs):
            original = cache_ref()
            converted = convert(original, *args, **kwargs)
            self.caches[converted] = [bank.to_quantized(*args, **kwargs) for bank in self.caches[original]]
            return converted

        cache.to_quantized = quantize
        self.convertible[cache] = quantize

    def _replay_pass(self, updated, step):
        exports = {}
        for idx, layer, call, hidden, key, original_cache, banks in self.calls:
            if self.cancelled and self.cancelled():
                raise InterruptedError("Pro recurrent generation cancelled")
            call.arguments[hidden] = updated
            latent = banks[step]
            if key is not None:
                if self.torch and latent is not None and type(layer).__name__ == "MllamaCrossAttentionDecoderLayer":
                    call.arguments[key] = _MllamaCrossCache(latent, idx)
                else:
                    call.arguments[key] = self.read_cache(idx, latent, updated)
            if self.torch and hasattr(original_cache, "shared_layers"):
                if not hasattr(latent, "shared_layers"):
                    latent.shared_layers = {}
                # Gemma3n/4 borrow the latest KV by layer type. A
                # producer outside the loop is a read-only input.
                for producer, kv in original_cache.shared_layers.items():
                    if producer < self.start:
                        latent.shared_layers[producer] = kv
            producer = self.shared_sources.get(idx)
            if producer in exports and "shared_kv" in call.arguments:
                call.arguments["shared_kv"], call.arguments["offset"] = exports[producer]
            value = layer(*call.args, **call.kwargs)
            updated = _hidden(value)
            if idx in self.shared_sources.values():
                exports[idx] = value[1:] if "shared_kv" in call.arguments else latent
            if self.torch and step == self.passes - 2 and hasattr(latent, "shared_layers"):
                for producer, kv in latent.shared_layers.items():
                    if self.start <= producer < self.end:
                        original_cache.shared_layers[producer] = kv
        self.exported = exports
        return updated

    def read_cache(self, index, cache, hidden):
        if self.shared_cache_reads and index in self.shared_sources and cache is not None:
            # The producer has already appended this chunk when the borrowing
            # layer runs. RoPE still positions the query at the chunk start.
            return _SharedReadKV(cache, hidden.shape[-2])
        return cache

    def wrap(self, index, forward, block, *, cacheless=False):
        try:
            signature = inspect.signature(forward)
        except (TypeError, ValueError) as exc:
            raise UnsupportedRecurrenceError(f"Opaque forward on {type(block).__name__}") from exc
        names = tuple(signature.parameters)
        cache_name = next((name for name in (
            "past_key_values", "past_key_value", "cache", "layer_past", "cache_params"
        ) if name in names), None)
        if not names or (cache_name is None and not cacheless):
            raise UnsupportedRecurrenceError(f"Unsupported recurrent cache interface on {type(block).__name__}")
        hidden_name = names[0]

        @wraps(forward)
        def wrapped(*args, **kwargs):
            if self.replaying or (self.active_indices is not None and index not in self.active_indices):
                return forward(*args, **kwargs)
            if self.cancelled and self.cancelled():
                raise InterruptedError("Pro recurrent generation cancelled")
            if index == self.start:
                self.calls.clear()
                self.exported.clear()
            expected = (self.active_indices[len(self.calls)] if self.active_indices is not None
                        else self.start + len(self.calls))
            if index != expected:
                raise RuntimeError("Language decoder did not visit the selected depth window in order")
            bound = signature.bind(*args, **kwargs)
            source = bound.arguments.get(cache_name)
            producer = self.shared_sources.get(index, index)
            if not self.torch and producer < self.start:
                # MLX Gemma3n borrows the physical producer cache for readers;
                # upstream of the loop its prefix was computed only once.
                caches = (source,) * (self.passes - 1)
            else:
                caches = self._latent_caches(index, source)
            h = bound.arguments[hidden_name]
            if index == self.start:
                self.anchor = h
            elif h is not self.previous:
                raise RuntimeError("Unsupported residual connection between recurrent decoder blocks")
            if cache_name is not None:
                bound.arguments[cache_name] = self.read_cache(index, source, h)
            try:
                output = forward(*bound.args, **bound.kwargs)
            except BaseException:
                self.clear()
                raise
            self.previous = _hidden(output)
            # Retain only masks, positions and conditioning while replaying.
            del bound.arguments[hidden_name]
            self.calls.append((index, block, bound, hidden_name, cache_name, source, caches))
            if index + 1 != self.end:
                return output
            first = self.previous
            state = self.anchor.to(first.device) if self.torch else self.anchor
            self.replaying = True
            try:
                state = state + (first - state) / self.passes
                for step in range(self.passes - 1):
                    updated = self._replay_pass(state, step)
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


def _method(stack, owner, name, value):
    """Restore both value and instance-vs-class ownership after cancellation."""
    if name in vars(owner):
        stack.callback(setattr, owner, name, getattr(owner, name))
    else:
        stack.callback(delattr, owner, name)
    setattr(owner, name, value)


def _scope_torch_generation(stack, target, window):
    if not hasattr(target, "generation_config"):
        return
    custom_reorder = hasattr(target, "_reorder_cache")
    def reorder(cache, indices):
        if custom_reorder:
            raise UnsupportedRecurrenceError("This model uses a custom beam-cache layout")
        cache.reorder_cache(indices)
        for bank in window.caches.get(cache, ()):
            bank.reorder_cache(indices)
        return cache
    _method(stack, target, "_reorder_cache", reorder)

    if hasattr(target, "_valid_auto_compile_criteria"):
        # A captured static graph could retain these request-local wrappers
        # after they are removed. Use eager generation inside this scope.
        _method(stack, target, "_valid_auto_compile_criteria", lambda *args, **kwargs: False)
    if hasattr(target, "_prepare_static_cache"):
        prepare = target._prepare_static_cache
        def fresh(*args, **kwargs):
            # The ordinary generation cache belongs to the unrolled model.
            # Isolate it even between two static generations in this stage.
            with ExitStack() as temporary:
                _method(temporary, target, "_cache", None)
                return prepare(*args, **kwargs)
        _method(stack, target, "_prepare_static_cache", fresh)


def _install_blocks(stack, decoder, name, layers, torch, window, *, cacheless=False):
    def evaluate(i, block, forward):
        if window.active_indices is not None or window.start <= i < window.end:
            return window.wrap(i, forward, block, cacheless=cacheless)
        # MLX Gemma readers beyond the repeated window must see the last
        # execution of the shared producer. The native outer loop otherwise
        # retained only its first-pass KV tuple or cache reference.
        source = window.shared_sources[i]
        signature = inspect.signature(forward)
        @wraps(forward)
        def consume(*args, **kwargs):
            call = signature.bind(*args, **kwargs)
            if "shared_kv" in signature.parameters:
                call.arguments["shared_kv"], call.arguments["offset"] = window.exported[source]
            else:
                original = call.arguments.get("cache")
                cache = window.exported[source] if window.start <= source < window.end else original
                call.arguments["cache"] = window.read_cache(i, cache, next(iter(call.arguments.values())))
            return forward(*call.args, **call.kwargs)
        return consume

    indices = list(range(len(layers))) if window.active_indices is not None else list(range(window.start, window.end))
    indices.extend(i for i, source in window.shared_sources.items()
                   if not window.start <= i < window.end and
                   (window.shared_cache_reads or window.start <= source < window.end))
    if torch:
        for i in indices:
            block = layers[i]
            _method(stack, block, "forward", evaluate(i, block, block.forward))
        return
    import mlx.nn as nn
    class RecurrentBlock(nn.Module):
        def __init__(self, i, block):
            super().__init__()
            self.original = block
            self.evaluate = evaluate(i, block, block.__call__)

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

    scoped = list(layers)
    for i in indices:
        scoped[i] = RecurrentBlock(i, layers[i])
    _replace(stack, decoder, name, scoped)


def _scope_mllama_layout(stack, decoder, layers, window):
    from core.recurrent_depth import resolve_depth_window
    window.active_indices = list(range(window.start, window.end))
    cross = set(decoder.cross_attention_layers)
    signature = inspect.signature(decoder.forward)

    def select_active(module, args, kwargs):
        bound = signature.bind(*args, **kwargs)
        cache = bound.arguments.get("past_key_values")
        has_images = bound.arguments.get("cross_attention_states") is not None
        active = [i for i in range(len(layers)) if i not in cross or has_images or
                  (cache is not None and cache.get_seq_length(i) > 0)]
        left, right = resolve_depth_window(len(active))
        window.active_indices = active[left:right]
        window.start, window.end = window.active_indices[0], window.active_indices[-1] + 1

    hook = decoder.register_forward_pre_hook(select_active, with_kwargs=True)
    stack.callback(hook.remove)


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
def _installed_depth(backend, passes, cancelled, *, verify=True, report=None, require_vision=False):
    if type(passes) is not int or passes < 1:
        raise ValueError("Recurrent pass count must be a positive integer")
    if passes == 1:
        yield
        return
    from core.recurrent_depth import resolve_depth_window
    model = getattr(backend, "model", None)
    decoder, name, layers, torch = _decoder(model)
    start, end = resolve_depth_window(len(layers))
    sources = getattr(decoder, "previous_kvs", None) if not torch else None
    cache_reads = type(decoder).__module__ == "mlx_lm.models.gemma3n"
    if cache_reads:
        sources = decoder.layer_idx_to_cache_idx
    shared = {i: src for i, src in enumerate(sources or ()) if i != src}
    window = _Window(start, end, passes, torch, getattr(decoder, "config", None), cancelled,
                     shared_sources=shared, shared_cache_reads=cache_reads)
    with ExitStack() as stack:
        stack.callback(window.clear)
        if torch:
            if type(decoder).__name__ == "MllamaTextModel":
                _scope_mllama_layout(stack, decoder, layers, window)
            if getattr(model, "training", False):
                raise UnsupportedRecurrenceError("Recurrent generation requires inference-mode Transformers weights")
            getter = getattr(model, "get_base_model", None)
            target = getter() if callable(getter) else model
            generation = getattr(target, "generation_config", None)
            if generation is not None:
                mode = generation.get_generation_mode()
                if mode not in ("greedy_search", "sample", "beam_search", "beam_sample"):
                    raise UnsupportedRecurrenceError(f"Recurrent depth cannot reorder or roll back {mode} caches")
                implementation = getattr(generation, "cache_implementation", None)
                if implementation not in (None, "dynamic", "dynamic_full", "offloaded", "static",
                                           "offloaded_static", "hybrid", "sliding_window"):
                    raise UnsupportedRecurrenceError(f"Recurrent depth has no per-pass {implementation} cache")
            _scope_torch_generation(stack, target, window)
        else:
            _scope_mlx_caches(stack, backend)
        _install_blocks(stack, decoder, name, layers, torch, window)
        from core.recurrent_depth_vision import install_vision_depth
        vision = install_vision_depth(stack, model, passes, cancelled)
        if require_vision and vision is None:
            raise UnsupportedRecurrenceError("This visual tower has no supported recurrent block layout")
        yield
        if require_vision and not vision.completed:
            raise RuntimeError("Media review did not evaluate the recurrent visual tower")
        if window.completed:
            from core.recurrent_depth import record_depth_execution
            facts = dict(executed=True, actual_passes=passes, window=[window.start, window.end])
            if window.active_indices is not None:
                facts["layer_indices"] = list(window.active_indices)
            if vision is not None and vision.completed:
                facts["vision"] = dict(status="completed", executed=True, actual_passes=passes,
                                       window=[vision.start, vision.end])
            if report is not None:
                report.update(facts)
            record_depth_execution(**facts)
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
