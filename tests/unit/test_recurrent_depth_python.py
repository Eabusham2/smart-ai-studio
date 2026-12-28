"""Tiny, randomly initialized native decoders; these tests never fetch weights."""
import os
from types import SimpleNamespace

import pytest

from core.recurrent_depth import UnsupportedRecurrenceError, resolve_depth_window
from core.recurrent_depth_python import python_depth_scope


local_model = pytest.mark.skipif(os.getenv("GITHUB_ACTIONS") == "true",
                                 reason="Real decoder validation is local only")


def _torch_llama():
    torch = pytest.importorskip("torch")
    hf = pytest.importorskip("transformers")
    torch.manual_seed(71)
    config = hf.LlamaConfig(num_hidden_layers=8, num_attention_heads=2, num_key_value_heads=1,
                            hidden_size=16, intermediate_size=24, vocab_size=32)
    return torch, hf.LlamaForCausalLM(config).eval()


@local_model
def test_torch_recurrent_logits_match_explicit_window_and_cached_decode():
    torch, model = _torch_llama()
    from transformers import DynamicCache
    from transformers.masking_utils import create_causal_mask

    ids = torch.tensor([[1, 7, 2, 9]])
    backend = SimpleNamespace(model=model)
    decoder = model.model
    start, end = resolve_depth_window(len(decoder.layers))
    passes = 3
    with torch.inference_mode():
        native = model(ids, use_cache=False).logits
        with python_depth_scope(backend, 1):
            assert torch.equal(native, model(ids, use_cache=False).logits)

        h = decoder.embed_tokens(ids)
        pos = torch.arange(ids.shape[1])[None, :]
        kwargs = dict(position_ids=pos, position_embeddings=decoder.rotary_emb(h, pos),
                      attention_mask=create_causal_mask(config=model.config, inputs_embeds=h,
                                                        attention_mask=None, past_key_values=None,
                                                        position_ids=pos))
        for layer in decoder.layers[:start]:
            h = layer(h, **kwargs)
        for step in range(passes):
            updated = h
            for layer in decoder.layers[start:end]:
                updated = layer(updated, **kwargs)
            if step == 0:
                anchor = updated
            h = h + (updated - h) / passes
        h = (h + anchor) * 0.5
        for layer in decoder.layers[end:]:
            h = layer(h, **kwargs)
        expected = model.lm_head(decoder.norm(h))

        calls = []
        hook = decoder.layers[start].register_forward_pre_hook(lambda layer, args: calls.append(id(layer)))
        try:
            with python_depth_scope(backend, passes):
                full = model(ids, use_cache=False).logits
                assert calls == [id(decoder.layers[start])] * passes
                cache = DynamicCache(config=model.config)
                model(ids[:, :-1], past_key_values=cache)
                token = model(ids[:, -1:], past_key_values=cache).logits
                for slot in cache.layers:
                    assert slot.get_seq_length() == ids.shape[1]
                generated = model.generate(ids, do_sample=False, max_new_tokens=2,
                                           eos_token_id=None, pad_token_id=0)
                assert generated.shape[1] == ids.shape[1] + 2
        finally:
            hook.remove()
        torch.testing.assert_close(expected, full)
        torch.testing.assert_close(full[:, -1], token[:, -1])
        assert not torch.allclose(full, native)
        assert torch.equal(native, model(ids, use_cache=False).logits)
        assert "forward" not in vars(decoder.layers[start])


@local_model
def test_cancelled_torch_replay_restores_model():
    torch, model = _torch_llama()
    ids = torch.tensor([[1, 4, 2]])
    generation = model.generation_config
    checks = 0
    def cancelled():
        nonlocal checks
        checks += 1
        return checks >= 3

    with torch.inference_mode():
        normal = model(ids).logits
        with pytest.raises(InterruptedError), python_depth_scope(SimpleNamespace(model=model), 4, cancelled):
            model(ids)
        assert model.generation_config is generation
        assert torch.equal(normal, model(ids).logits)


@local_model
@pytest.mark.parametrize("kind", ["quantized_llama", "qwen35_hybrid", "gemma3_vision_language", "qwen35_vision_language"])
def test_mlx_native_cached_and_full_context_match(kind):
    mx = pytest.importorskip("mlx.core")
    mx.random.seed(73)
    dims = dict(num_hidden_layers=8, num_attention_heads=2, num_key_value_heads=1,
                hidden_size=64, intermediate_size=96, vocab_size=64, rms_norm_eps=1e-5)
    if kind == "quantized_llama":
        llama = pytest.importorskip("mlx_lm.models.llama")
        import mlx.nn as nn
        model = llama.Model(llama.ModelArgs(model_type="llama", **dims))
        nn.quantize(model, group_size=32, bits=4)
        q = model.model.layers[3].self_attn.q_proj
        assert isinstance(q, nn.QuantizedLinear)
    elif kind == "qwen35_hybrid":
        qwen = pytest.importorskip("mlx_lm.models.qwen3_5")
        model = qwen.TextModel(qwen.TextModelArgs(model_type="qwen3_5", **dims, linear_num_value_heads=2,
                               linear_num_key_heads=1, linear_key_head_dim=32, linear_value_head_dim=32))
    elif kind == "qwen35_vision_language":
        language = pytest.importorskip("mlx_vlm.models.qwen3_5.language")
        config = language.TextConfig(model_type="qwen3_5", **dims, head_dim=32,
                                     max_position_embeddings=256, linear_num_value_heads=2,
                                     linear_num_key_heads=1, linear_key_head_dim=32,
                                     linear_value_head_dim=32, linear_conv_kernel_dim=4,
                                     rope_parameters=dict(type="default", mrope_section=[1, 1, 2],
                                                          rope_theta=100000, partial_rotary_factor=0.25))
        model = language.LanguageModel(config, config=SimpleNamespace(
            vision_config=SimpleNamespace(spatial_merge_size=2), image_token_id=62, video_token_id=63))
    else:
        gemma = pytest.importorskip("mlx_vlm.models.gemma3.language")
        model = gemma.LanguageModel(gemma.TextConfig(model_type="gemma3_text", **dims,
                                                     head_dim=32, sliding_window_pattern=2))
    # Exercise the actual language module through the VLM-style outer owner.
    backend = SimpleNamespace(model=SimpleNamespace(language_model=model) if "vision" in kind else model)
    def forward(ids, cache=None):
        kwargs = {}
        if kind == "qwen35_vision_language":
            offset = cache[model.model.fa_idx].offset if cache else 0
            pos = mx.arange(offset, offset + len(ids))[None, None, :]
            kwargs["position_ids"] = mx.broadcast_to(pos, (3, 1, len(ids)))
        value = model(mx.array([ids]), cache=cache, **kwargs)
        return getattr(value, "logits", value)

    layers = model.model.layers
    ordinary = forward([1, 2, 3, 4])
    with python_depth_scope(backend, 3):
        full = forward([1, 2, 3, 4])
        cache = model.make_cache()
        mx.eval(forward([1, 2, 3], cache))
        token = forward([4], cache)
        assert mx.allclose(full[:, -1], token[:, -1], rtol=1e-4, atol=2e-5).item()
        assert not mx.allclose(full, ordinary).item()
    assert model.model.layers is layers
    assert mx.array_equal(ordinary, forward([1, 2, 3, 4])).item()


def test_unknown_decoder_fails_before_generation():
    with pytest.raises(UnsupportedRecurrenceError), python_depth_scope(SimpleNamespace(model=object()), 2):
        pytest.fail("Unsupported stage yielded")


@local_model
def test_mlx_owner_restores_model_between_calls_and_on_generator_close():
    import threading
    mx = pytest.importorskip("mlx.core")
    llama = pytest.importorskip("mlx_lm.models.llama")
    from core.mlx_thread_owner import MLXThreadOwner

    owner = MLXThreadOwner()
    try:
        class Backend:
            _mlx_owner = owner

            def evaluate(self):
                assert owner.is_owner()
                result = self.model(mx.array([[1, 2, 3]]))
                return tuple(result[0, -1].tolist())

            def generate_branches(self):
                return owner.call(self.evaluate)

            def stream_generate_tokens(self):
                yield from owner.stream(lambda: iter([self.evaluate(), self.evaluate()]))

        backend = Backend()
        backend.model = owner.call(lambda: llama.Model(llama.ModelArgs(
            model_type="llama", hidden_size=32, num_attention_heads=2, num_key_value_heads=1,
            intermediate_size=48, vocab_size=32, num_hidden_layers=8, rms_norm_eps=1e-5)))
        ordinary = backend.generate_branches()
        with python_depth_scope(backend, 3):
            refined = backend.generate_branches()
            assert refined != ordinary
            # A call originating outside the scoped request gets the ordinary graph.
            concurrent = []
            other = threading.Thread(target=lambda: concurrent.append(backend.generate_branches()))
            other.start()
            other.join(10)
            assert concurrent == [ordinary]
            stream = backend.stream_generate_tokens()
            assert next(stream) == refined
            stream.close()
            assert owner.call(backend.evaluate) == ordinary
        assert "generate_branches" not in vars(backend)
        assert "stream_generate_tokens" not in vars(backend)
        assert backend.generate_branches() == ordinary
    finally:
        owner.shutdown()
