"""Local numerical checks on native caches, beams, and real vision towers.

No pretrained parameters are needed. Hosted CI must not run model inference.
"""
import os
from contextlib import ExitStack
from types import SimpleNamespace

import pytest

from core.recurrent_depth_python import python_depth_scope
from core.recurrent_depth_vision import install_vision_depth


local_model = pytest.mark.skipif(os.getenv("GITHUB_ACTIONS") == "true", reason="Local native inference only")


def _torch_gemma():
    hf = pytest.importorskip("transformers")
    cfg = hf.Gemma4TextConfig(
        num_hidden_layers=8, hidden_size=32, intermediate_size=48, num_attention_heads=2,
        head_dim=16, global_head_dim=16, num_key_value_heads=1, num_global_key_value_heads=1,
        vocab_size=64, vocab_size_per_layer_input=64, hidden_size_per_layer_input=8,
        sliding_window=3, layer_types=["sliding_attention", "full_attention"] * 4,
        num_kv_shared_layers=4, pad_token_id=0, eos_token_id=2, max_position_embeddings=64,
    )
    return hf.Gemma4ForCausalLM(cfg).eval()


@local_model
@pytest.mark.parametrize("static", [False, True])
def test_shared_kv_gemma4_sliding_full_vs_incremental_and_beams(static):
    torch = pytest.importorskip("torch")
    from transformers import DynamicCache, StaticCache
    torch.manual_seed(124)
    model = _torch_gemma()
    ids = torch.tensor([[1, 4, 12, 22, 36, 8]])
    create_cache = (lambda: StaticCache(model.config, max_cache_len=12)) if static else (lambda: DynamicCache(config=model.config))
    original_cache = object()
    model._cache = original_cache
    count = []
    hook = model.model.layers[3].register_forward_pre_hook(lambda layer, args: count.append(id(layer)))
    with torch.inference_mode():
        baseline = model(ids, past_key_values=create_cache()).logits
        try:
            with python_depth_scope(SimpleNamespace(model=model), 3):
                count.clear()
                expected = model(ids, past_key_values=create_cache()).logits
                assert count == [id(model.model.layers[3])] * 3
                cache = create_cache()
                for i in range(ids.shape[1]):
                    logits = model(ids[:, i:i+1], past_key_values=cache).logits
                    torch.testing.assert_close(logits[:, 0], expected[:, i], atol=4e-5, rtol=1e-4)
                opts = dict(max_new_tokens=4, num_beams=3, do_sample=False, eos_token_id=None,
                            pad_token_id=0, return_dict_in_generate=True, output_scores=True)
                # The prefix-only reference recomputes every beam independently.
                # Gemma requires a KV carrier even for full-prefix shared layers;
                # compare against an independent full-prefix beam reorder below.
                gen = model.generate(ids, cache_implementation="static" if static else "dynamic", **opts)
                assert gen.sequences.shape[-1] == ids.shape[-1] + 4
                beam_ids = torch.cat([ids, ids.flip(1)], 0)
                cache = create_cache()
                model(beam_ids, past_key_values=cache)
                next_ids = torch.tensor([[9], [3], [7]])
                beam_idx = torch.tensor([1, 0, 1])
                model._reorder_cache(cache, beam_idx)
                reordered = model(next_ids, past_key_values=cache).logits
                reference = model(torch.cat([beam_ids[beam_idx], next_ids], 1), past_key_values=create_cache()).logits
                torch.testing.assert_close(reordered[:, 0], reference[:, -1], atol=4e-5, rtol=1e-4)
        finally:
            hook.remove()
        assert model._cache is original_cache
        assert "_reorder_cache" not in vars(model)
        assert not torch.equal(expected, baseline)
        assert torch.equal(baseline, model(ids, past_key_values=create_cache()).logits)


@local_model
def test_mlx_gemma4_pass_local_shared_kv_cache_and_downstream_readers():
    mx = pytest.importorskip("mlx.core")
    gemma = pytest.importorskip("mlx_lm.models.gemma4_text")
    cfg = gemma.ModelArgs(num_hidden_layers=8, hidden_size=32, intermediate_size=48,
                          head_dim=16, global_head_dim=16, num_attention_heads=2,
                          num_key_value_heads=1, vocab_size=64, vocab_size_per_layer_input=64,
                          sliding_window=4, sliding_window_pattern=2, num_kv_shared_layers=4,
                          hidden_size_per_layer_input=8)
    model = gemma.Model(cfg)
    ids = mx.array([[1, 4, 12, 22, 36, 8]])
    ordinary = model(ids)
    with python_depth_scope(SimpleNamespace(model=model), 3):
        full = model(ids, cache=model.make_cache())
        cache = model.make_cache()
        for i in range(ids.shape[1]):
            single = model(ids[:, i:i+1], cache=cache)
            assert mx.allclose(full[:, i], single[:, 0], rtol=1e-4, atol=2e-5).item()
    assert not mx.allclose(full, ordinary).item()
    assert mx.array_equal(model(ids), ordinary).item()


@local_model
def test_torch_clip_vision_pixels_match_explicit_recurrent_reference_and_restore():
    torch = pytest.importorskip("torch")
    from transformers import CLIPVisionModel, CLIPVisionConfig
    torch.manual_seed(31)
    tower = CLIPVisionModel(CLIPVisionConfig(num_hidden_layers=8, hidden_size=32, intermediate_size=48,
        num_attention_heads=4, image_size=8, patch_size=2)).eval()
    image = torch.randn(2, 3, 8, 8)
    with torch.inference_mode():
        model = tower.vision_model
        h = model.pre_layrnorm(model.embeddings(image))
        layers = model.encoder.layers
        for layer in layers[:3]:
            h = layer(h, None)
        for step in range(3):
            y = layers[4](layers[3](h, None), None)
            if not step:
                first = y
            h = h + (y - h) / 3
        h = (first + h) * 0.5
        for layer in layers[5:]:
            h = layer(h, None)
        raw = tower(image).last_hidden_state
        with ExitStack() as stack:
            window = install_vision_depth(stack, SimpleNamespace(vision_tower=tower), 3, None)
            actual = tower(image).last_hidden_state
            assert window.completed == 1
            torch.testing.assert_close(actual, h)
            assert not torch.equal(raw, actual)
        assert torch.equal(raw, tower(image).last_hidden_state)
        assert "forward" not in vars(layers[3])


@local_model
def test_bonsai_qwen35_vision_tower_native_pixels_and_language_scope():
    mx = pytest.importorskip("mlx.core")
    from mlx_vlm.models.qwen3_5 import VisionConfig, VisionModel
    from mlx_lm.models.llama import Model, ModelArgs
    cfg = VisionConfig(depth=8, hidden_size=32, num_heads=4, intermediate_size=48,
                       out_hidden_size=32, patch_size=2, temporal_patch_size=1, spatial_merge_size=2,
                       num_position_embeddings=16, image_size=8)
    tower = VisionModel(cfg)
    lang = Model(ModelArgs(model_type="llama", num_hidden_layers=4, hidden_size=32,
                           num_attention_heads=2, num_key_value_heads=1, intermediate_size=48,
                           vocab_size=64, rms_norm_eps=1e-5))
    pixels = mx.random.normal((16, 3*2*2))
    grid = mx.array([[1, 4, 4]])
    tokens = mx.array([[1, 3, 4]])
    original = tower.blocks
    normal, _ = tower(pixels, grid)
    owner = SimpleNamespace(vision_tower=tower, language_model=lang)
    from core.recurrent_depth import _REPORT
    report = {}
    tok = _REPORT.set(report)
    try:
        with python_depth_scope(SimpleNamespace(model=owner), 3):
            changed, _ = tower(pixels, grid)
            lang(tokens)
        assert report["vision"] == dict(status="completed", executed=True, actual_passes=3, window=[3, 5])
        assert tower.blocks is original
        assert not mx.allclose(normal, changed).item()
        assert mx.array_equal(normal, tower(pixels, grid)[0]).item()
        with ExitStack() as stack:
            install_vision_depth(stack, owner, 3, lambda: True)
            with pytest.raises(InterruptedError):
                tower(pixels, grid)
        assert tower.blocks is original
    finally:
        _REPORT.reset(tok)


@local_model
def test_musicgen_decoder_reuses_weights_with_independent_cross_attention_caches():
    torch = pytest.importorskip("torch")
    from transformers import MusicgenDecoderConfig, MusicgenForCausalLM
    from core.recurrent_depth_audio import autoregressive_audio_scope
    torch.manual_seed(921)
    model = MusicgenForCausalLM(MusicgenDecoderConfig(
        num_hidden_layers=8, hidden_size=24, num_attention_heads=3, ffn_dim=40,
        vocab_size=32, num_codebooks=2, pad_token_id=31, bos_token_id=31,
        max_position_embeddings=32, dropout=0, attention_dropout=0, layerdrop=0)).eval()
    engine = SimpleNamespace(model=SimpleNamespace(model=model), backend="transformers_text_to_audio")
    ids = torch.tensor([[1, 3, 5, 7], [2, 4, 6, 8]])
    cond = torch.randn(1, 3, 24)
    with torch.inference_mode():
        normal = model(ids, encoder_hidden_states=cond).logits
        with autoregressive_audio_scope(engine, 3) as report:
            expected = model(ids, encoder_hidden_states=cond).logits
            prefix = model(ids[:, :3], encoder_hidden_states=cond)
            last = model(ids[:, 3:], encoder_hidden_states=cond,
                         past_key_values=prefix.past_key_values).logits
            torch.testing.assert_close(expected[:, -1], last[:, 0])
        assert report["components"]["audio_tokens"]["actual_passes"] == 3
        assert not torch.equal(expected, normal)
        assert torch.equal(normal, model(ids, encoder_hidden_states=cond).logits)


@local_model
def test_mlx_qwen3_tts_talker_and_code_predictor_refinement():
    mx = pytest.importorskip("mlx.core")
    models = pytest.importorskip("mlx_audio.tts.models.qwen3_tts.qwen3_tts")
    from mlx_audio.tts.models.qwen3_tts.config import ModelConfig, Qwen3TTSTokenizerDecoderConfig
    from mlx_audio.tts.models.qwen3_tts.speech_tokenizer import Qwen3TTSSpeechTokenizerDecoder
    from core.recurrent_depth_audio import autoregressive_audio_scope
    dims = dict(num_hidden_layers=8, hidden_size=32, head_dim=16, intermediate_size=48,
                num_attention_heads=2, num_key_value_heads=1, vocab_size=64, num_code_groups=3)
    model = models.Model(ModelConfig(talker_config=dict(**dims, text_hidden_size=32, text_vocab_size=64,
                              rope_scaling=dict(mrope_section=[2, 3, 3]), code_predictor_config=dims),
                              tts_model_type="custom_voice"))
    codec_config = Qwen3TTSTokenizerDecoderConfig(
        latent_dim=32, codebook_dim=16, codebook_size=32, decoder_dim=32,
        hidden_size=32, intermediate_size=48, layer_scale_initial_scale=0.3,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16, num_hidden_layers=8,
        num_quantizers=2, num_semantic_quantizers=1, upsample_rates=[2], upsampling_ratios=[2])
    codec = Qwen3TTSSpeechTokenizerDecoder(codec_config)
    model.speech_tokenizer = SimpleNamespace(decoder=codec)
    codes = mx.array([[[3, 4, 5, 6], [1, 2, 3, 4]]])
    baseline_wave = codec(codes)
    engine = SimpleNamespace(model=model, backend="mlx_audio")
    nets = (model.talker.model, model.talker.code_predictor.model, codec.pre_transformer)
    x = mx.random.normal((1, 4, 32))
    ordinary = [net(inputs_embeds=x) for net in nets]
    with autoregressive_audio_scope(engine, 3) as report:
        for net, expected_ordinary in zip(nets, ordinary):
            full = net(inputs_embeds=x)
            cache = net.make_cache()
            net(inputs_embeds=x[:, :3], cache=cache)
            tail = net(inputs_embeds=x[:, -1:], cache=cache)
            assert mx.allclose(full[:, -1], tail[:, -1], rtol=1e-4, atol=3e-5).item()
            assert not mx.allclose(full, expected_ordinary).item()
        waveform = codec(codes)
        assert waveform.shape == baseline_wave.shape == (1, 1, 16)
        assert mx.all(mx.isfinite(waveform)).item()
        assert not mx.array_equal(waveform, baseline_wave).item()
    assert set(report["components"]) == {"talker", "code_predictor", "waveform_codec"}
    assert mx.array_equal(codec(codes), baseline_wave).item()
    for net, expected_ordinary in zip(nets, ordinary):
        assert mx.array_equal(net(inputs_embeds=x), expected_ordinary).item()


def test_visual_review_refuses_to_reopen_mutated_checkpoint_and_never_retries(tmp_path):
    from core.recurrent_depth import UnsupportedRecurrenceError
    from core.recurrent_depth_review import review_python_media
    media = tmp_path / "image.png"
    media.touch()
    engine = SimpleNamespace(active_backend="mlx")
    backend = SimpleNamespace(model=object(), tokenizer=object(), model_path=str(tmp_path), _prompt_disk_pristine=False)
    with pytest.raises(UnsupportedRecurrenceError, match="reproduce"):
        review_python_media(engine, backend, media, "image", "describe", 3)


def test_unknown_audio_layout_fails_at_entry_and_one_pass_preserves_ordinary_call():
    from core.recurrent_depth import UnsupportedRecurrenceError
    from core.recurrent_depth_audio import autoregressive_audio_scope
    engine = SimpleNamespace(model=SimpleNamespace(model=object()), backend="transformers_text_to_audio")
    with autoregressive_audio_scope(engine, 1) as report:
        assert report["executed"] is False
    with pytest.raises(UnsupportedRecurrenceError):
        with autoregressive_audio_scope(engine, 3):
            pytest.fail("An unrecognized predictor must be refused before audio generation")


@local_model
def test_mlx_quantization_threshold_converts_each_pass_cache_without_reusing_keys():
    mx = pytest.importorskip("mlx.core")
    from mlx_lm.models.llama import Model, ModelArgs
    from mlx_lm.models.cache import KVCache, QuantizedKVCache
    model = Model(ModelArgs(model_type="llama", num_hidden_layers=8, hidden_size=64,
                  num_attention_heads=2, num_key_value_heads=1, intermediate_size=96,
                  vocab_size=64, rms_norm_eps=1e-5))
    ids = mx.array([[1, 9, 3]])
    native = [KVCache() for _ in model.layers]
    originals = list(native)
    with python_depth_scope(SimpleNamespace(model=model), 3):
        model(ids[:, :2], cache=native)
        native[:] = [slot.to_quantized(group_size=32, bits=8) for slot in native]
        assert all(isinstance(slot, QuantizedKVCache) for slot in native)
        transitioned = model(ids[:, 2:], cache=native)
        reference = [QuantizedKVCache(group_size=32, bits=8) for _ in model.layers]
        model(ids[:, :2], cache=reference)
        quantized = model(ids[:, 2:], cache=reference)
        # Quantization during prefill vs immediately after it can perturb
        # downstream activations slightly. Distinct latent histories still agree.
        assert mx.allclose(transitioned, quantized, rtol=.025, atol=.02).item()
    assert all("to_quantized" not in vars(cache) for cache in originals)


@local_model
def test_mlx_gemma3n_cached_altup_shared_rope_and_restore():
    mx = pytest.importorskip("mlx.core")
    gemma = pytest.importorskip("mlx_lm.models.gemma3n")
    cfg = gemma.TextConfig(model_type="gemma3n_text", num_hidden_layers=8, hidden_size=32,
        num_attention_heads=2, num_key_value_heads=1, vocab_size=64, vocab_size_per_layer_input=64,
        head_dim=16, num_kv_shared_layers=4, sliding_window=5, max_position_embeddings=64,
        layer_types=["sliding_attention", "full_attention"]*4, activation_sparsity_pattern=[0.0]*8,
        intermediate_size=[48]*8, hidden_size_per_layer_input=8, rms_norm_eps=1e-6, laurel_rank=4,
        rope_local_base_freq=10000., rope_theta=1e6, final_logit_softcapping=30.,
        altup_coef_clip=30., altup_correct_scale=True, altup_active_idx=0, altup_num_inputs=2)
    model = gemma.LanguageModel(cfg)
    ids = mx.array([[1, 3, 9]])
    native = model(ids, cache=model.make_cache())
    with python_depth_scope(SimpleNamespace(model=model), 3):
        expected = model(ids, cache=model.make_cache())
        cache = model.make_cache()
        for i in range(ids.shape[-1]):
            last = model(ids[:, i:i+1], cache=cache)
            assert mx.allclose(last[:, 0], expected[:, i], rtol=1e-4, atol=3e-5).item()
    assert mx.array_equal(native, model(ids, cache=model.make_cache())).item()


@local_model
def test_native_encodec_synthesis_refines_residual_without_repeating_upsampling():
    torch = pytest.importorskip("torch")
    from transformers import EncodecConfig, EncodecModel, MusicgenDecoderConfig, MusicgenForCausalLM
    from core.recurrent_depth_audio import autoregressive_audio_scope
    model = MusicgenForCausalLM(MusicgenDecoderConfig(
        num_hidden_layers=4, hidden_size=16, num_attention_heads=2, ffn_dim=24, num_codebooks=2,
        vocab_size=32, pad_token_id=31, bos_token_id=31)).eval()
    model.audio_encoder = EncodecModel(EncodecConfig(
        hidden_size=16, num_filters=4, upsampling_ratios=[2, 2], num_residual_layers=2,
        num_lstm_layers=1, codebook_size=16, audio_channels=1, sampling_rate=8000,
        target_bandwidths=[1.5], normalize=False)).eval()
    engine = SimpleNamespace(model=SimpleNamespace(model=model), backend="transformers_text_to_audio")
    audio_features = torch.randn(1, 16, 12)
    with torch.inference_mode():
        regular = model.audio_encoder.decoder(audio_features)
        with autoregressive_audio_scope(engine, 3) as report:
            recurrent = model.audio_encoder.decoder(audio_features)
        assert report["components"]["waveform_codec"]["actual_passes"] == 3
        assert regular.shape == recurrent.shape and torch.isfinite(recurrent).all()
        assert not torch.allclose(regular, recurrent)
        assert torch.equal(regular, model.audio_encoder.decoder(audio_features))


@local_model
@pytest.mark.parametrize("image_context", [False, True])
def test_mllama_optional_decoder_cross_attention_window_uses_active_modal_layers(image_context):
    torch = pytest.importorskip("torch")
    from transformers import DynamicCache
    from transformers.models.mllama.configuration_mllama import MllamaTextConfig
    from transformers.models.mllama.modeling_mllama import MllamaForCausalLM
    torch.manual_seed(51)
    cfg = MllamaTextConfig(num_hidden_layers=8, hidden_size=32, intermediate_size=48,
         num_attention_heads=2, num_key_value_heads=1, vocab_size=64, cross_attention_layers=[3, 6],
         max_position_embeddings=64, pad_token_id=0, bos_token_id=1, eos_token_id=2)
    model = MllamaForCausalLM(cfg).eval()
    visual = torch.randn(1, 5, 32) if image_context else None
    ids = torch.tensor([[1, 4, 7, 13]])
    with torch.inference_mode():
        # Random pretrained-style gates exercise cross attention rather than
        # allowing the upstream initialization's zero gate to hide mistakes.
        for layer in model.model.layers:
            for name in ("cross_attn_attn_gate", "cross_attn_mlp_gate"):
                gate = getattr(layer, name, None)
                if gate is not None:
                    gate.fill_(.3)
        observed = []
        hooks = [layer.register_forward_pre_hook(lambda _, args, i=i: observed.append(i))
                 for i, layer in enumerate(model.model.layers)]
        try:
            with python_depth_scope(SimpleNamespace(model=model), 3):
                expected = model(ids, cross_attention_states=visual,
                                 cross_attention_mask=torch.zeros(1,1,4,5) if image_context else None,
                                 past_key_values=DynamicCache(config=cfg)).logits
                physical = list(range(8)) if image_context else [0, 1, 2, 4, 5, 7]
                selected = [3, 4] if image_context else [2]
                assert all(observed.count(i) == (3 if i in selected else 1) for i in physical)
                cache = DynamicCache(config=cfg)
                model(ids[:, :-1], cross_attention_states=visual, past_key_values=cache,
                      cross_attention_mask=torch.zeros(1,1,3,5) if image_context else None)
                last = model(ids[:, -1:], past_key_values=cache,
                             cross_attention_mask=torch.zeros(1,1,1,5) if image_context else None).logits
                torch.testing.assert_close(expected[:, -1], last[:, -1], rtol=1e-4, atol=4e-5)
        finally:
            for hook in hooks:
                hook.remove()

@local_model
def test_hf_speecht5_spectrogram_cross_attention_and_bark_hierarchical_stages():
    torch = pytest.importorskip("torch")
    from transformers import (BarkConfig, BarkModel, EncodecConfig, SpeechT5Config, SpeechT5ForTextToSpeech,
                              SpeechT5HifiGan, SpeechT5HifiGanConfig)
    from transformers.cache_utils import DynamicCache, EncoderDecoderCache
    from core.recurrent_depth_audio import autoregressive_audio_scope
    torch.manual_seed(371)
    small = dict(block_size=32, num_layers=4, num_heads=2, hidden_size=16, input_vocab_size=32,
                 output_vocab_size=32, dropout=0)
    codec = EncodecConfig(hidden_size=16, num_filters=4, upsampling_ratios=[2,2],
                          num_lstm_layers=1, codebook_size=16, sampling_rate=8000)
    bark = BarkModel(BarkConfig(semantic_config=small.copy(), coarse_acoustics_config=small.copy(),
                         fine_acoustics_config=dict(**small, n_codes_total=3, n_codes_given=1),
                         codec_config=codec)).eval()
    sp = SpeechT5ForTextToSpeech(SpeechT5Config(hidden_size=16, encoder_layers=3, decoder_layers=4,
                          encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=24,
                          decoder_ffn_dim=24, num_mel_bins=8, num_conv_pos_embedding_groups=2,
                          conv_dim=(16,16), conv_stride=(2,2), conv_kernel=(3,3))).eval()

    vocoder = SpeechT5HifiGan(SpeechT5HifiGanConfig(model_in_dim=8, upsample_initial_channel=16,
        upsample_rates=[2,2], upsample_kernel_sizes=[4,4], resblock_kernel_sizes=[3,5],
        resblock_dilation_sizes=[[1,2],[1,2]])).eval()

    def scope(model):
        return autoregressive_audio_scope(SimpleNamespace(
            model=SimpleNamespace(model=model, vocoder=vocoder if model is sp else None),
            backend="transformers_text_to_audio"), 3)

    ids = torch.tensor([[1,3,5]])
    with torch.inference_mode(), scope(bark) as bark_report:
        for predictor in (bark.semantic, bark.coarse_acoustics):
            full = predictor(ids, use_cache=True).logits
            prefix = predictor(ids[:, :2], use_cache=True)
            single = predictor(ids[:, 2:], past_key_values=prefix.past_key_values, use_cache=True).logits
            torch.testing.assert_close(full[:, -1], single[:, -1])
        fine = bark.fine_acoustics(1, input_ids=ids.repeat(1,3,1)).logits
        assert torch.isfinite(fine).all()
        wav = bark.codec_model.decoder(torch.randn(1,16,8))
        assert wav.shape == (1,1,32)
    assert set(bark_report["components"]) == {"semantic", "coarse_acoustics", "fine_acoustics", "waveform_codec"}
    spectrogram = torch.randn(8, 8)
    native_audio = vocoder(spectrogram)
    with torch.inference_mode(), scope(sp) as speech_report:
        decoder = sp.speecht5.decoder.wrapped_decoder
        x, cond = torch.randn(1, 4, 16), torch.randn(1, 3, 16)
        full = decoder(hidden_states=x, encoder_hidden_states=cond).last_hidden_state
        past = EncoderDecoderCache(DynamicCache(), DynamicCache())
        for i in range(4):
            tail = decoder(hidden_states=x[:, i:i+1], encoder_hidden_states=cond,
                           past_key_values=past).last_hidden_state
        torch.testing.assert_close(full[:, -1], tail[:, 0])
        rendered = vocoder(spectrogram)
        assert rendered.shape == native_audio.shape
        assert not torch.equal(rendered, native_audio)
    assert set(speech_report["components"]) == {"spectrogram", "waveform_codec"}
    assert torch.equal(native_audio, vocoder(spectrogram))


@local_model
def test_resident_visual_review_reports_both_models_and_propagates_native_failure(tmp_path):
    from PIL import Image
    import numpy as np
    torch = pytest.importorskip("torch")
    from transformers import CLIPVisionModel, CLIPVisionConfig, LlamaConfig, LlamaForCausalLM
    from core.recurrent_depth_review import review_python_media
    from types import MethodType
    vision = CLIPVisionModel(CLIPVisionConfig(num_hidden_layers=4, hidden_size=16, intermediate_size=24,
        num_attention_heads=2, image_size=8, patch_size=2)).eval()
    language = LlamaForCausalLM(LlamaConfig(num_hidden_layers=4, hidden_size=16, intermediate_size=24,
        num_attention_heads=2, num_key_value_heads=1, vocab_size=32)).eval()
    backend = SimpleNamespace(model=SimpleNamespace(vision_tower=vision, language_model=language), fail=False)
    seen = []
    @torch.inference_mode()
    def review(self, *, path, kind, prompt):
        seen.append(prompt)
        pixels = torch.from_numpy(np.asarray(Image.open(path).convert("RGB")).copy()).permute(2,0,1)
        image = vision(pixels[None].float()/255).pooler_output
        language(inputs_embeds=image[:,None,:])
        if self.fail:
            raise RuntimeError("native review failed")
        return dict(perception_available=True, description="fixture")
    backend.review_media_input = MethodType(review, backend)
    pixel = tmp_path/"sample.png"
    Image.new("RGB",(8,8),(22,100,186)).save(pixel)
    engine = SimpleNamespace(active_backend="controller")
    result = review_python_media(engine, backend, pixel, "image", "describe", 3)
    assert result["recurrent_depth"]["actual_passes"] == 3
    assert result["recurrent_depth"]["vision"]["actual_passes"] == 3
    backend.fail = True
    with pytest.raises(RuntimeError, match="native review failed"):
        review_python_media(engine, backend, pixel, "image", "fail once", 3)
    assert seen == ["describe", "fail once"]
    assert "forward" not in vars(vision.vision_model.encoder.layers[1])


@local_model
@pytest.mark.parametrize("family", ["gpt_neo", "gptj", "starcoder2"])
def test_standard_transformers_additional_decoder_cached_prefix_and_restore(family):
    torch = pytest.importorskip("torch")
    hf = pytest.importorskip("transformers")
    torch.manual_seed(741)
    if family == "gpt_neo":
        config = hf.GPTNeoConfig(hidden_size=32, num_layers=8, num_heads=4,
                                 intermediate_size=48, attention_types=[[["global", "local"], 4]], window_size=4)
    elif family == "gptj":
        config = hf.GPTJConfig(n_embd=32, n_layer=8, n_head=4, n_inner=48, rotary_dim=8)
    else:
        config = hf.Starcoder2Config(hidden_size=32, num_hidden_layers=8, num_attention_heads=4,
                                     num_key_value_heads=2, intermediate_size=48, sliding_window=4)
    config.vocab_size = 32
    config.max_position_embeddings = 32
    model = hf.AutoModelForCausalLM.from_config(config).eval()
    ids = torch.tensor([[1, 3, 4, 6, 7]])
    with torch.inference_mode():
        normal = model(ids).logits
        with python_depth_scope(SimpleNamespace(model=model), 3):
            full = model(ids).logits
            prefix = model(ids[:, :-1])
            tail = model(ids[:, -1:], past_key_values=prefix.past_key_values).logits
            torch.testing.assert_close(full[:, -1], tail[:, 0], rtol=1e-4, atol=2e-5)
            assert not torch.equal(normal, full)
        assert torch.equal(normal, model(ids).logits)
