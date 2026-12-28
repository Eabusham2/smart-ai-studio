"""Pro recurrence for the resident audio-token and spectrogram predictors."""
from contextlib import ExitStack, contextmanager

from core.native_speed import runtime_lock
from core.recurrent_depth import UnsupportedRecurrenceError, resolve_depth_window
from core.recurrent_depth_python import _Window, _install_blocks, _scope_torch_generation


def _at(obj, path):
    for part in path.split(".") if path else ():
        obj = getattr(obj, part, None)
    return obj


def _stacks(model, backend):
    module = type(model).__module__
    torch = backend == "transformers_text_to_audio"
    if torch:
        if module.startswith(("transformers.models.musicgen.", "transformers.models.musicgen_melody.")):
            return [("audio_tokens", model, ("decoder.model.decoder", "model.decoder"), ("MusicgenDecoderLayer", "MusicgenMelodyDecoderLayer"))]
        if module.startswith("transformers.models.speecht5."):
            return [("spectrogram", model, ("speecht5.decoder.wrapped_decoder",), ("SpeechT5DecoderLayer",))]
        if module.startswith("transformers.models.bark."):
            return [(name, getattr(model, name, None), ("",), ("BarkBlock",))
                    for name in ("semantic", "coarse_acoustics", "fine_acoustics")]
    elif backend == "mlx_audio":
        if module.startswith("mlx_audio.tts.models.qwen3_tts."):
            stacks = [("talker", model, ("talker.model",), ("TalkerDecoderLayer",)),
                      ("code_predictor", model, ("talker.code_predictor.model",), ("CodePredictorDecoderLayer",))]
            if getattr(model, "speech_tokenizer", None) is not None:
                stacks.append(("waveform_codec", model, ("speech_tokenizer.decoder.pre_transformer",),
                               ("DecoderTransformerLayer",)))
            return stacks
        if module.startswith("mlx_audio.tts.models.llama."):
            return [("audio_tokens", model, ("model",), ("TransformerBlock",))]
        if module.startswith("mlx_audio.tts.models.higgs_audio_v3."):
            return [("audio_tokens", model, ("backbone",), ("TransformerBlock",))]
        if module.startswith("mlx_audio.tts.models.moss_tts.") and getattr(model, "language_model", None) is not None:
            # The MOSS delay model has one Qwen3 audio token backbone. The local
            # transformer variants have another predictive network and need a
            # separate adapter. The v2 SoundEffect DiT is a diffusion backend.
            return [("audio_tokens", model, ("language_model",), ("TransformerBlock",))]
    raise UnsupportedRecurrenceError(f"Unsupported audio predictor {module}.{type(model).__name__}")


def _encodec_window(stack, model, passes, cancelled):
    codec = getattr(model, "audio_encoder", None) or getattr(model, "codec_model", None)
    decoder = getattr(codec, "decoder", None)
    if decoder is None:
        return None
    if (type(decoder).__name__ != "EncodecDecoder" or
            not type(decoder).__module__.startswith("transformers.models.encodec.")):
        return None
    # Each transposed convolution changes both channel count and time base. The
    # residual units at one synthesis resolution can be iterated without doing
    # a second upsample. Take the run nearest the physical stack midpoint.
    layers = decoder.layers
    runs = []
    for i, layer in enumerate(layers):
        if type(layer).__name__ == "EncodecResnetBlock":
            if runs and runs[-1][1] == i:
                runs[-1][1] += 1
            else:
                runs.append([i, i + 1])
    if not runs:
        return None
    start, end = min(runs, key=lambda bounds: abs(sum(bounds) - len(layers)))
    window = _Window(start, end, passes, True, None, cancelled)
    stack.callback(window.clear)
    _install_blocks(stack, decoder, "layers", layers, True, window, cacheless=True)
    return window


def _vocoder_window(stack, vocoder, passes, cancelled):
    # HiFi-GAN averages parallel residual filters after each upsampling stage.
    # Repeating one native residual branch preserves the other filters' inputs,
    # channel count and waveform duration.
    if (type(vocoder).__name__ != "SpeechT5HifiGan" or
            not type(vocoder).__module__.startswith("transformers.models.speecht5.")):
        return None
    stages, branches = len(vocoder.upsampler), vocoder.num_kernels
    if not stages or not branches:
        return None
    index = (stages // 2) * branches + branches // 2
    if type(vocoder.resblocks[index]).__name__ != "HifiGanResidualBlock":
        return None
    window = _Window(index, index + 1, passes, True, None, cancelled)
    stack.callback(window.clear)
    _install_blocks(stack, vocoder, "resblocks", vocoder.resblocks, True, window, cacheless=True)
    return window


@contextmanager
def autoregressive_audio_scope(engine, passes, cancelled=None):
    """Wrap exactly the native model selected by AudioGenerationEngine."""
    if type(passes) is not int or passes < 1:
        raise ValueError("Audio recurrent passes must be a positive integer")
    report = dict(requested_passes=passes, executed=False, status="single_pass")
    if passes == 1:
        yield report
        return
    torch = engine.backend == "transformers_text_to_audio"
    model = engine.model.model if torch else engine.model
    with runtime_lock(engine), ExitStack() as stack:
        windows = {}
        for component, target, paths, classes in _stacks(model, engine.backend):
            owner = next((value for path in paths if (value := _at(target, path)) is not None), None)
            layers = getattr(owner, "layers", None)
            if layers is None or not len(layers) or any(type(layer).__name__ not in classes for layer in layers):
                raise UnsupportedRecurrenceError(f"Unsupported {component} audio block layout")
            start, end = resolve_depth_window(len(layers))
            window = _Window(start, end, passes, torch, getattr(owner, "config", None), cancelled)
            stack.callback(window.clear)
            if torch:
                if getattr(target, "training", False):
                    raise UnsupportedRecurrenceError("Audio recurrence requires inference-mode weights")
                _scope_torch_generation(stack, target, window)
            _install_blocks(stack, owner, "layers", layers, torch, window)
            windows[component] = window
        unsupported = {}
        if torch:
            codec = _encodec_window(stack, model, passes, cancelled)
            vocoder = getattr(engine.model, "vocoder", None)
            if codec:
                windows["waveform_codec"] = codec
            elif vocoder is not None:
                waveform = _vocoder_window(stack, vocoder, passes, cancelled)
                if waveform:
                    windows["waveform_codec"] = waveform
                else:
                    unsupported["waveform_codec"] = type(vocoder).__name__
            elif getattr(model, "audio_encoder", None) is not None or getattr(model, "codec_model", None) is not None:
                unsupported["waveform_codec"] = "external codec"
        report["status"] = "active"
        yield report
        observed = {name: dict(window=[w.start, w.end], actual_passes=passes, evaluations=w.completed)
                    for name, w in windows.items() if w.completed}
        if not observed:
            raise RuntimeError("Audio generation did not evaluate a recurrent predictor")
        for name, architecture in unsupported.items():
            observed[name] = dict(status="unsupported", executed=False,
                                  reason=f"No waveform residual adapter for {architecture}")
        report.update(status="completed", executed=True, actual_passes=passes, components=observed)
