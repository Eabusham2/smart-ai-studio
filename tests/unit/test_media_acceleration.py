"""Model-free native placement tests for image and video generation."""
from types import SimpleNamespace
from unittest.mock import Mock
import sys

import pytest

from core import media_acceleration as accel


class AttnProcessor2_0:
    pass


class WanAttnProcessor:
    pass


class Component:
    def __init__(self, gib, processor=None):
        self.gib = gib
        self.attn_processors = {"main": processor} if processor else {}

    def parameters(self):
        return iter([SimpleNamespace(numel=lambda: int(self.gib * accel._GIB / 2),
                                     element_size=lambda: 2, is_meta=False)])

    def buffers(self):
        return iter([])


def mock_pipe(name):
    model = Component(6, WanAttnProcessor() if name == "WanPipeline" else AttnProcessor2_0())
    return SimpleNamespace(components={"transformer": model, "text_encoder": Component(3), "vae": Component(1)},
                           transformer=model, to=Mock(), enable_model_cpu_offload=Mock(),
                           enable_attention_slicing=Mock(), enable_vae_slicing=Mock())


@pytest.mark.parametrize("name", ["StableDiffusionXLPipeline", "Flux2KleinPipeline", "WanPipeline", "CogVideoXPipeline"])
@pytest.mark.parametrize("device", ["cuda", "xpu", "mps"])
def test_large_accelerator_preserves_native_attention(name, device, monkeypatch):
    pipe = mock_pipe(name)
    torch = SimpleNamespace(nn=SimpleNamespace(functional=SimpleNamespace(scaled_dot_product_attention=Mock())))
    monkeypatch.setattr(accel, "available_device_bytes", lambda *_: 32 * accel._GIB)
    assert accel.configure_pipeline(pipe, torch, device, name, {}) is True
    pipe.to.assert_called_once_with(device)
    pipe.enable_model_cpu_offload.assert_not_called()
    pipe.enable_attention_slicing.assert_not_called()
    pipe.enable_vae_slicing.assert_called_once()


@pytest.mark.parametrize("name", ["StableDiffusionXLPipeline", "WanPipeline"])
def test_limited_gpu_and_unknown_training_keep_the_old_path(name, monkeypatch):
    pipe = mock_pipe(name)
    torch = SimpleNamespace(nn=SimpleNamespace(functional=SimpleNamespace(scaled_dot_product_attention=Mock())))
    monkeypatch.setattr(accel, "available_device_bytes", lambda *_: 6 * accel._GIB)
    assert accel.configure_pipeline(pipe, torch, "xpu", name, {}) is False
    pipe.enable_model_cpu_offload.assert_called_once_with(device="xpu")
    pipe.enable_attention_slicing.assert_called_once()
    pipe.to.assert_not_called()
    # Training never supplies generation geometry.
    pipe = mock_pipe(name)
    monkeypatch.setattr(accel, "available_device_bytes", lambda *_: 128 * accel._GIB)
    assert accel.configure_pipeline(pipe, torch, "cuda", name) is False
    pipe.enable_model_cpu_offload.assert_called_once_with()
    pipe.enable_attention_slicing.assert_called_once()


def test_attention_only_optimization_when_full_residency_does_not_fit(monkeypatch):
    pipe = mock_pipe("WanPipeline")
    torch = SimpleNamespace(nn=SimpleNamespace(functional=SimpleNamespace(scaled_dot_product_attention=Mock())))
    monkeypatch.setattr(accel, "available_device_bytes", lambda *_: 16 * accel._GIB)
    assert accel.choose_placement(pipe, torch, "cuda", "WanPipeline", {}) == (False, True)
    accel.configure_pipeline(pipe, torch, "cuda", "WanPipeline", {})
    pipe.enable_model_cpu_offload.assert_called_once()
    pipe.enable_attention_slicing.assert_not_called()


def test_failed_resident_placement_falls_back_only_for_memory_errors(monkeypatch):
    pipe = mock_pipe("WanPipeline")
    torch = SimpleNamespace(nn=SimpleNamespace(functional=SimpleNamespace(scaled_dot_product_attention=Mock())))
    monkeypatch.setattr(accel, "available_device_bytes", lambda *_: 64 * accel._GIB)
    pipe.to.side_effect = [RuntimeError("CUDA out of memory"), None]
    assert accel.configure_pipeline(pipe, torch, "cuda", "WanPipeline", {}) is False
    assert [call.args for call in pipe.to.call_args_list] == [("cuda",), ("cpu",)]
    pipe.enable_model_cpu_offload.assert_called_once()
    pipe.enable_attention_slicing.assert_called_once()
    pipe = mock_pipe("WanPipeline")
    pipe.to.side_effect = RuntimeError("wrong model configuration")
    with pytest.raises(RuntimeError, match="wrong model"):
        accel.configure_pipeline(pipe, torch, "cuda", "WanPipeline", {})


def test_long_clip_disables_optimizations_and_unknown_processor_is_not_replaced(monkeypatch):
    torch = SimpleNamespace(nn=SimpleNamespace(functional=SimpleNamespace(scaled_dot_product_attention=Mock())))
    pipe = mock_pipe("WanPipeline")
    monkeypatch.setattr(accel, "available_device_bytes", lambda *_: 32 * accel._GIB)
    assert accel.choose_placement(pipe, torch, "cuda", "WanPipeline", {
        "frames": 193, "width": 1920, "height": 1080}) == (False, False)
    pipe.transformer.attn_processors = {"custom": object()}
    assert accel.choose_placement(pipe, torch, "cuda", "WanPipeline", {}) == (True, False)


@pytest.mark.parametrize("issue", ["none", "unversioned", "partial", "mutable", "wrong_revision",
                                    "wrong_repo", "missing_shard"])
def test_pinned_cache_admission(tmp_path, issue, monkeypatch):
    from core import hf_downloader, hf_transfer
    revision = "a" * 40
    cache_repo = "models--other--model" if issue == "wrong_repo" else "models--owner--model"
    root = (tmp_path / cache_repo / "snapshots" /
            ("b" * 40 if issue == "wrong_revision" else revision))
    if issue == "unversioned":
        root = tmp_path / revision
    root.mkdir(parents=True)
    (root / "model_index.json").write_text("{}")
    if issue != "partial":
        (root / "weights.safetensors").write_bytes(b"present")
    required = ["model_index.json", "weights.safetensors"]
    if issue == "missing_shard":
        (root / "weights.safetensors.index.json").write_text('{"weight_map":{"model": "missing.safetensors"}}')
        required.append("weights.safetensors.index.json")
    download = Mock(return_value=str(root))
    monkeypatch.setattr(hf_downloader, "_candidate_hf_cache_roots", lambda: [])
    monkeypatch.setattr(hf_transfer, "snapshot_download", download)
    kwargs = {"repo_id": "owner/model", "revision": "main" if issue == "mutable" else revision,
              "allow_patterns": required}
    actual = accel.pinned_complete_snapshot(kwargs, required)
    assert actual == (root if issue == "none" else None)
    if issue == "mutable":
        download.assert_not_called()
    else:
        download.assert_called_once_with(**kwargs, local_files_only=True)


def test_idle_unload_does_not_import_or_collect_heavy_tensor_libraries(monkeypatch):
    import gc
    import builtins
    from core.media_engine import MediaGenerationEngine
    from core.audio_engine import AudioGenerationEngine
    import_original = builtins.__import__
    def forbidden(name, *args, **kwargs):
        if name in {"torch", "mlx.core"}:
            raise AssertionError("idle unload initialized a tensor framework")
        return import_original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", forbidden)
    collect = Mock()
    monkeypatch.setattr(gc, "collect", collect)
    audio = AudioGenerationEngine()
    media = MediaGenerationEngine()
    assert audio.unload_model() == {"status": "unloaded"}
    media.unload_model()
    collect.assert_not_called()
    collect.reset_mock()
    audio.model = {"python": "private interpreter"}
    audio.backend = "stable_audio_3_isolated"
    audio.unload_model()
    collect.assert_not_called()
