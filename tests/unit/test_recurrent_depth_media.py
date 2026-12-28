"""Exercise media-only hidden state replay and restoration, without downloading weights."""
from contextlib import ExitStack
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from core.recurrent_depth import UnsupportedRecurrenceError
from core.recurrent_depth_media import (
    MediaDepthReceipt, _install_layers, media_depth_command, media_depth_scope, read_media_depth_receipt,
)


class _Conditioned:
    def __init__(self, scale):
        self.scale = scale
        self.calls = 0

    def forward(self, hidden, *, timestep):
        self.calls += 1
        return np.tanh(hidden * self.scale + timestep)

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)


def test_conditioned_window_repeats_physical_layers_and_keeps_timestep_and_weights():
    net = SimpleNamespace(blocks=[_Conditioned(0.5 + i / 13) for i in range(8)])
    old = tuple(net.blocks)
    initial = np.array([.32, -.71], dtype=np.float32)
    t = np.float32(.4)
    def span(state, lo, hi):
        for i in range(lo, hi):
            state = np.tanh(state * old[i].scale + t)
        return state
    h = span(initial, 0, 3)
    anchor = span(h, 3, 5)
    for _ in range(4):
        h = h + (span(h, 3, 5) - h) / 4
    expected = span((anchor+h)/2, 5, 8)
    receipt = MediaDepthReceipt(4)
    with ExitStack() as changes:
        _install_layers(changes, net, "blocks", "fixture", ("hidden",), receipt, None)
        actual = initial
        for layer in net.blocks:
            actual = layer(actual, timestep=t)
    np.testing.assert_allclose(actual, expected)
    assert tuple(net.blocks) == old
    assert [b.calls for b in net.blocks] == [1,1,1,4,4,1,1,1]
    assert all("forward" not in vars(b) for b in net.blocks)
    assert receipt.as_dict()["actual_passes"] == 4 and receipt.as_dict()["completed_windows"] == 1


def test_cancel_and_restore_before_window_completes():
    net = SimpleNamespace(blocks=[_Conditioned(.8) for _ in range(8)])
    receipt = MediaDepthReceipt(8)
    x = np.array([.25], dtype=np.float32)
    with pytest.raises(InterruptedError), ExitStack() as changes:
        _install_layers(changes, net, "blocks", "fixture", ("hidden",), receipt, lambda: net.blocks[3].calls >= 2)
        for layer in net.blocks:
            x = layer(x, timestep=.5)
    assert receipt.as_dict()["executed"] is False
    assert all("forward" not in vars(b) for b in net.blocks)


def test_unknown_model_off_and_unverified_worker_failures(tmp_path):
    with media_depth_scope(object(), 1) as policy:
        assert not policy.as_dict()["executed"]
    with pytest.raises(UnsupportedRecurrenceError), media_depth_scope(object(), 3):
        pytest.fail("Unknown graph ran.")
    path = tmp_path / "depth.json"
    with pytest.raises(RuntimeError, match="evidence"):
        read_media_depth_receipt(path, 3)
    path.write_text(json.dumps({"requested_passes": 3, "status":"unsupported", "executed":False, "reason":"fixture"}))
    with pytest.raises(UnsupportedRecurrenceError, match="fixture"):
        read_media_depth_receipt(path, 3)
    argv = ["python", "-m", "mflux.models.flux2.cli.flux2_generate", "--seed", "14"]
    assert media_depth_command(argv, 1, path) is argv
    assert media_depth_command(argv, 3, path)[-2:] == ["--seed", "14"]


@pytest.mark.skipif(os.environ.get("GITHUB_ACTIONS") == "true", reason="Real neural inference runs locally.")
def test_real_tiny_wan_logits_and_original_identity():
    torch = pytest.importorskip("torch")
    cls = pytest.importorskip("diffusers.models.transformers.transformer_wan").WanTransformer3DModel
    torch.manual_seed(29)
    net = cls(patch_size=(1,2,2), num_attention_heads=2, attention_head_dim=16, in_channels=4,
              out_channels=4, text_dim=24, freq_dim=16, ffn_dim=40, num_layers=8).eval()
    inputs = (torch.randn(1,4,2,4,4), torch.tensor([7]), torch.randn(1,3,24))
    references = tuple(net.parameters())
    with torch.no_grad():
        baseline = net(*inputs).sample
        results = []
        for passes in (1, 2, 4):
            with media_depth_scope(net, passes) as receipt:
                results.append(net(*inputs).sample)
            assert receipt.as_dict()["actual_passes"] == (0 if passes == 1 else passes)
            assert [id(p) for p in net.parameters()] == [id(p) for p in references]
        assert torch.equal(results[0], baseline)
        assert not torch.allclose(results[1], baseline) and not torch.allclose(results[1], results[2])
        assert torch.equal(net(*inputs).sample, baseline)


def test_ltx_shared_provider_rebinds_each_physical_weight_and_both_streams():
    from core.recurrent_depth_media import _ltx_forward

    indices = []
    selected = [0]

    def block(video_hidden, audio_hidden):
        scale = (selected[0] + 1) / 11
        return np.tanh(video_hidden + scale), np.tanh(audio_hidden * scale)

    def provider(index):
        selected[0] = index
        indices.append(index)
        return block

    def physical_forward(model, v, a, *, block_provider):
        for index in range(model.config.num_layers):
            v, a = block_provider(index)(v, a)
        return v, a

    model = SimpleNamespace(config=SimpleNamespace(num_layers=8), gradient_checkpointing=False)
    receipt = MediaDepthReceipt(3)
    inputs = (np.array([0.4]), np.array([0.8]))
    actual = _ltx_forward(physical_forward, model, inputs, {"block_provider": provider}, receipt, None)
    assert indices == [0, 1, 2, 3, 4, 3, 4, 3, 4, 5, 6, 7]

    def span(pair, lo, hi):
        for idx in range(lo, hi):
            selected[0] = idx
            pair = block(*pair)
        return pair

    state = span(inputs, 0, 3)
    first = span(state, 3, 5)
    for _ in range(3):
        state = tuple(x + (y - x) / 3 for x, y in zip(state, span(state, 3, 5)))
    expected = span(tuple((x + y) / 2 for x, y in zip(first, state)), 5, 8)
    for got, wanted in zip(actual, expected):
        np.testing.assert_allclose(got, wanted)
    assert receipt.as_dict()["completed_windows"] == 1


def test_moss_only_the_active_request_uses_eager_publisher_graph():
    from concurrent.futures import ThreadPoolExecutor
    from core.recurrent_depth_media import _install_moss_forward

    receipt = MediaDepthReceipt(2)
    model = object()

    def model_fn_wan_video(**kwargs):
        receipt.completed += 1
        return kwargs["latents"]

    model_fn_wan_video.__module__ = "moss_soundeffect_v2.diffsynth.pipelines.wan_audio"

    def compiled(**kwargs):
        return "compiled"

    compiled._torchdynamo_orig_callable = model_fn_wan_video
    engine = SimpleNamespace(model_fn=compiled)
    with ExitStack() as stack:
        _install_moss_forward(stack, engine, model, receipt)
        assert engine.model_fn(dit=model, latents="eager") == "eager"
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert pool.submit(engine.model_fn, dit=model, latents="ordinary").result() == "compiled"
        with pytest.raises(RuntimeError, match="uncached"):
            engine.model_fn(dit=model, tea_cache=object())
    assert engine.model_fn is compiled


@pytest.mark.skipif(os.environ.get("GITHUB_ACTIONS") == "true", reason="Real neural inference runs locally.")
def test_real_mlx_packed_weights_stay_visible_and_original_output_restores():
    mx = pytest.importorskip("mlx.core")
    nn = pytest.importorskip("mlx.nn")

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(128, 128, bias=False).to_quantized(group_size=128, bits=2)

        def __call__(self, h):
            return mx.tanh(self.linear(h) + h)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [Block() for _ in range(8)]

        def __call__(self, h):
            for layer in self.layers:
                h = layer(h)
            return h

    mx.random.seed(31)
    model = Model()
    x = mx.random.normal((1, 3, 128))
    original = model(x)
    mx.eval(original)
    weights = [layer.linear.weight for layer in model.layers]
    with ExitStack() as stack:
        receipt = MediaDepthReceipt(3)
        _install_layers(stack, model, "layers", "fixture", ("h",), receipt, None)
        assert all(i["linear"]["weight"] is w for i, w in zip(model.parameters()["layers"], weights))
        refined = model(x)
        mx.eval(refined)
    assert not mx.array_equal(refined, original).item()
    assert mx.array_equal(model(x), original).item()
    assert all(type(layer) is Block for layer in model.layers)
    assert receipt.as_dict()["actual_passes"] == 3


def test_isolated_worker_can_load_and_validate_without_application_dependencies(tmp_path):
    import subprocess
    import sys
    from pathlib import Path
    import core.recurrent_depth_media as adapter

    script = """
import runpy, sys
module = runpy.run_path(sys.argv[1])
assert module["resolve_depth_window"](8) == (3, 5)
module["run_media_worker"]("stable_audio_3", 3, sys.argv[2], lambda: None)
assert "core" not in sys.modules and "torch" not in sys.modules
"""
    path = tmp_path / "depth.json"
    subprocess.run([sys.executable, "-I", "-S", "-c", script, str(Path(adapter.__file__)), str(path)],
                   cwd=tmp_path, check=True)
    with pytest.raises(UnsupportedRecurrenceError, match="Cannot load"):
        read_media_depth_receipt(path, 3)


@pytest.mark.skipif(os.environ.get("GITHUB_ACTIONS") == "true", reason="Real neural inference runs locally.")
def test_publisher_bonsai_native_metal_kernel_keeps_packed_projections():
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("The publisher's fused RMSNorm/RoPE kernel requires Metal.")
    kernel = pytest.importorskip("mflux.models.flux2.model.flux2_transformer.klein_fast.blocks")
    mx.random.seed(19)
    spec = kernel.Flux2KleinBlockSpec(dim=128, num_heads=2, head_dim=64, mlp_ratio=2.0,
                                      axes_dims_rope=(16, 16, 16, 16))

    def weight(rows, cols):
        return (mx.random.normal((rows, cols)) / cols ** 0.5).astype(mx.bfloat16)

    def build():
        weights = kernel.SingleBlockWeights(
            modulation=weight(3 * spec.dim, spec.dim),
            qkv_mlp_proj=weight(spec.qkv_mlp_out_dim, spec.dim),
            out_proj=weight(spec.dim, spec.dim + spec.mlp_hidden_dim),
            norm_q=mx.ones(spec.head_dim, dtype=mx.bfloat16),
            norm_k=mx.ones(spec.head_dim, dtype=mx.bfloat16),
        )
        return kernel.SingleFlux2Block(spec=spec, weights=weights, precision="2bit", group_size=128)

    net = SimpleNamespace(single_blocks=[build() for _ in range(5)])
    hidden = weight(4, spec.dim)[None, :, :]
    marker = weight(1, spec.dim)
    angles = weight(4, spec.head_dim // 2)
    cos, sin = mx.cos(angles), mx.sin(angles)
    modulations = [b.prepare_modulation(marker) for b in net.single_blocks]
    projections = [b.qkv_mlp_proj.packed_weight for b in net.single_blocks]

    def forward():
        state = hidden
        for block, modulation in zip(net.single_blocks, modulations):
            state = block.forward_from_modulation(state, modulation, cos, sin)
        mx.eval(state)
        return state

    ordinary = forward()
    receipt = MediaDepthReceipt(4)
    with ExitStack() as stack:
        _install_layers(stack, net, "single_blocks", "Flux2KleinFastTransformer",
                        ("hidden_states",), receipt, None, offset=1, method="forward_from_modulation")
        refined = forward()
    assert receipt.as_dict()["actual_passes"] == 4
    assert not mx.array_equal(ordinary, refined).item()
    assert mx.array_equal(ordinary, forward()).item()
    assert all(b.qkv_mlp_proj.packed_weight is w for b, w in zip(net.single_blocks, projections))
