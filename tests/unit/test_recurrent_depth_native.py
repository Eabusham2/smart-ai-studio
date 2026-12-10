"""Native pass arithmetic, checkpoint ownership, worker identity and cleanup."""
from pathlib import Path
import json
import os
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from core import recurrent_depth_native as native
from core.recurrent_depth import UnsupportedRecurrenceError
from tests.unit.gguf_fixtures import write_gguf
from tools.native_depth import build_worker


def test_native_arithmetic_and_independent_layer_records(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("C++ compiler unavailable")
    (tmp_path / "ggml.h").write_text("""
#pragma once
#include <deque>
struct ggml_tensor { double value; };
struct ggml_context { std::deque<ggml_tensor> results; };
inline ggml_tensor * value(ggml_context *ctx, double n) {
    ctx->results.push_back({n});
    return &ctx->results.back();
}
inline ggml_tensor * ggml_add(ggml_context *c, ggml_tensor *x, ggml_tensor *y) { return value(c,x->value+y->value); }
inline ggml_tensor * ggml_sub(ggml_context *c, ggml_tensor *x, ggml_tensor *y) { return value(c,x->value-y->value); }
inline ggml_tensor * ggml_scale(ggml_context *c, ggml_tensor *x, float y) { return value(c,x->value*y); }
""")
    source = tmp_path / "probe.cpp"
    source.write_text("""
#include "recurrent-depth.h"
#include <cmath>
int main() {
    studio_depth::window plan(8);
    studio_depth::graph graph(8 + plan.extra());
    ggml_context ctx;
    ggml_tensor * x = value(&ctx, 0);
    int visits[8] = {};
    for (int logical = 0; logical < 8 + plan.extra(); ++logical) {
        graph.enter(logical, x);
        const int weight = plan.source(logical);
        ++visits[weight];
        // middle window is F(x) = 2*x + 4, all other layers identity
        if (weight == 3) x = value(&ctx, x->value * 2);
        if (weight == 4) x = value(&ctx, x->value + 4);
        x = graph.leave(&ctx, logical, x);
    }
    for (int i = 0; i < 8; ++i)
        if (visits[i] != (i == 3 || i == 4 ? plan.steps : 1)) return 2;
    double refined = 0;
    for (int i = 0; i < plan.steps; ++i) refined += (refined + 4) / plan.steps;
    return std::abs(x->value - (4 + refined) * 0.5) < 1e-5 ? 0 : 3;
}
""")
    binary = tmp_path / "probe"
    subprocess.run([compiler, "-std=c++17", "-I", str(tmp_path), "-I",
                    str(Path(build_worker.__file__).parent), str(source), "-o", str(binary)], check=True)
    for passes in (1, 3, 16, 64):
        subprocess.run([str(binary)], env={**os.environ, "SMARTAI_TARGET_DEPTH_PASSES": str(passes)}, check=True)


def test_worker_receipt_validates_every_shipped_file(tmp_path):
    name = "llama-server.exe" if os.name == "nt" else "llama-server"
    (tmp_path / name).write_bytes(b"binary")
    (tmp_path / "upstream-LICENSE").write_text("test fixture")
    dep = tmp_path / "backend-library"
    dep.write_bytes(b"gpu kernel")
    (tmp_path / build_worker._RECEIPT).write_text(json.dumps({
        **build_worker._inputs("prism", "cpu"), "files": build_worker._files(tmp_path)}))
    assert build_worker.validate_worker(tmp_path, "prism", "cpu") == tmp_path / name
    with pytest.raises(ValueError, match="mismatch"):
        build_worker.validate_worker(tmp_path, "gguf", "cpu")
    dep.write_bytes(b"changed")
    with pytest.raises(ValueError, match="integrity"):
        build_worker.validate_worker(tmp_path, "prism", "cpu")


def test_single_pass_keeps_owner_loaded():
    owner = object()
    with native.prepared_native_depth_scope(owner, "unused", 1) as target:
        assert target is owner


@pytest.mark.parametrize("event", ["success", "bad-handshake", "abort", "explicit-unload"])
def test_worker_ownership_and_restore(monkeypatch, tmp_path, event):
    path = tmp_path / "weights.gguf"
    write_gguf(path)
    trace = []
    from core.local_api_memory import RequestMemoryLimit
    from threading import Event

    class Owner:
        model = object()
        n_ctx = 128

        def unload_model(self):
            trace.append("unload original")
            self.model = None

        def load_model(self):
            trace.append("restore original")
            self.model = object()
            return True

    class Target:
        def __init__(self, *_):
            self.leased = self.owner_unloaded = False

        def load_model(self, cancelled):
            assert cancelled.__self__.backend is self
            trace.append("load target")
            return True

        def confirm(self):
            if event == "bad-handshake":
                raise UnsupportedRecurrenceError("missing handshake")

        def unload_model(self):
            if self.leased:
                self.owner_unloaded = True
            trace.append("unload target")

    monkeypatch.setattr(native, "_server", lambda *args: (path, "cpu"))
    monkeypatch.setattr(native, "_memory_check", lambda *args: None)
    monkeypatch.setattr(native, "_DepthTarget", Target)
    owner = Owner()
    guard = RequestMemoryLimit(owner, owner, {"enabled": False}, Event())
    try:
        with native.prepared_native_depth_scope(owner, path, 3, cancelled=guard.is_set) as target:
            assert owner.model is None
            if event == "abort":
                raise InterruptedError()
            if event == "explicit-unload":
                target.unload_model()
    except (InterruptedError, UnsupportedRecurrenceError):
        assert event in {"abort", "bad-handshake"}
    assert guard.backend is owner
    assert trace[:2] == ["unload original", "load target"]
    if event == "explicit-unload":
        assert owner.model is None and "restore original" not in trace
    else:
        assert trace[-2:] == ["unload target", "restore original"]
        assert owner.model is not None


def test_unloaded_native_backend_is_explicitly_unsupported():
    with pytest.raises(UnsupportedRecurrenceError):
        native.native_depth_scope(SimpleNamespace(), 3)


@pytest.mark.skipif(os.getenv("GITHUB_ACTIONS", "").lower() == "true"
                    or not os.getenv("STUDIO_DEPTH_TEST_WORKER") or not os.getenv("STUDIO_DEPTH_TEST_GGUF"),
                    reason="Local-only native model test requires an explicitly supplied worker and fixture")
def test_local_native_cache_matches_fresh_prefixes():
    """Exercise the installed C++ graph without a download. Run locally with a
    small selected text-model fixture; CI only compiles the native workers.
    """
    from core.gguf_metadata import inspect_gguf

    path = Path(os.environ["STUDIO_DEPTH_TEST_GGUF"])
    binary = Path(os.environ["STUDIO_DEPTH_TEST_WORKER"])
    info = inspect_gguf(str(path))
    owner = SimpleNamespace(n_ctx=256, n_gpu_layers=0, n_threads=2)
    results = []
    for passes in (1, 3):
        target = native._DepthTarget(owner, info, binary, passes, "gguf", "cpu", None)
        try:
            assert target.load_model(), target.last_error
            target.confirm()
            assert target.receipt["passes"] == passes
            ids = target.tokenizer.encode("test")
            # Suppress incomplete byte-token sequences so log probabilities are
            # returned at every step by the HTTP endpoint, even on byte vocabs.
            allowed = [i for i in range(35, 127)]
            options = {"temperature": 0, "ignore_eos": True, "return_tokens": True, "n_probs": 4,
                       "cache_prompt": False, "logit_bias": [[i, False] for i in range(info["vocab_size"])
                                                             if i not in allowed]}
            trace = target._request("/completion", {**options, "prompt": ids, "n_predict": 3})
            tokens = trace["tokens"]
            steps = trace["completion_probabilities"]
            assert len(tokens) == len(steps) == 3
            for position, token in enumerate(tokens):
                one = target._request("/completion", {**options, "prompt": ids + tokens[:position], "n_predict": 1})
                assert one["tokens"] == [token]
                fresh = one["completion_probabilities"][0]["top_logprobs"]
                cached = steps[position]["top_logprobs"]
                assert [x["id"] for x in fresh] == [x["id"] for x in cached]
                assert [x["logprob"] for x in fresh] == pytest.approx([x["logprob"] for x in cached], abs=0.002)
            results.append(steps[0]["top_logprobs"])
        finally:
            target.unload_model()
    assert results[0] != results[1]


def test_long_paths_enabled_before_parent_and_submodule_checkout(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(build_worker.subprocess, "run", lambda command, **kwargs: calls.append(command))
    monkeypatch.setattr(build_worker, "apply_patch", lambda path, revision: calls.append(["patch", str(path), revision]))
    source = tmp_path / "src"
    build_worker._checkout("bitnet", source)
    config = ["git", "-C", str(source), "config", "--local", "core.longpaths", "true"]
    assert calls.index(config) < next(i for i, command in enumerate(calls) if "checkout" in command)
    child_checkout = next(command for command in calls if "submodule" in command)
    assert child_checkout.index("core.longpaths=true") < child_checkout.index("submodule")
    submodule = source / "3rdparty/llama.cpp"
    assert calls[-2:] == [
        ["git", "-C", str(submodule), "config", "--local", "core.longpaths", "true"],
        ["patch", str(submodule), build_worker.BITNET],
    ]
    assert all("--global" not in command for command in calls)

def test_unbundled_visual_cpp_dependency_is_rejected(monkeypatch, tmp_path):
    binary = tmp_path / "llama-server.exe"
    binary.write_bytes(b"test fixture")
    monkeypatch.setattr(build_worker.shutil, "which", lambda executable: "dumpbin")
    monkeypatch.setattr(build_worker.subprocess, "check_output",
                        lambda *args, **kwargs: "  KERNEL32.dll\r\n  VCRUNTIME140_1.dll\r\n")
    with pytest.raises(ValueError, match="vcruntime140_1"):
        build_worker._verify_windows_crt(tmp_path)
    (tmp_path / "VCRUNTIME140_1.dll").write_bytes(b"bundled fixture")
    build_worker._verify_windows_crt(tmp_path)


def test_macos_build_sets_host_and_metal_deployment_target(monkeypatch, tmp_path):
    monkeypatch.setattr(build_worker.platform, "system", lambda: "Darwin")
    monkeypatch.setenv("MACOSX_DEPLOYMENT_TARGET", "26.0")
    monkeypatch.setattr(build_worker, "_checkout", lambda kind, source: None)
    commands = []

    def cmake(command, *, check, env):
        commands.append(command)
        assert env["MACOSX_DEPLOYMENT_TARGET"] == "15.0"
        if "--build" in command:
            raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(build_worker.subprocess, "run", cmake)
    with pytest.raises(subprocess.CalledProcessError):
        build_worker.build("gguf", "metal", tmp_path / "published", 2)
    assert "-DCMAKE_OSX_DEPLOYMENT_TARGET=15.0" in commands[0]
    assert "-DGGML_METAL_MACOSX_VERSION_MIN=15.0" in commands[0]
    assert len(commands) == 2


def test_macos_floor_checks_all_slices_and_adjacent_dylibs(monkeypatch, tmp_path):
    worker = tmp_path / "llama-server"
    worker.write_bytes(bytes.fromhex("cafebabe"))
    dylib = tmp_path / "plugins" / "backend.dylib"
    dylib.parent.mkdir()
    dylib.write_bytes(bytes.fromhex("cffaedfe"))
    (tmp_path / "kernels.metal").write_text("kernel source")
    outputs = {
        (worker.name, "arm64"): "cmd LC_BUILD_VERSION\n cmdsize 32\n platform MACOS\n minos 15.0\n sdk 26.5",
        (worker.name, "x86_64"): "cmd LC_VERSION_MIN_MACOSX\n cmdsize 16\n version 14.0\n sdk 26.5",
        (dylib.name, "arm64"): "cmd LC_BUILD_VERSION\n cmdsize 32\n platform 1\n minos 26.0\n sdk 26.5",
    }
    visited = set()

    def xcrun(command, *, text):
        binary = Path(command[-1]).name
        if command[1] == "lipo":
            return "arm64 x86_64" if binary == worker.name else "arm64"
        arch = command[command.index("-arch") + 1]
        visited.add((binary, arch))
        return "Load command 5\n      " + outputs[binary, arch] + "\n"

    monkeypatch.setattr(build_worker.subprocess, "check_output", xcrun)
    with pytest.raises(ValueError, match=r"backend.dylib .*requires macOS 26.0"):
        build_worker._verify_macos_deployment(tmp_path)
    outputs[dylib.name, "arm64"] = outputs[dylib.name, "arm64"].replace("minos 26.0", "minos 15.0.0")
    build_worker._verify_macos_deployment(tmp_path)
    assert visited == set(outputs)
    outputs[dylib.name, "arm64"] = outputs[dylib.name, "arm64"].replace("platform 1", "platform IOS")
    with pytest.raises(ValueError, match="different Apple platform"):
        build_worker._verify_macos_deployment(tmp_path)
