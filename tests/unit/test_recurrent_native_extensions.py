"""Execution evidence and exact publisher ternary layouts, without model generation."""
import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import threading
from types import SimpleNamespace
import zipfile

import pytest

from core import recurrent_depth_native as native
from core import recurrent_depth_native_media as media
from core.recurrent_depth import UnsupportedRecurrenceError
from core.recurrent_depth_bitnet import packed_tile_layout
from tools.native_depth import build_media_worker

ROOT = Path(__file__).resolve().parents[2]


def test_native_media_requires_successful_proof_before_publishing(tmp_path):
    command = ["sd-cli", "--steps", "19", "--seed", "2", "-p", "sample"]
    routed, receipt = media.configure(command, 3, tmp_path)
    assert routed[0] == command[0] and routed[5:] == command[1:]
    assert command == ["sd-cli", "--steps", "19", "--seed", "2", "-p", "sample"]
    with pytest.raises(RuntimeError, match="evidence"):
        media.read_execution(receipt, "wan", 3)
    receipt.write_text("wan 8 3 2 3\n" * 2)
    report = media.read_execution(receipt, "wan", 3)
    assert report["executed"] and report["actual_passes"] == 3 and report["denoiser_evaluations"] == 2
    assert (report["physical_depth"], report["window_start"], report["window_end"]) == (8, 3, 5)
    with pytest.raises(RuntimeError, match="recurrent window"):
        media.read_execution(receipt, "wan", 4)
    with pytest.raises(RuntimeError, match="architecture"):
        media.read_execution(receipt, "qwen_image", 3)
    for invalid in (True, 0, 1, 65):
        with pytest.raises(ValueError):
            media.configure(command, invalid, tmp_path)


def test_recurrent_media_rejects_unexpected_bundle_directory(tmp_path):
    (tmp_path / "unreceipted").mkdir()
    with pytest.raises(ValueError, match="regular files"):
        build_media_worker.validate_worker(tmp_path, probe=False)


def test_windows_recurrent_media_configures_static_crt_before_project(tmp_path, monkeypatch):
    work = tmp_path / "work"
    source = work / "source"
    source.mkdir(parents=True)
    (source / ".studio-depth-patch").write_text(build_media_worker.build_key(), encoding="utf-8")
    monkeypatch.setattr(build_media_worker.platform, "system", lambda: "Windows")
    commands = []

    def record_configuration(command, **kwargs):
        commands.append(command)
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(build_media_worker.subprocess, "run", record_configuration)
    with pytest.raises(subprocess.CalledProcessError):
        build_media_worker.build_runtime(tmp_path / "worker", backend="cpu", work_dir=work, cmake="cmake")
    config, = commands
    assert "-DCMAKE_POLICY_DEFAULT_CMP0091=NEW" in config
    assert "-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded" in config


def test_native_projector_only_attached_for_review_and_cancels(monkeypatch, tmp_path):
    model = tmp_path / "model.gguf"
    projector = tmp_path / "mmproj.gguf"
    for file in (model, projector):
        file.write_bytes(b"fixture")
    owner = SimpleNamespace(mmproj_path=str(projector))
    info = {"model_path": str(model), "layer_count": 8}
    def target():
        return native._DepthTarget(owner, info, tmp_path / "server", 3, "prism", "cpu", None)
    monkeypatch.setenv("SMARTAI_DEPTH_VISION_RECEIPT", "ambient")
    ordinary = target()
    assert ordinary.projector is None
    assert "SMARTAI_DEPTH_VISION_RECEIPT" not in ordinary._runtime_env()
    with native.native_media_review_request():
        reviewer = target()
        assert reviewer.projector == projector.resolve()
        assert reviewer._runtime_env()["SMARTAI_DEPTH_VISION_RECEIPT"] == str(reviewer.vision_receipt)
        reviewer.is_loaded = True
        reviewer.receipt = {"passes": 3}
        started, cancelled, interrupted = (threading.Event() for _ in range(3))
        reviewer.vision_cancelled = cancelled.is_set
        monkeypatch.setattr(reviewer, "cancel_generation", interrupted.set)
        def blocked(*args):
            started.set()
            assert interrupted.wait(3)
            raise ConnectionError("socket shutdown")
        from core.engines.gguf_engine import GGUFReasoningBackend
        monkeypatch.setattr(GGUFReasoningBackend, "review_media_input", blocked)
        def abort():
            if started.wait(3):
                cancelled.set()
        timer = threading.Thread(target=abort)
        timer.start()
        with pytest.raises(InterruptedError):
            reviewer.review_media_input(str(projector), "image")
        timer.join()
        proof = reviewer.vision_receipt
    assert not proof.parent.exists()


def test_packed_layout_checks_source_shape_and_size(monkeypatch, tmp_path):
    from core import recurrent_depth_bitnet as packed
    path = tmp_path / "checkpoint.gguf"
    info = {"model_path": str(path), "files": [str(path)], "quantization_types": [42, 1]}
    projection = {"name": "blk.1.attn_q.weight", "shape": [320, 128], "bytes": 20000, "type": 42}
    monkeypatch.setattr(packed, "_single", lambda *args: {"tensors": [projection]})
    with pytest.raises(UnsupportedRecurrenceError, match="tile layout"):
        packed_tile_layout(SimpleNamespace(), info)
    (tmp_path / "kernel_config.ini").write_text("[Kernels_0]\nm=128\nk=320\nbm=64\nbk=96\nbmm=32\n")
    assert packed_tile_layout(SimpleNamespace(), info) == "128,320,64,96,32"
    projection["bytes"] = 44
    with pytest.raises(UnsupportedRecurrenceError, match="truncated"):
        packed_tile_layout(SimpleNamespace(), info)


@pytest.mark.skipif(os.name == "nt" or not shutil.which("cc"), reason="requires a POSIX C compiler")
def test_tl_coefficients_match_microsoft_publisher_layouts(tmp_path):
    # Archived bytes were produced by preprocess_weights_tl1/tl2 in Microsoft's
    # pinned converter from the deterministic ternary values below. Cover 32- and
    # 64-row TL1 tiles and both signed triplets and remainder pairs in TL2.
    c_source = tmp_path / "check.c"
    c_source.write_text("""
#define STUDIO_TL_DECODER_ONLY
#include "bitnet-tile.h"
int check(const unsigned char * bytes, int type, int m, int k, int bm, int bk, int bmm) {
    struct studio_tl_layout tile = {m,k,bm,bk,bmm};
    for (int r = 0; r < m; ++r) {
        for (int c = 0; c < k; ++c) {
            int expected = (r*11 + c*7 + (r/5)*(c/7) + r/8) % 3 - 1;
            if (studio_tl_value(bytes, type, &tile, r, c) != expected) return 0;
        }
    }
    return 1;
}
""")
    library = tmp_path / "libcheck.so"
    subprocess.run(["cc", "-shared", "-fPIC", "-O2", "-I", str(ROOT / "tools/native_depth"),
                    "-o", str(library), str(c_source)], check=True)
    check = ctypes.CDLL(str(library)).check
    check.argtypes = [ctypes.c_char_p] + [ctypes.c_int]*6
    shapes = ((38,128,320,64,64,32), (38,256,512,128,128,64),
              (42,128,320,64,96,32), (42,64,384,32,96,32))
    with zipfile.ZipFile(ROOT / "tests/fixtures/bitnet-ternary-tiles.zip") as archive:
        for kind, m, k, bm, bk, bmm in shapes:
            assert check(archive.read(f"{kind}-{m}-{k}.bin"), kind, m, k, bm, bk, bmm)
