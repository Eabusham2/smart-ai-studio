"""Validate complete, relocatable worker artifacts without executing a model."""
import hashlib
import json
import os
import platform
from pathlib import Path
import shutil

import pytest
import yaml

from tools.bundled_recurrent_depth import KINDS, embed_recurrent_depth
from tools.native_depth.build_worker import SOURCES, build_key, validate_worker
from tools.native_depth.patch_runtime import BITNET


def worker(root, kind, device="cpu"):
    directory = root / kind / device
    directory.mkdir(parents=True)
    filename = "llama-server.exe" if os.name == "nt" else "llama-server"
    (directory / filename).write_bytes(b"model-free artifact fixture " + kind.encode())
    (directory / "upstream-LICENSE").write_text("MIT fixture", encoding="utf-8")
    (directory / "kernel-data").write_bytes(b"required adjacent runtime data")
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.iterdir()}
    receipt = {"schema": 1, "build_key": build_key(kind, device), "source": SOURCES[kind][1],
               "llama_revision": BITNET if kind == "bitnet" else SOURCES[kind][1],
               "system": platform.system(), "machine": platform.machine().lower(), "files": files}
    (directory / "studio-depth-worker.json").write_text(json.dumps(receipt), encoding="utf-8")
    return directory, filename


def test_bundle_preserves_all_families_and_adjacent_dependencies_after_relocation(tmp_path):
    source, code = tmp_path / "artifacts", tmp_path / "code with spaces"
    for kind in KINDS:
        worker(source, kind)
    # The Linux target layout is also the portable CPU-worker layout on Windows.
    target = "Windows-x86_64" if os.name == "nt" else "Linux-x86_64"
    result = embed_recurrent_depth(code, target, source=source)
    relocated = tmp_path / "relocated"
    shutil.move(str(code), relocated)
    for kind in KINDS:
        installed = relocated / result.relative_to(code) / kind / "cpu"
        binary = validate_worker(installed, kind, "cpu")
        assert binary.read_bytes().endswith(kind.encode())
        assert (installed / "kernel-data").read_bytes() == b"required adjacent runtime data"


@pytest.mark.parametrize("fault", ["binary", "dependency", "extra", "source", "missing-family"])
def test_incomplete_stale_or_tampered_worker_aborts_before_packaging(tmp_path, fault):
    source, code = tmp_path / "artifacts", tmp_path / "code"
    for kind in KINDS:
        directory, filename = worker(source, kind)
    if fault == "binary":
        (directory / filename).write_bytes(b"changed")
    elif fault == "dependency":
        (directory / "kernel-data").unlink()
    elif fault == "extra":
        (directory / "unreceipted-library").write_bytes(b"new")
    elif fault == "source":
        receipt = directory / "studio-depth-worker.json"
        value = json.loads(receipt.read_text())
        value["build_key"] = "old-source"
        receipt.write_text(json.dumps(value))
    else:
        shutil.rmtree(source / "bitnet")
    with pytest.raises((ValueError, OSError)):
        embed_recurrent_depth(code, "Linux-x86_64", source=source)
    assert not code.exists()


def test_ci_requires_every_platform_family_before_packaging():
    root = Path(__file__).resolve().parents[2]
    jobs = yaml.safe_load((root / ".github/workflows/ci-build-release.yml").read_text())["jobs"]
    build = jobs["recurrent-build"]
    assert set(build["strategy"]["matrix"]["kind"]) == set(KINDS)
    assert set(build["strategy"]["matrix"]["target"]) == {
        "Linux-x86_64", "Windows-x86_64", "macOS-arm64"}
    assert "recurrent-build" in jobs["package"]["needs"]
    assert "needs.recurrent-build.result == 'success'" in jobs["package"]["if"]
    msvc = next(step for step in build["steps"] if step.get("uses", "").startswith("ilammy/msvc-dev-cmd@"))
    # CUDA 12.8 requires the supported VS 2022 toolset for all Windows workers.
    assert msvc["with"]["toolset"] == "14.44"
    commands = "\n".join(step.get("run", "") for step in build["steps"])
    assert "tools/native_depth/build_worker.py" in commands
    assert "generate" not in commands and "huggingface" not in commands
