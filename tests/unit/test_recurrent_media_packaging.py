"""Native Pro media receipts must bind the actual shipped code and files."""
import json
import os
from pathlib import Path
import shutil

import pytest
import yaml

from tools import bundled_recurrent_media as bundle
from tools.native_depth import build_media_worker as builder


def fixture_worker(path):
    path.mkdir()
    native = builder.ordinary
    executable = "sd-cli.exe" if os.name == "nt" else "sd-cli"
    for name in (executable, "dependency.bin"):
        (path / name).write_bytes(b"offline native media fixture")
    receipt = {"schema": 1, "source_commit": native.SD_CPP_COMMIT, "ggml_commit": native.GGML_COMMIT,
               "source_archives": [list(item) for item in native.SOURCE_ARCHIVES],
               "platform": native.platform.system(), "machine": native._machine(), "native_probe": "passed",
               "files": {name: native._sha256(path / name) for name in (executable, "dependency.bin")},
               "studio_depth": {"abi": builder.ABI, "build_key": builder.build_key()}}
    (path / native.RECEIPT_NAME).write_text(json.dumps(receipt), encoding="utf-8")
    return executable


def test_recurrent_media_is_a_separate_relocatable_verified_bundle(tmp_path, monkeypatch):
    source = tmp_path / "source"
    filename = fixture_worker(source)
    monkeypatch.setattr(bundle, "validate_worker", lambda path, **_: builder.validate_worker(path, probe=False))
    code = tmp_path / "code"
    ordinary = code / "runtime/gguf-media"
    ordinary.mkdir(parents=True)
    (ordinary / filename).write_bytes(b"original runtime unchanged")
    target = "Windows-x86_64" if os.name == "nt" else "Linux-x86_64"
    installed = bundle.embed_recurrent_media(code, target, source=source)
    relocated = tmp_path / "relocated with spaces"
    shutil.move(str(code), relocated)
    validated = builder.validate_worker(relocated / installed.relative_to(code), probe=False)
    assert validated.read_bytes() == b"offline native media fixture"
    assert (relocated / ordinary.relative_to(code) / filename).read_bytes() == b"original runtime unchanged"


@pytest.mark.parametrize("fault", ["dependency", "patch", "extra", "missing"])
def test_changed_or_incomplete_pro_media_cannot_ship(tmp_path, monkeypatch, fault):
    source = tmp_path / "source"
    fixture_worker(source)
    if fault == "dependency":
        (source / "dependency.bin").write_bytes(b"wrong bytes")
    elif fault == "patch":
        path = source / builder.ordinary.RECEIPT_NAME
        receipt = json.loads(path.read_text())
        receipt["studio_depth"]["build_key"] = "old source"
        path.write_text(json.dumps(receipt))
    elif fault == "extra":
        (source / "unrecorded.dll").write_bytes(b"extra dependency")
    else:
        (source / "dependency.bin").unlink()
    monkeypatch.setattr(bundle, "validate_worker", lambda path, **_: builder.validate_worker(path, probe=False))
    with pytest.raises((ValueError, RuntimeError, OSError)):
        bundle.embed_recurrent_media(tmp_path / "code", "Linux-x86_64", source=source)
    assert not (tmp_path / "code").exists()


@pytest.mark.skipif(os.name == "nt", reason="POSIX artifact executable modes")
def test_downloaded_media_worker_is_verified_then_made_executable(tmp_path, monkeypatch):
    source = tmp_path / "downloaded artifact"
    filename = fixture_worker(source)
    executable = source / filename
    executable.write_text("#!/bin/sh\nprintf '%s\\n' '" + builder.ABI + "'\n", encoding="utf-8")
    executable.chmod(0o644)
    receipt_path = source / builder.ordinary.RECEIPT_NAME
    receipt = json.loads(receipt_path.read_text())
    receipt["files"][filename] = builder.ordinary._sha256(executable)
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    device_probes = []
    monkeypatch.setattr(builder.ordinary, "probe_sd_cpp_runtime", lambda path: device_probes.append(path))

    installed = bundle.embed_recurrent_media(tmp_path / "app with spaces", "Linux-x86_64", source=source)

    # The real ABI subprocess ran on the copied file after its mode was fixed.
    assert device_probes == [installed / filename]
    assert (installed / filename).stat().st_mode & 0o777 == 0o755
    assert executable.stat().st_mode & 0o777 == 0o644
    assert builder.ordinary._sha256(installed / filename) == receipt["files"][filename]


def test_all_native_media_builds_gate_packaging_without_generating_on_ci():
    root = Path(__file__).resolve().parents[2]
    jobs = yaml.safe_load((root / ".github/workflows/ci-build-release.yml").read_text())["jobs"]
    job = jobs["recurrent-media-build"]
    assert {item["target"] for item in job["strategy"]["matrix"]["include"]} == {
        "Linux-x86_64", "Windows-x86_64", "macOS-arm64"}
    assert "recurrent-media-build" in jobs["package"]["needs"]
    assert "needs.recurrent-media-build.result == 'success'" in jobs["package"]["if"]
    commands = "\n".join(step.get("run", "") for step in job["steps"])
    assert "tools.native_depth.build_media_worker" in commands
    assert "huggingface" not in commands and "generate" not in commands


def test_exact_reviewed_legacy_media_receipt_still_verifies(tmp_path, monkeypatch):
    source = tmp_path / "legacy"
    filename = fixture_worker(source)
    key = builder._legacy_pro_media_key()
    assert key == "7aca71e180fa56dec4ee3b72c3d096f9277dfd922e30e41e75040c4d0a941667"
    path = source / builder.ordinary.RECEIPT_NAME
    receipt = json.loads(path.read_text())
    receipt["studio_depth"]["build_key"] = key
    path.write_text(json.dumps(receipt))
    assert builder.validate_worker(source, probe=False) == source / filename
    # The compatibility key is confined to exact current source inputs.
    different = tmp_path / "different-builder.py"
    different.write_text("# altered compiler source\n")
    monkeypatch.setattr(builder.ordinary, "__file__", str(different))
    assert builder._legacy_pro_media_key() is None
    with pytest.raises(ValueError, match="build does not match"):
        builder.validate_worker(source, probe=False)
