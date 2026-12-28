"""Native media routing and process contracts without pretrained weights."""
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import zipfile

import pytest
from PIL import Image

from core import gguf_image_runtime as runtime
from tools import build_gguf_media_runtime as builder


@pytest.mark.parametrize("script", ["build_gguf_media_runtime.py", "build_release_package.py"])
def test_packaging_entry_points_need_only_the_standard_library(script):
    entry = Path(__file__).resolve().parents[2] / "tools" / script
    result = subprocess.run([sys.executable, "-I", "-S", str(entry), "--help"],
                            capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout


@pytest.fixture
def selected(tmp_path):
    primary = tmp_path / "primary model with spaces"
    primary.mkdir()
    (primary / "selected.gguf").write_bytes(b"tiny selected diffusion fixture")
    info = {"repo_id": "fixture/selected", "repo_revision": "a" * 40,
            "path": str(primary), "model_path": str(primary),
            "download_required_files": ["selected.gguf"], "gguf_architecture": "z_image",
            "download_components": [], "component_paths": {}, "component_files": {}}
    for role, filename in (("llm", "encoder.gguf"), ("vae", "decoder.safetensors"),
                           ("llm_vision", "encoder.mmproj-Q8_0.gguf")):
        folder = tmp_path / (role + " component")
        folder.mkdir()
        path = folder / filename
        path.write_bytes(b"tiny companion fixture")
        info["download_components"].append({"role": role, "repo_id": "fixture/" + role,
                                             "revision": "b" * 40, "required_files": [filename]})
        info["component_paths"][role] = str(folder)
        info["component_files"][role] = [str(path)]
    return info


@pytest.fixture
def native_fixture(tmp_path, monkeypatch):
    # Replace only heavyweight model allocation. The real subprocess runner,
    # argv, local artifact checks, PNG decoder and atomic publication remain.
    script = tmp_path / "native fixture.py"
    script.write_text(r'''
import argparse, os
from pathlib import Path
from PIL import Image
p = argparse.ArgumentParser()
p.add_argument('--diffusion-model'); p.add_argument('--llm'); p.add_argument('--vae')
p.add_argument('--llm_vision'); p.add_argument('-r', action='append', default=[])
p.add_argument('-W', type=int); p.add_argument('-H', type=int); p.add_argument('-o')
p.add_argument('-p'); p.add_argument('-n'); p.add_argument('--steps'); p.add_argument('--seed')
p.add_argument('--cfg-scale'); p.add_argument('--sampling-method'); p.add_argument('--scheduler')
p.add_argument('--flow-shift'); p.add_argument('--auto-fit')
p.add_argument('--sigmas'); p.add_argument('--lora-model-dir'); p.add_argument('--lora-apply-mode')
p.add_argument('--preview'); p.add_argument('--preview-path'); p.add_argument('--preview-interval')
a = p.parse_args()
assert os.environ['HF_HUB_OFFLINE'] == os.environ['TRANSFORMERS_OFFLINE'] == '1'
for file in (a.diffusion_model, a.llm, a.vae):
    assert Path(file).is_file() and Path(file).stat().st_size
for file in a.r:
    with Image.open(file) as img:
        assert img.format == 'PNG' and img.mode == ('RGBA' if a.sigmas else 'RGB')
if a.sigmas:
    assert a.lora_apply_mode == 'at_runtime'
    assert (Path(a.lora_model_dir) / 'turbo.safetensors').read_bytes()
    assert '<lora:turbo.safetensors:1>' in a.p
print('  |################| 9/9 - 55.00MB/s', flush=True)
if a.preview:
    assert a.preview == 'proj' and a.preview_interval == '1'
    import time
    Image.new('RGB', (16,16), (90,20,10)).save(a.preview_path)
    print('  |====>           | 1/4 - 1.00it/s', flush=True)
    time.sleep(0.2)
    Image.new('RGB', (16,16), (10,90,20)).save(a.preview_path)
else:
    print('  |====>           | 1/4 - 1.00it/s', flush=True)
print('  |================| 4/4 - 1.00it/s', flush=True)
behavior = os.environ.get('SMARTAI_TEST_NATIVE_OUTPUT', 'valid')
if behavior == 'missing':
    raise SystemExit(0)
if behavior == 'corrupt':
    Path(a.o).write_bytes(b'not a decoded image')
else:
    size = (a.W, a.H) if behavior == 'valid' else (32, 32)
    image = Image.new('RGBA' if a.sigmas else 'RGB', size, (220, 30, 10, 75) if a.sigmas else (220, 30, 10))
    image.putpixel((0, 0), (20, 30, 200, 75) if a.sigmas else (20, 30, 200))
    image.save(a.o, format='PNG')
''', encoding="utf-8")
    real_run = runtime.run_gguf_media_command
    commands = []

    def execute(command, **options):
        commands.append([str(arg) for arg in command])
        return real_run([sys.executable, str(script), *command[1:]], **options)

    monkeypatch.setattr(runtime, "ensure_sd_cpp_runtime", lambda **_kwargs: Path("sd-cli"))
    monkeypatch.setattr(runtime, "run_gguf_media_command", execute)
    return commands


@pytest.mark.parametrize("architecture,edit", [("z_image", False), ("qwen_image", False), ("qwen_image", True)])
def test_exact_components_generate_real_decoded_output(selected, native_fixture, tmp_path, architecture, edit):
    selected["gguf_architecture"] = architecture
    if architecture == "z_image":
        selected["download_components"] = [item for item in selected["download_components"] if item["role"] != "llm_vision"]
        for field in ("component_paths", "component_files"):
            selected[field].pop("llm_vision")
    prompt = 'a paper boat; $(not a shell) "quoted"'
    source = tmp_path / "original reference.webp"
    Image.new("RGB", (96, 80), (5, 60, 80)).save(source)
    before = source.read_bytes()
    destination = tmp_path / "output with spaces.png"
    updates = []
    result = runtime.generate_gguf_image(selected, prompt, destination, width=128, height=64,
                                         steps=4, seed=0, reference_images=[source] if edit else None,
                                         progress_callback=lambda value, text: updates.append((value, text)))
    assert result["status"] == "success"
    with Image.open(destination) as image:
        assert image.format == "PNG" and image.size == (128, 64)
        assert image.getpixel((0, 0)) == (20, 30, 200)
    command = native_fixture[0]
    assert command[command.index("-p") + 1] == prompt
    assert command[command.index("--seed") + 1] == "0"
    assert command[command.index("--diffusion-model") + 1] == str(Path(selected["path"]) / "selected.gguf")
    assert command[command.index("--llm") + 1] == selected["component_files"]["llm"][0]
    if architecture == "qwen_image":
        assert command[command.index("--llm_vision") + 1] == selected["component_files"]["llm_vision"][0]
    else:
        assert "--llm_vision" not in command
    assert ("-r" in command) == edit
    assert command[command.index("--scheduler") + 1] == ("discrete" if architecture == "z_image" else "beta")
    assert source.read_bytes() == before
    assert [text for _, text in updates if text.startswith("Sampling")] == ["Sampling step 1/4", "Sampling step 4/4"]
    assert not list(tmp_path.glob(".smartai-gguf-*"))


@pytest.mark.parametrize("behavior", ["missing", "corrupt", "wrong_size"])
def test_invalid_native_output_never_replaces_user_file(selected, native_fixture, tmp_path, monkeypatch, behavior):
    destination = tmp_path / "keep.png"
    destination.write_bytes(b"existing user output")
    monkeypatch.setenv("SMARTAI_TEST_NATIVE_OUTPUT", behavior)
    with pytest.raises((RuntimeError, OSError)):
        runtime.generate_gguf_image(selected, "a paper boat", destination, width=64, height=64)
    assert destination.read_bytes() == b"existing user output"


def test_missing_companion_fails_before_runtime_execution(selected, monkeypatch, tmp_path):
    Path(selected["component_files"]["vae"][0]).unlink()
    monkeypatch.setattr(runtime, "ensure_sd_cpp_runtime", lambda **_kwargs: pytest.fail("Incomplete model reached native runtime"))
    with pytest.raises(RuntimeError, match="missing or empty"):
        runtime.generate_gguf_image(selected, "boat", tmp_path / "output.png")


@pytest.mark.parametrize("edit", [False, True])
def test_qwen_omni_turbo_uses_pinned_lora_unstretched_schedule_and_preserves_alpha(
        selected, native_fixture, tmp_path, edit):
    from config.media_models import media_download_metadata
    repo = "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized"
    catalog = media_download_metadata(repo)
    assert catalog["inference_steps"] == 8 and catalog["guidance_scale"] == 1.0
    assert catalog["download_required_files"] == ["qwen-image-2.1-step90000-Q4_K_M.gguf"]
    assert catalog["download_bytes"] == 12_007_818_904
    adapter = next(item for item in catalog["download_components"] if item["role"] == "turbo_lora")
    assert adapter["repo_id"] == "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1"
    assert adapter["required_files"] == ["chatrlabs-omni-turbo-8step-fp32.safetensors"]
    selected.update(gguf_architecture="qwen_image_2_1", inference_steps=8)
    lora = tmp_path / "turbo.safetensors"
    lora.write_bytes(b"exact adapter fixture")
    selected["download_components"].append({**adapter, "required_files": [lora.name]})
    selected["component_paths"]["turbo_lora"] = str(tmp_path)
    selected["component_files"]["turbo_lora"] = [str(lora)]
    reference = tmp_path / "transparent.png"
    Image.new("RGBA", (96, 64), (1, 2, 3, 40)).save(reference)
    destination = tmp_path / "generated.png"
    runtime.generate_gguf_image(selected, "a transparent paper boat", destination,
                               reference_images=[reference] if edit else None)
    command = native_fixture[0]
    assert command[command.index("--steps") + 1] == "8"
    assert command[command.index("--cfg-scale") + 1] == "1"
    assert command[command.index("--sampling-method") + 1] == "euler"
    assert "--flow-shift" not in command
    sigmas = [float(value) for value in command[command.index("--sigmas") + 1].split(",")]
    assert sigmas == pytest.approx([1, .933358293, .857191977, .769301982, .666755818,
                                   .545554016, .400096293, .222291574, 0])
    assert runtime._qwen_omni_turbo_sigmas(8, 768, 1152) != runtime._qwen_omni_turbo_sigmas(8, 1024, 1024)
    with Image.open(destination) as image:
        assert image.mode == "RGBA" and image.getpixel((0, 0)) == (20, 30, 200, 75)


def test_qwen_21_rejects_misaligned_size_and_unselected_lora(selected, monkeypatch, tmp_path):
    selected["gguf_architecture"] = "qwen_image_2_1"
    monkeypatch.setattr(runtime, "ensure_sd_cpp_runtime", lambda **_: pytest.fail("Invalid request reached runtime"))
    with pytest.raises(ValueError, match="multiples of 32"):
        runtime.generate_gguf_image(selected, "boat", tmp_path / "out.png", width=80, height=64)
    with pytest.raises(ValueError, match="preset"):
        runtime.generate_gguf_image(selected, "boat <lora:unselected:1>", tmp_path / "out.png")


def test_mismatched_component_mapping_cannot_select_another_file(selected, monkeypatch, tmp_path):
    selected["component_files"]["llm"] = selected["component_files"]["vae"]
    monkeypatch.setattr(runtime, "ensure_sd_cpp_runtime", lambda **_kwargs: pytest.fail("Mismatched selection reached native runtime"))
    with pytest.raises(ValueError, match="installed selection"):
        runtime.generate_gguf_image(selected, "boat", tmp_path / "output.png")


def test_runner_drains_real_steps_retains_ffmpeg_tail_and_never_claims_completion():
    updates = []
    output = runtime.run_gguf_media_command(
        [sys.executable, "-c", "print('|###| 9/9 - 3.00MB/s'); print('|==>| 1/2 - 2.00it/s'); "
         "print('|===| 2/2 - 2.00it/s'); print('|==>| 1/2 - 2.00it/s'); print('frame=17'); print('progress=end')"],
        progress_callback=lambda value, text: updates.append((value, text)), timeout=10)
    assert "frame=17" in output and "progress=end" in output
    assert [text for _, text in updates] == ["Sampling step 1/2", "Sampling step 2/2", "Sampling step 1/2"]
    values = [value for value, _ in updates]
    assert values == sorted(values) and max(values) < 1
    assert runtime.owned_process_ids() == []


def test_runner_cancellation_terminates_its_actual_owned_child(monkeypatch):
    event = threading.Event()
    seen = []
    popen = runtime.subprocess.Popen

    def capture(*args, **kwargs):
        child = popen(*args, **kwargs)
        seen.append(child)
        return child

    monkeypatch.setattr(runtime.subprocess, "Popen", capture)
    timer = threading.Timer(0.2, event.set)
    timer.start()
    try:
        with pytest.raises(runtime.GGUFMediaCancelled):
            runtime.run_gguf_media_command([sys.executable, "-c", "import time; time.sleep(30)"],
                                           cancel_event=event, timeout=10)
    finally:
        timer.cancel()
    assert seen[0].poll() is not None and runtime.owned_process_ids() == []


def test_runner_preserves_native_failure_detail():
    with pytest.raises(RuntimeError, match="unsupported fixture tensor"):
        runtime.run_gguf_media_command([sys.executable, "-c", "print('unsupported fixture tensor'); raise SystemExit(3)"], timeout=10)


def test_bundle_validates_every_native_dependency(tmp_path):
    executable = "sd-cli.exe" if os.name == "nt" else "sd-cli"
    for name in (executable, "native-library.dll"):
        (tmp_path / name).write_bytes(b"small native bundle fixture")
    receipt = {"schema": 1, "source_commit": runtime.SD_CPP_COMMIT, "ggml_commit": runtime.GGML_COMMIT,
               "source_archives": [list(item) for item in runtime.SOURCE_ARCHIVES],
               "platform": runtime.platform.system(), "machine": runtime._machine(), "native_probe": "passed",
               "files": {name: runtime._sha256(tmp_path / name) for name in (executable, "native-library.dll")}}
    (tmp_path / runtime.RECEIPT_NAME).write_text(json.dumps(receipt))
    assert runtime.validate_runtime_bundle(tmp_path)[0] == tmp_path / executable
    (tmp_path / "native-library.dll").write_bytes(b"changed dependency")
    with pytest.raises(RuntimeError, match="failed verification"):
        runtime.validate_runtime_bundle(tmp_path)


def test_source_archive_rejects_traversal_and_skips_example_images(tmp_path):
    safe = tmp_path / "safe.zip"
    with zipfile.ZipFile(safe, "w") as archive:
        archive.writestr("publisher/src/model.cpp", "fixture")
        archive.writestr("publisher/assets/example.png", "not a build input")
    builder._extract_source(safe, tmp_path / "source")
    assert (tmp_path / "source/src/model.cpp").read_text() == "fixture"
    assert not (tmp_path / "source/assets").exists()
    unsafe = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(unsafe, "w") as archive:
        archive.writestr("publisher/../escape", "bad")
    with pytest.raises(RuntimeError, match="Unsafe path"):
        builder._extract_source(unsafe, tmp_path / "untrusted")
    assert not (tmp_path / "escape").exists()


def test_mac_build_keeps_deployment_floor_and_source_identity(monkeypatch, tmp_path):
    monkeypatch.setattr(builder.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(builder, "_machine", lambda: "arm64")
    command = builder._configure_command("cmake", tmp_path / "source", tmp_path / "build", "metal")
    assert "-DCMAKE_OSX_DEPLOYMENT_TARGET=14.0" in command
    assert "-DGGML_METAL_EMBED_LIBRARY=ON" in command
    assert "-DSD_METAL=ON" in command
    assert "-DGIT_EXE=OFF" in command
    assert "-DSDCPP_BUILD_COMMIT=" + runtime.SD_CPP_COMMIT in command


def test_auto_backend_requires_a_vulkan_sdk_and_keeps_cpu_fallback(monkeypatch, capsys):
    monkeypatch.setattr(builder.platform, "system", lambda: "Linux")
    monkeypatch.setattr(builder, "_vulkan_sdk_available", lambda: False)
    assert builder.select_backend() == "cpu"
    assert "CPU backend" in capsys.readouterr().out
    with pytest.raises(RuntimeError, match="Vulkan SDK"):
        builder.select_backend("vulkan")
    monkeypatch.setattr(builder, "_vulkan_sdk_available", lambda: True)
    assert builder.select_backend() == "vulkan"


def test_auto_backend_rejects_old_or_incomplete_sdk(tmp_path, monkeypatch):
    monkeypatch.setenv("VULKAN_SDK", str(tmp_path))
    monkeypatch.setattr(builder.shutil, "which", lambda _name: None)
    for name, value in {
        "Bin/glslc.exe": "fixture compiler", "Include/vulkan/vulkan.hpp": "fixture C++ headers",
        "Include/vulkan/vulkan_core.h": "old Vulkan 1.3.204 headers",
        "Lib/cmake/SPIRV-Headers/SPIRV-HeadersConfig.cmake": "fixture CMake package",
    }.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value)
    assert not builder._vulkan_sdk_available()
    (tmp_path / "Include/vulkan/vulkan_core.h").write_text(
        "VkPhysicalDevicePipelineRobustnessFeaturesEXT VkPhysicalDeviceFaultFeaturesEXT")
    assert builder._vulkan_sdk_available()
    (tmp_path / "Lib/cmake/SPIRV-Headers/SPIRV-HeadersConfig.cmake").unlink()
    assert not builder._vulkan_sdk_available()


def test_cuda_cutlass_gitlink_is_pinned_and_only_materialized_for_cuda(tmp_path, monkeypatch):
    requests = []
    destinations = []
    monkeypatch.setattr(builder, "_download_source", lambda url, path, sha: requests.append((url, sha)))
    monkeypatch.setattr(builder, "_extract_source", lambda archive, path: destinations.append(path))
    source = tmp_path / "source"
    builder._materialize_media_sources(tmp_path, source, "vulkan")
    assert destinations == [source, source / "ggml"]
    candidates = runtime.media_source_archives("cuda")
    assert candidates[:-1] == runtime.SOURCE_ARCHIVES
    assert candidates[-1] == runtime.CUTLASS_SOURCE_ARCHIVE
    assert runtime.CUTLASS_COMMIT in candidates[-1][1]
    requests.clear()
    destinations.clear()
    builder._materialize_media_sources(tmp_path, source, "cuda")
    assert destinations == [source, source / "ggml", source / "thirdparty" / "cutlass"]
    assert requests[-1] == candidates[-1][1:]


def test_cuda_receipt_requires_pinned_cutlass_source(tmp_path):
    executable = "sd-cli.exe" if os.name == "nt" else "sd-cli"
    (tmp_path / executable).write_bytes(b"small native bundle fixture")
    receipt = {"schema": 1, "source_commit": runtime.SD_CPP_COMMIT, "ggml_commit": runtime.GGML_COMMIT,
               "source_archives": [list(item) for item in runtime.SOURCE_ARCHIVES],
               "platform": runtime.platform.system(), "machine": runtime._machine(),
               "backend": "cuda", "native_probe": "compiled",
               "files": {executable: runtime._sha256(tmp_path / executable)}}
    path = tmp_path / runtime.RECEIPT_NAME
    path.write_text(json.dumps(receipt))
    with pytest.raises(RuntimeError, match="does not match"):
        runtime.validate_runtime_bundle(tmp_path)
    receipt["source_archives"] = [list(item) for item in runtime.media_source_archives("cuda")]
    path.write_text(json.dumps(receipt))
    assert runtime.validate_runtime_bundle(tmp_path)[0] == tmp_path / executable


def test_native_live_preview_delivers_two_distinct_sampling_snapshots(selected, native_fixture, tmp_path):
    selected["gguf_architecture"]="qwen_image"
    preview = []
    dest = tmp_path / "live.png"
    result = runtime.generate_gguf_image(selected, "test", dest, width=128, height=64,
        steps=4, preview_callback=preview.append)
    assert result["status"] == "success" and dest.is_file()
    assert [item["image"].getpixel((0,0)) for item in preview] == [(90,20,10),(10,90,20)]
    assert all("latent projection" in item["label"] for item in preview)
    assert native_fixture[0][native_fixture[0].index("--preview-interval")+1] == "1"


def test_tuned_image_failure_retries_exact_original_command(selected,native_fixture,tmp_path,monkeypatch):
    from core import native_media_backends
    tuning = ['--flash-attn','on','--conv-direct','auto,vae=on','--vae-tiling',
              '--vae-tile-size','640','--vae-tile-overlap','0.4']
    monkeypatch.setattr(native_media_backends,'image_tuning_arguments',lambda *a,**k:tuning)
    original=runtime.run_gguf_media_command
    attempts=[]
    def run(argv,**kwargs):
        attempts.append([str(v) for v in argv])
        if '--flash-attn' in argv:
            raise RuntimeError('simulated tuned GPU allocation failure')
        return original(argv,**kwargs)
    monkeypatch.setattr(runtime,'run_gguf_media_command',run)
    result=runtime.generate_gguf_image(selected,'same prompt',tmp_path/'retry.png',width=64,height=64,steps=4,seed=23)
    assert result['status']=='success'
    assert len(attempts)==2 and attempts[0][:-len(tuning)]==attempts[1]


def test_full_frame_profile_failure_tries_tiled_before_original(selected,native_fixture,tmp_path,monkeypatch):
    from core import native_media_backends
    monkeypatch.setattr(native_media_backends,"image_tuning_arguments",lambda *a,**k:["--flash-attn","on"])
    # Simulate the exact tested Qwen profile without allocating real models.
    monkeypatch.setattr(native_media_backends,"image_tuning_fallback_arguments",lambda *a, **k:[
        "--flash-attn","on","--conv-direct","auto,vae=on","--vae-tiling",
        "--vae-tile-size","640","--vae-tile-overlap","0.4"],raising=False)
    attempts=[]
    original=runtime.run_gguf_media_command
    def run(argv, **kwargs):
        attempts.append([str(v) for v in argv])
        if "--flash-attn" in argv and "--vae-tiling" not in argv:
            raise RuntimeError("full VAE allocation failed")
        if "--vae-tiling" in argv:
            return original(argv[:-9],**kwargs)
        return original(argv,**kwargs)
    monkeypatch.setattr(runtime,"run_gguf_media_command",run)
    result=runtime.generate_gguf_image(selected,"same prompt",tmp_path/"retry-tile.png",width=64,height=64,steps=4,seed=23)
    assert result["status"]=="success"
    assert len(attempts)==2 and "--vae-tiling" in attempts[1]
    assert attempts[0][:-2]==attempts[1][:-9]


def test_xe_unmasked_attention_env_is_per_process(monkeypatch):
    monkeypatch.setenv("SMARTAI_XE_UNMASKED_ATTENTION", "1")
    command = [sys.executable, "-c", "import os; print(os.environ.get('SMARTAI_XE_UNMASKED_ATTENTION', 'off'))"]
    assert "off" in runtime.run_gguf_media_command(command, timeout=10)
    assert "1" in runtime.run_gguf_media_command(command, timeout=10, xe_unmasked_attention=True)


def test_xe_attention_failure_keeps_exact_generation_args(selected, native_fixture, tmp_path, monkeypatch):
    from core import native_media_backends
    monkeypatch.setattr(native_media_backends, "xe_unmasked_attention_capable", lambda *a, **k: True)
    attempts = []
    original = runtime.run_gguf_media_command
    def run(argv, **kwargs):
        attempts.append(([str(v) for v in argv], kwargs.get("xe_unmasked_attention", False)))
        if kwargs.get("xe_unmasked_attention"):
            raise RuntimeError("simulated Xe kernel failure")
        return original(argv, **kwargs)
    monkeypatch.setattr(runtime, "run_gguf_media_command", run)
    result = runtime.generate_gguf_image(selected, "same prompt", tmp_path/"xe-fallback.png",
                                         width=64, height=64, steps=4, seed=23)
    assert result["status"] == "success"
    assert len(attempts) == 2 and attempts[0][0] == attempts[1][0]
    assert attempts[0][1] is True and attempts[1][1] is False


def test_xe_mask_patch_refuses_unknown_source(tmp_path):
    source = tmp_path/"ggml/src"
    source.mkdir(parents=True)
    file = source/"ggml.c"
    file.write_bytes(builder._XE_MASK_ANCHOR)
    with pytest.raises(RuntimeError, match="Unexpected pinned GGML"):
        builder._apply_xe_mask_patch(tmp_path)
    assert file.read_bytes() == builder._XE_MASK_ANCHOR


def test_identity_scale_env_is_per_process(monkeypatch):
    monkeypatch.setenv("SMARTAI_MEDIA_IDENTITY_SCALE","1")
    command = [sys.executable, "-c", "import os; print(os.environ.get('SMARTAI_MEDIA_IDENTITY_SCALE', 'off'))"]
    assert "off" in runtime.run_gguf_media_command(command, timeout=10)
    assert "1" in runtime.run_gguf_media_command(command, timeout=10, identity_scale=True)


def test_identity_scale_opt_in_and_exact_fallback(selected,native_fixture,tmp_path,monkeypatch):
    from core import native_media_backends
    monkeypatch.setattr(native_media_backends,"identity_scale_capable",lambda *_a, **_k:True)
    attempts=[]
    original=runtime.run_gguf_media_command
    def execute(argv,**kwargs):
        attempts.append(([str(a) for a in argv],kwargs.get("identity_scale",False)))
        if kwargs.get("identity_scale"):
            raise RuntimeError("simulated optimized graph failure")
        return original(argv,**kwargs)
    monkeypatch.setattr(runtime,"run_gguf_media_command",execute)
    result=runtime.generate_gguf_image(selected,"same prompt",tmp_path/"identity-fallback.png",width=64,height=64,steps=4,seed=23)
    assert result["status"]=="success"
    assert len(attempts)==2 and attempts[0][0]==attempts[1][0]
    assert attempts[0][1] and not attempts[1][1]


def test_xe_quant_tile_env_and_unknown_source(monkeypatch,tmp_path):
    monkeypatch.setenv('SMARTAI_XE_FP16_TILE_EXPERIMENT','256x128')
    command=[sys.executable,'-c',"import os; print(os.environ.get('SMARTAI_XE_FP16_TILE_EXPERIMENT','off'))"]
    assert 'off' in runtime.run_gguf_media_command(command,timeout=10)
    assert '256x128' in runtime.run_gguf_media_command(command,timeout=10,xe_quant_tile=True)
    source=tmp_path/'ggml/src/ggml-vulkan'; source.mkdir(parents=True)
    file=source/'ggml-vulkan.cpp'; file.write_bytes(builder._XE_QUANT_TILE_ANCHOR)
    with pytest.raises(RuntimeError,match='Unexpected pinned Vulkan'):
        builder._apply_xe_quant_tile_patch(tmp_path)
    assert file.read_bytes()==builder._XE_QUANT_TILE_ANCHOR


def test_xe_quant_tile_failure_restores_exact_generation(selected,native_fixture,tmp_path,monkeypatch):
    from core import native_media_backends
    monkeypatch.setattr(native_media_backends,'xe_unmasked_attention_capable',lambda *a,**k:True)
    monkeypatch.setattr(native_media_backends,'xe_quant_tile_capable',lambda *a,**k:True)
    attempts=[]; original=runtime.run_gguf_media_command
    def run(argv,**kwargs):
        attempts.append(([str(v) for v in argv],kwargs.get('xe_quant_tile',False)))
        if kwargs.get('xe_quant_tile'): raise RuntimeError('simulated tile failure')
        return original(argv,**kwargs)
    monkeypatch.setattr(runtime,'run_gguf_media_command',run)
    result=runtime.generate_gguf_image(selected,'same prompt',tmp_path/'tile-fallback.png',width=64,height=64,steps=4,seed=23)
    assert result['status']=='success'
    assert len(attempts)==2 and attempts[0][0]==attempts[1][0] and attempts[0][1] and not attempts[1][1]


def test_windows_native_media_uses_owned_python_openssl_pair_without_mutating_path(tmp_path):
    root = tmp_path / 'owned python'
    dlls = root / 'DLLs'
    dlls.mkdir(parents=True)
    env = {'PATH': 'existing', 'OTHER': 'untouched'}
    (dlls / 'libssl-3-x64.dll').write_bytes(b'fixture')
    assert runtime.native_media_loader_env(env, 'sd-cli.exe', windows=True, python_root=root) is env
    (dlls / 'libcrypto-3-x64.dll').write_bytes(b'fixture')
    result = runtime.native_media_loader_env(env, 'sd-cli.exe', windows=True, python_root=root)
    assert result == {'PATH': str(dlls) + ';existing', 'OTHER': 'untouched'}
    assert env['PATH'] == 'existing'
    assert runtime.native_media_loader_env(env, 'sd-cli.exe', windows=False, python_root=root) is env
    assert runtime.native_media_loader_env(env, 'ffmpeg.exe', windows=True, python_root=root) is env
