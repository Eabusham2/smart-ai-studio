import json
import stat
import zipfile
from pathlib import Path

import pytest

from core import native_media_backends as backends
from core import gguf_image_runtime as native


def test_native_archive_only_extracts_cli_and_safe_libraries(tmp_path):
    archive = tmp_path / 'asset.zip'
    stage = tmp_path / 'stage'
    stage.mkdir()
    with zipfile.ZipFile(archive, 'w') as z:
        z.writestr('build/bin/sd-cli', b'cli')
        z.writestr('build/bin/libggml.so.1', b'library')
        info = zipfile.ZipInfo('build/bin/libggml.so')
        info.create_system = 3
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        z.writestr(info, 'libggml.so.1')
        z.writestr('build/bin/sd-server', b'not used')
        z.writestr('start-server.sh', b'not used')
    backends._extract_cli(archive, stage, 'Linux')
    assert {p.name for p in stage.iterdir()} == {'sd-cli','libggml.so','libggml.so.1'}
    assert not (stage/'libggml.so').is_symlink()
    assert (stage/'libggml.so').read_bytes() == b'library'
    assert (stage/'sd-cli').stat().st_mode & stat.S_IXUSR


def test_native_archive_rejects_unsafe_links(tmp_path):
    archive = tmp_path/'bad.zip'
    stage=tmp_path/'stage';stage.mkdir()
    with zipfile.ZipFile(archive,'w') as z:
        z.writestr('build/bin/sd-cli', b'cli')
        info=zipfile.ZipInfo('build/bin/libggml.so');info.create_system=3;info.external_attr=(stat.S_IFLNK|0o777)<<16
        z.writestr(info,'../../outside')
    with pytest.raises(RuntimeError,match='Unsafe'):
        backends._extract_cli(archive,stage,'Linux')


def test_gpu_probe_requires_actual_amd_device(monkeypatch):
    monkeypatch.setattr(native,'probe_sd_cpp_runtime',lambda *a,**k:'CPU\tIntel CPU\nVulkan0\tAMD Radeon')
    with pytest.raises(RuntimeError,match='No real'):
        backends._device('sd-cli','hip',None)
    monkeypatch.setattr(native,'probe_sd_cpp_runtime',lambda *a,**k:'ROCm0\tAMD Radeon RX 9070\nCPU\tIntel CPU')
    assert backends._device('sd-cli','hip',None)[0]=='rocm0'


def test_unavailable_optional_runtime_preserves_original(monkeypatch):
    monkeypatch.delenv('SMARTAI_GGUF_MEDIA_DIR',raising=False)
    monkeypatch.delenv('SMARTAI_MEDIA_SYCL_DIR',raising=False)
    monkeypatch.delenv('SMARTAI_MEDIA_NATIVE_CONSERVATIVE',raising=False)
    monkeypatch.setattr(backends,'_UNAVAILABLE',set())
    monkeypatch.setattr(backends,'_amd_compatible',lambda: True)
    def failed(*_a,**_k):
        raise RuntimeError('driver failed')
    monkeypatch.setattr(backends,'_rocm_runtime',failed)
    assert backends.select_runtime(original=lambda **_:Path('old'))==(Path('old'),False)
    assert 'hip' in backends._UNAVAILABLE


def test_fallback_keeps_all_generation_parameters(monkeypatch):
    monkeypatch.setattr(native,'native_backend_arguments',lambda _exe:['--backend','vulkan0'])
    original=['amd','--backend','rocm0','--seed','123','--steps','8','--sigmas','1,0.1,0','--lora-apply-mode','at_runtime']
    assert backends.original_command(original,'old')==['old','--seed','123','--steps','8','--sigmas','1,0.1,0','--lora-apply-mode','at_runtime','--backend','vulkan0']


@pytest.mark.parametrize('system,gpu', [('Windows','140V'), ('Windows','130V'), ('Linux','140V'), ('Linux','130V')])
def test_arc_profile_scoped_to_matching_actual_gpu_and_image_family(monkeypatch, system, gpu):
    monkeypatch.setattr(backends.platform,'system',lambda:system)
    monkeypatch.delenv('SMARTAI_MEDIA_NATIVE_CONSERVATIVE',raising=False)
    monkeypatch.delenv('SMARTAI_GGUF_MEDIA_DIR',raising=False)
    monkeypatch.setattr(backends,'_DEVICE_LISTINGS',{})
    monkeypatch.setattr(native,'native_backend_arguments',lambda _:['--backend','vulkan0'])
    calls=[]
    monkeypatch.setattr(native,'run_gguf_media_command',lambda *a,**k:calls.append(a) or f'Vulkan0\tIntel(R) Arc(TM) {gpu} GPU (16GB)')
    assert backends.image_tuning_arguments('sd-cli','qwen_image_2_1',1024,1024)==[
        '--flash-attn','on','--conv-direct','auto,vae=on','--vae-tiling',
        '--vae-tile-size','640','--vae-tile-overlap','0.4']
    assert backends.image_tuning_arguments('sd-cli','qwen_image',1024,1024)==[]
    assert backends.image_tuning_arguments('sd-cli','qwen_image_2_1',2048,512)==['--flash-attn','on']
    monkeypatch.setenv('SMARTAI_MEDIA_NATIVE_CONSERVATIVE','1')
    assert backends.image_tuning_arguments('sd-cli','qwen_image_2_1',1024,1024)==[]
    monkeypatch.delenv('SMARTAI_MEDIA_NATIVE_CONSERVATIVE')
    monkeypatch.setattr(native,'native_backend_arguments',lambda _:['--backend','cuda0'])
    assert backends.image_tuning_arguments('sd-cli','qwen_image_2_1',1024,1024)==[]
    monkeypatch.setattr(native,'native_backend_arguments',lambda _:['--backend','vulkan0'])
    assert backends.image_tuning_arguments('sd-cli','z_image',1024,1024)==[]
    assert backends.image_tuning_arguments('sd-cli','qwen_image_2_1',512,512)==[]
    assert len(calls)==1
    monkeypatch.setattr(backends,'_DEVICE_LISTINGS',{})
    monkeypatch.setattr(native,'run_gguf_media_command',lambda *a,**k:'Vulkan0\tAMD Radeon\nVulkan1\tIntel Arc 140V GPU')
    assert backends.image_tuning_arguments('sd-cli','qwen_image_2_1',1024,1024)==[]


def test_replaced_runtime_is_not_retained_after_original_fallback(monkeypatch):
    import sys
    from types import SimpleNamespace
    from threading import Event

    original = lambda **_: Path('old')
    with monkeypatch.context() as scoped:
        scoped.setitem(sys.modules, 'core.gguf_image_runtime', SimpleNamespace())
        assert backends.select_runtime(original=original) == (Path('old'), False)
    # Once the injected runtime is gone, the real cancellation check must work.
    event = Event()
    event.set()
    with pytest.raises(native.GGUFMediaCancelled):
        backends.select_runtime(original=original, cancel_event=event)

@pytest.mark.parametrize("system", ["Windows", "Linux"])
@pytest.mark.parametrize("bf16,cap,coop,other_device,expected_full", [
    (1, 4294967292, True, False, True),
    (0, 4294967292, True, False, False),
    (1, 1073741820, True, False, False),
    (1, 4294967292, False, False, False),
    (1, 4294967292, True, True, False),
])
def test_arc_decode_profile_uses_verified_selected_gpu_capabilities(
        monkeypatch, system, bf16, cap, coop, other_device, expected_full):
    monkeypatch.setattr(backends.platform, "system", lambda: system)
    monkeypatch.delenv("SMARTAI_MEDIA_NATIVE_CONSERVATIVE", raising=False)
    monkeypatch.delenv("SMARTAI_GGUF_MEDIA_DIR", raising=False)
    monkeypatch.setattr(backends, "_DEVICE_LISTINGS", {})
    description = "Intel(R) Arc(TM) 140V GPU (16GB)"
    monkeypatch.setattr(native, "native_backend_arguments", lambda _: ["--backend", "vulkan0"])
    monkeypatch.setattr(native, "run_gguf_media_command", lambda *a, **k:
        f"ggml_vulkan: 0 = {description} (Intel Corporation) | bf16: {bf16} | matrix cores: KHR_coopmat\n"
        f"Vulkan0\t{description}")
    report = ("GPU0:\n\tdeviceName = " + ("Other GPU" if other_device else description)
        + f"\n\tmaxStorageBufferRange = {cap}\n\tshaderBFloat16Type = true\n"
        + f"\tshaderBFloat16CooperativeMatrix = {str(coop).lower()}\n"
        + "GPU1:\n\tdeviceName = Microsoft Direct3D12\n\tmaxStorageBufferRange = 134217728\n")
    monkeypatch.setattr(backends, "_vulkaninfo_text", lambda: report, raising=False)
    args = backends.image_tuning_arguments("sd-cli", "qwen_image_2_1", 1024, 1024)
    assert ("--vae-tiling" not in args) == expected_full
    assert args[:2] == ["--flash-attn", "on"]
    assert "--vae-tiling" in backends.image_tuning_arguments("sd-cli", "qwen_image_2_1", 1536, 1024)

@pytest.mark.parametrize("system,mark,gpu,min_subgroup,layout,expected", [
    ("Windows", "xe-neutral-mask-v1", "Intel(R) Arc(TM) 140V GPU (16GB)", 16, True, True),
    ("Linux", "xe-neutral-mask-v1", "Intel Arc B580", 16, True, True),
    ("Windows", "xe-neutral-mask-v1", "Intel Arc A770", 8, True, False),
    ("Windows", "xe-neutral-mask-v1", "Intel Arc 140V", 16, False, False),
    ("Windows", "", "Intel Arc 140V", 16, True, False),
    ("Windows", "xe-neutral-mask-v1", "AMD Radeon", 16, True, False),
    ("Darwin", "xe-neutral-mask-v1", "Intel Arc 140V", 16, True, False),
])
def test_xe_unmasked_attention_gates_actual_device(monkeypatch, tmp_path, system, mark, gpu,
                                                  min_subgroup, layout, expected):
    executable = tmp_path / "sd-cli"
    (tmp_path / native.RECEIPT_NAME).write_text(json.dumps({"backend": "vulkan",
                                                           "xe_unmasked_attention": mark}))
    monkeypatch.setattr(backends.platform, "system", lambda: system)
    monkeypatch.delenv("SMARTAI_MEDIA_NATIVE_CONSERVATIVE", raising=False)
    monkeypatch.delenv("SMARTAI_GGUF_MEDIA_DIR", raising=False)
    monkeypatch.setattr(backends, "_DEVICE_LISTINGS", {})
    monkeypatch.setattr(native, "native_backend_arguments", lambda _: ["--backend", "vulkan0"])
    monkeypatch.setattr(native, "run_gguf_media_command", lambda *a, **k:
        f"ggml_vulkan: 0 = {gpu} | fp16: 1 | warp size: 32 | shared memory: 49152 | matrix cores: KHR_coopmat\n"
        f"Vulkan0\t{gpu}")
    monkeypatch.setattr(backends, "_vulkaninfo_text", lambda:
        f"GPU0:\n deviceName = {gpu}\n vendorID = 0x8086\n minSubgroupSize = {min_subgroup}\n"
        f" cooperativeMatrix = true\n workgroupMemoryExplicitLayout = true\n"
        f" workgroupMemoryExplicitLayout16BitAccess = {str(layout).lower()}\n")
    assert backends.xe_unmasked_attention_capable(executable) == expected

@pytest.mark.parametrize("backend,marker,expected",[
    ("vulkan0", "identity-scale-v1", True),
    ("vulkan1", "identity-scale-v1", True),
    ("cuda0", "identity-scale-v1", False),
    ("vulkan0", "", False),
])
def test_identity_scale_all_compatible_vulkan_devices(monkeypatch, tmp_path, backend, marker, expected):
    executable = tmp_path/"sd-cli"
    (tmp_path/native.RECEIPT_NAME).write_text(json.dumps(
        {"backend": "vulkan", "identity_scale": marker}))
    monkeypatch.setattr(backends.platform, "system", lambda: "Windows")
    monkeypatch.delenv("SMARTAI_MEDIA_NATIVE_CONSERVATIVE", raising=False)
    monkeypatch.delenv("SMARTAI_GGUF_MEDIA_DIR", raising=False)
    monkeypatch.setattr(native, "native_backend_arguments", lambda _: ["--backend", backend])
    assert backends.identity_scale_capable(executable) is expected
    monkeypatch.setenv("SMARTAI_MEDIA_NATIVE_CONSERVATIVE", "1")
    assert not backends.identity_scale_capable(executable)

@pytest.mark.parametrize('marker,uma,capable,expected',[
    ('xe2-quant-wide-v1',1,True,True),('xe2-quant-wide-v1',0,True,False),
    ('xe2-quant-wide-v1',1,False,False),('',1,True,False),
])
def test_xe_quant_tile_requires_integrated_gpu_and_receipt(monkeypatch,tmp_path,marker,uma,capable,expected):
    executable=tmp_path/'sd-cli'
    (tmp_path/native.RECEIPT_NAME).write_text(json.dumps({'backend':'vulkan','xe_quant_tile':marker}))
    monkeypatch.setattr(backends,'xe_unmasked_attention_capable',lambda *a,**k:capable)
    monkeypatch.setattr(native,'native_backend_arguments',lambda _:['--backend','vulkan0'])
    monkeypatch.setattr(backends,'_DEVICE_LISTINGS',{str(executable.absolute()):f'ggml_vulkan: 0 = Intel Arc 140V | uma: {uma} | fp16: 1'})
    assert backends.xe_quant_tile_capable(executable) is expected
