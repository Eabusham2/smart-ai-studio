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
