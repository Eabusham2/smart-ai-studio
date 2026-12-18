"""Offline contracts. The HTTP child is a fixture, not an inference or speed test."""
import hashlib
from pathlib import Path
import subprocess
import sys

import pytest

from core.engines import cafe_eagle4 as cafe
from core.lossless_speed_control import normalize_options
from core.mlx_mtp import MLXMTP
from core.speculative_runtime import plan_speculation, TARGET_SHA256
from tests.unit.test_lossless_app_integration import engine_for, pro_module


def test_local_mode_is_separate_from_mtp_and_legacy_paths():
    options = normalize_options({'eagle4_gguf_server_path': '/new/server', 'speculative_server_path': '/old/server'})
    assert options['speculative_mode'] == 'auto'
    assert normalize_options({'speculative_mode': cafe.MODE}, base=options)['speculative_server_path'] == '/old/server'
    assert plan_speculation('auto', target_sha256=TARGET_SHA256).active_mode == 'lookup'
    mtp = MLXMTP()
    mtp.head = object()
    before = mtp.telemetry()
    with pytest.raises(ValueError, match='not.*EAGLE-4|no.*EAGLE-4'):
        mtp.configure(None, None, {'bonsai25_mtp': True}, mode=cafe.MODE)
    assert mtp.telemetry() == before


def artifacts(tmp_path, monkeypatch):
    target, draft, server = (tmp_path / name for name in ('renamed target.gguf', 'head.gguf', 'trusted-server.exe'))
    target.write_bytes(b'fixture-target'); draft.write_bytes(b'fixture-draft'); server.touch(); server.chmod(0o755)
    monkeypatch.setattr(cafe, '_TARGETS', {target.stat().st_size: hashlib.sha256(target.read_bytes()).hexdigest()})
    monkeypatch.setattr(cafe, '_DRAFTS', {draft.stat().st_size: hashlib.sha256(draft.read_bytes()).hexdigest()})
    return target, draft, server


def test_bad_bytes_and_unsafe_executable_paths_rejected_before_start(tmp_path, monkeypatch):
    target, draft, server = artifacts(tmp_path, monkeypatch)
    for path in ('llama-server', '', None):
        with pytest.raises(ValueError, match='absolute'):
            cafe.CafeEagle4Backend(str(target), path, draft_model_path=str(draft))
    def forbidden(*_, **__):
        raise AssertionError('must not start processes for wrong weights')
    monkeypatch.setattr(subprocess, 'Popen', forbidden)
    model = cafe.CafeEagle4Backend(str(target), str(server), draft_model_path=str(draft))
    draft.write_bytes(b'Fixture-draft')
    with pytest.raises(ValueError, match='draft'):
        model.preflight()
    assert model.get_speculative_telemetry()['mode'] == 'none'


@pytest.mark.parametrize('fixture_mode', ['configured', 'no_draft', 'wrong_owner'])
def test_owned_server_requires_live_draft_and_shuts_down(tmp_path, monkeypatch, fixture_mode, pro_module):
    target, draft, server = artifacts(tmp_path, monkeypatch)
    child_script = Path(__file__).parents[1] / 'fixtures' / 'eagle4_cafe_server.py'
    real = subprocess.Popen
    def start(argv, *args, **kwargs):
        assert argv[0] == str(server)
        return real([sys.executable, str(child_script), *argv[1:]], *args, **kwargs)
    monkeypatch.setattr(subprocess, 'Popen', start)
    monkeypatch.setenv('TEST_E4_CAFE_CASE', fixture_mode)
    monkeypatch.setenv('LLAMA_ARG_SPEC_TYPE', 'draft-mtp')
    engine, _ = engine_for(pro_module, loaded=False)
    engine.settings.auto_download = True
    engine.lossless_speed_options.update(speculative_mode=cafe.MODE, eagle4_gguf_server_path=str(server),
                                        eagle4_gguf_draft_path=str(draft), speculative_server_path="legacy-keep")
    # Model metadata is not allowed to supply local executables, the draft or a replacement target.
    info = {'backend_family': 'gguf', 'eagle4_gguf_server_path': 'not-trusted', 'draft_model_path': 'legacy'}
    result = engine.load_model('Qwen3.8 GGUF fixture', model_path=str(target), model_info=info)
    model = engine.gguf_backend
    assert isinstance(model, cafe.CafeEagle4Backend), result
    try:
        assert (result['status'] == 'loaded') is (fixture_mode == 'configured'), result
        stats = model.get_speculative_telemetry()
        assert stats['mode'] == (cafe.MODE if fixture_mode == 'configured' else 'none')
        assert stats['speedup'] is None and stats['output_equivalence_measured'] is False
        assert bool(model.owned_process_ids()) is (fixture_mode == 'configured')
        if fixture_mode == 'configured':
            assert not model.training_ready() and engine.active_input_modalities == {'text'}
            assert list(model.stream_generate_tokens('fixture request', max_tokens=4)) == ['fixture']
            stats = model.get_speculative_telemetry()
            assert stats['draft_tokens_accepted'] == 1 and stats['draft_tokens_proposed'] == 2
            assert model.last_generation['usage']['completion_tokens'] == 1
    finally:
        engine.unload_model()
    assert not model.owned_process_ids()
