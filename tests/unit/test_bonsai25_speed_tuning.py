"""Synthetic native calibration lifecycle and real server-event counters.

No pretrained model is downloaded or inference performance asserted here.
"""
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from core import bonsai_speed_tuning as tune
from core.engines.bonsai25_engine import Bonsai25ReasoningBackend
from core.engines.prism_speculative_engine import PrismSpeculativeReasoningBackend
from core.generation_metrics import RequestMetrics, TokenMeter, observe_server_event
from core.gui_response_telemetry import response_footer
from core.speed_tuning import SpeedProfileStore, SpeedSample
from core.speculative_runtime import SpeculativePlan


def fixture_backend(monkeypatch, tmp_path):
    backend = Bonsai25ReasoningBackend(str(tmp_path / 'model.gguf'), str(tmp_path / 'llama-server'))
    backend._plan = SpeculativePlan('auto', 'mtp', 'target_digest', None, 2)
    backend._native_help = '--batch-size --ubatch-size --flash-attn --cache-prompt --cache-reuse --cache-ram'
    backend._tune_devices = ['Vulkan0: Intel Arc']
    backend._profile_fingerprint = 'measured-runtime-fingerprint'
    backend._execution_profile = tune.baseline_profile(backend)
    backend.is_loaded = True
    backend.last_generation = {'status': 'completed', 'usage': {'completion_tokens': 99}}
    backend.last_generation_metrics = {'ttft_s': 123.0}
    launched = []

    def restart(profile, stopped, timeout):
        assert timeout > 0 and not stopped()
        launched.append(dict(profile))
        backend._execution_profile = dict(profile)
        backend.is_loaded = True

    backend._restart_profile = restart
    backend._unload_locked = lambda: setattr(backend, 'is_loaded', False)
    store = SpeedProfileStore(str(tmp_path / 'profiles.json'))
    monkeypatch.setattr(tune, '_store', lambda: store)
    monkeypatch.setattr(tune, '_memory_ok', lambda _: True)
    return backend, launched, store


def test_retune_measures_and_caches_only_repeatably_improved_matching_output(monkeypatch, tmp_path):
    backend, launched, store = fixture_backend(monkeypatch, tmp_path)
    baseline = tune.baseline_profile(backend)
    candidate = {**baseline, 'bonsai_draft': 4}
    monkeypatch.setattr(tune, 'candidates', lambda *_: [candidate])
    calls = []

    def measure(owner, stopped):
        assert owner._calibrating and not stopped()
        profile = dict(owner._execution_profile)
        calls.append(profile)
        owner.last_generation = {'status': 'completed', 'usage': {'completion_tokens': 24}}
        return (SpeedSample(128, 24, .8 if profile == candidate else 1.0,
                            1.5 if profile == candidate else 2.0, 'same output'),
                {'draft_tokens_proposed': 30, 'draft_tokens_accepted': 22})

    monkeypatch.setattr(tune, '_measure', measure)
    assert backend.configure_auto_speed()['status'] == 'configured'
    assert calls == [] and launched == []  # ordinary load never benchmarks or reloads
    result = backend.configure_auto_speed(force=True)
    assert result['status'] == 'improved' and result['settings'] == candidate
    assert result['gain_pct'] > 20 and len(result['trials']) == 1
    assert launched == [candidate, baseline, candidate]
    assert calls == [baseline]*3 + [candidate]*3 + [baseline]*2
    assert backend.last_generation_metrics == {'ttft_s': 123.0}
    assert backend.last_generation['usage']['completion_tokens'] == 99
    assert not backend._calibrating and not backend._prefix_reusable
    saved = store.get(backend._profile_fingerprint)
    assert saved == backend._cached_profile
    fresh, launched, _ = fixture_backend(monkeypatch, tmp_path)
    tune.apply_cached_profile(fresh)
    assert fresh._execution_profile == candidate and not launched
    command = fresh._build_command(8123)
    assert command[command.index('--spec-draft-n-max') + 1] == '4'
    assert command[command.index('-m') + 1] == fresh.model_path
    assert command[command.index('-c') + 1] == str(fresh.n_ctx)
    assert command[command.index('--cache-type-k') + 1] == 'f16'
    assert command[command.index('--cache-reuse') + 1] == '0'
    assert command[command.index('--cache-ram') + 1] == '0'


def test_greedy_output_difference_rejects_faster_result(monkeypatch, tmp_path):
    backend, launched, _ = fixture_backend(monkeypatch, tmp_path)
    baseline = tune.baseline_profile(backend)
    candidate = {**baseline, 'bonsai_draft': 4}
    monkeypatch.setattr(tune, 'candidates', lambda *_: [candidate])
    monkeypatch.setattr(tune, '_measure', lambda owner, stopped: (
        SpeedSample(128, 24, .5 if owner._execution_profile == candidate else 1,
                    1 if owner._execution_profile == candidate else 2,
                    'changed' if owner._execution_profile == candidate else 'baseline'), {}))
    result = backend.configure_auto_speed(force=True)
    assert result['status'] == 'baseline' and result['settings'] == baseline
    assert not result['trials'][0]['accepted']
    assert launched == [candidate, baseline]


def test_cancel_restores_previous_profile_and_does_not_cache_partial(monkeypatch, tmp_path):
    backend, launched, store = fixture_backend(monkeypatch, tmp_path)
    initial = tune.baseline_profile(backend)
    candidate = {**initial, 'bonsai_draft': 4}
    cancelled = threading.Event()
    monkeypatch.setattr(tune, 'candidates', lambda *_: [candidate])

    def measure(owner, stopped):
        if owner._execution_profile == candidate:
            cancelled.set()
        return SpeedSample(128, 24, 1, 2, 'same'), {}

    monkeypatch.setattr(tune, '_measure', measure)
    result = backend.configure_auto_speed(force=True, cancelled=cancelled.is_set)
    assert result['status'] == 'cancelled' and result['settings'] == initial
    assert launched == [candidate, initial]
    assert not store.get(backend._profile_fingerprint)


def test_manual_draft_length_fixed_and_unsupported_flags_not_tried(monkeypatch, tmp_path):
    backend, _, _ = fixture_backend(monkeypatch, tmp_path)
    backend.max_draft_tokens = 7
    initial = tune.baseline_profile(backend)
    assert all(value['bonsai_draft'] == 7 for value in tune.candidates(backend, initial))
    assert any(value['bonsai_batch'] == 1024 and value['bonsai_ubatch'] == 256 for value in tune.candidates(backend, initial))
    backend._native_help = ''
    assert tune.candidates(backend, initial) == []


def test_publisher_exact_prefix_toggle_cold_on_cancel_and_strict_unchanged(monkeypatch, tmp_path):
    backend, _, _ = fixture_backend(monkeypatch, tmp_path)
    assert backend._completion_payload('prompt', 16, .7, .8)['cache_prompt'] is False

    def stream(owner, *args, **kwargs):
        owner.last_generation = {'status': 'completed', 'stop_type': 'eos'}
        yield 'done'

    monkeypatch.setattr(PrismSpeculativeReasoningBackend, 'stream_generate_tokens', stream)
    assert list(backend.stream_generate_tokens('prompt')) == ['done']
    assert backend._completion_payload('prompt', 16, .7, .8)['cache_prompt'] is True
    backend._calibrating = True
    assert backend._completion_payload('prompt', 16, .7, .8)['cache_prompt'] is False
    backend._calibrating = False
    backend.cancel_generation()
    assert backend._completion_payload('prompt', 16, .7, .8)['cache_prompt'] is False
    backend._native_help = ""
    assert not backend.configure_native_prompt_reuse(True)
    backend._prefix_reusable = True
    assert backend._completion_payload('prompt', 16, .7, .8)['cache_prompt'] is False
    backend.configure_native_prompt_reuse(False)
    backend._prefix_reusable = True
    assert backend._completion_payload('prompt', 16, .7, .8)['cache_prompt'] is False
    strict = PrismSpeculativeReasoningBackend('strict.gguf', 'server')
    assert strict._completion_payload('prompt', 16, .7, .8)['cache_prompt'] is False


def test_real_native_counter_event_reports_full_logical_prompt_ttft_and_acceptance():
    clock = [0.0]
    meter = TokenMeter(clock=lambda: clock[0], prompt_tokens=796)
    clock[0] = 1.328
    observe_server_event(meter, {'content': 'first', 'tokens': [1]})
    clock[0] = 8.0
    observe_server_event(meter, {'tokens_predicted': 64, 'timings': {
        'cache_n': 792, 'prompt_n': 4, 'draft_n': 61, 'draft_n_accepted': 32, 'predicted_per_second': 10.97}})
    meter.finish()
    snapshot = RequestMetrics(clock=lambda: clock[0]).update(meter.snapshot())
    assert meter.snapshot()['prompt_tokens'] == 796
    assert snapshot['cached_prompt_tokens'] == 792
    assert snapshot['draft_tokens_proposed'] == 61 and snapshot['draft_tokens_accepted'] == 32
    # Request clock starts before native invocation in the UI; this fixture
    # verifies native meter TTFT independently and uses it for the footer.
    snapshot['ttft_s'] = meter.snapshot()['ttft_s']
    footer = response_footer(snapshot)
    assert 'TTFT 1.33s' in footer and 'Draft accepted 32/61 (52.5%)' in footer
    assert 'cached prompt 792' in footer
