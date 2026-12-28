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
    backend._native_help = '--batch-size --ubatch-size --flash-attn --cache-prompt --cache-reuse --cache-ram --spec-draft-p-min'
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
    candidate = {**baseline, 'bonsai_draft': 5}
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
    assert command[command.index('--spec-draft-n-max') + 1] == '5'
    assert command[command.index('-m') + 1] == fresh.model_path
    assert command[command.index('-c') + 1] == str(fresh.n_ctx)
    assert command[command.index('--cache-type-k') + 1] == 'f16'
    assert command[command.index('--cache-reuse') + 1] == '0'
    assert command[command.index('--cache-ram') + 1] == '0'


def test_seeded_sample_output_difference_rejects_faster_result(monkeypatch, tmp_path):
    backend, launched, _ = fixture_backend(monkeypatch, tmp_path)
    baseline = tune.baseline_profile(backend)
    candidate = {**baseline, 'bonsai_draft': 5}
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
    candidate = {**initial, 'bonsai_draft': 5}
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
    assert any(value.get('bonsai_draft_pmin_pct') == 11 for value in tune.candidates(backend, initial))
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


def _budget_fixture(monkeypatch, tmp_path, *, budget, candidate_rate=2.0, timeout_second=False):
    backend, launched, store = fixture_backend(monkeypatch, tmp_path)
    initial = tune.baseline_profile(backend)
    choices = [{**initial, 'bonsai_draft': 1}, {**initial, 'bonsai_draft': 5},
               {**initial, 'bonsai_batch': 256, 'bonsai_ubatch': 256}]
    monkeypatch.setattr(tune, 'candidates', lambda *_: choices)
    now = [0.0]
    monkeypatch.setattr(tune, 'time', SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(tune, '_budget', lambda: budget)
    backend._last_native_load_seconds = 15.0
    calls = []

    def restart(profile, stopped, timeout):
        assert timeout > 0 and not stopped()
        launched.append(dict(profile))
        now[0] += 140.0 if timeout_second and profile == choices[1] else 15.0
        backend._execution_profile = dict(profile)
        backend.is_loaded = True

    def measure(owner, stopped):
        calls.append(dict(owner._execution_profile))
        now[0] += 5.0
        rate = candidate_rate if owner._execution_profile == choices[0] else 1.0
        return SpeedSample(128, 24, 1.0 / rate, 2.0 / rate, 'same output'), {}

    backend._restart_profile = restart
    monkeypatch.setattr(tune, '_measure', measure)
    return backend, initial, choices, launched, calls, store


@pytest.mark.parametrize('candidate_rate', [.5, 2.0])
def test_adaptive_budget_keeps_only_completed_comparisons(monkeypatch, tmp_path, candidate_rate):
    backend, initial, choices, launched, calls, store = _budget_fixture(
        monkeypatch, tmp_path, budget=130, candidate_rate=candidate_rate)
    result = backend.configure_auto_speed(force=True)
    winning = choices[0] if candidate_rate > 1 else initial
    assert result['status'] == ('improved' if candidate_rate > 1 else 'baseline')
    assert result['settings'] == winning and result['candidates_checked'] == 1
    assert result['candidate_count'] == 3 and result['partial']
    assert 'Compared 1/3' in result['message']
    assert choices[1] not in launched and choices[2] not in launched
    assert calls == [initial]*3 + [choices[0]]*3 + [initial]*2
    record = store.get(backend._profile_fingerprint)
    assert record['settings'] == winning and len(record['trials']) == 1
    from core.gui_speed_tuning import format_speed_status
    assert 'Compared 1/3' in format_speed_status({**record, 'cached': True})


def test_unexpected_deadline_preserves_previous_fully_validated_winner(monkeypatch, tmp_path):
    backend, initial, choices, launched, calls, store = _budget_fixture(
        monkeypatch, tmp_path, budget=200, timeout_second=True)
    result = backend.configure_auto_speed(force=True)
    assert result['status'] == 'improved' and result['settings'] == choices[0]
    assert result['candidates_checked'] == 1 and result['partial']
    assert choices[1] in launched and choices[2] not in launched
    assert len(result['trials']) == 2 and result['trials'][0]['validated'] is True
    assert result['trials'][1]['validated'] is False and not result['trials'][1]['accepted']
    assert store.get(backend._profile_fingerprint)['settings'] == choices[0]
    assert calls == [initial]*3 + [choices[0]]*3 + [initial]*2


def test_budget_refuses_first_candidate_if_complete_comparison_cannot_fit(monkeypatch, tmp_path):
    backend, initial, choices, launched, calls, store = _budget_fixture(monkeypatch, tmp_path, budget=60)
    result = backend.configure_auto_speed(force=True)
    assert result['status'] == 'configured' and result['candidates_checked'] == 0
    assert result['partial'] and 'Compared 0/3' in result['message']
    assert launched == [] and calls == [initial]*3
    assert store.get(backend._profile_fingerprint) is None


def test_publisher_template_preserves_structured_history_and_fails_closed(monkeypatch, tmp_path):
    from core.full_context_hardening import install
    backend, *_ = fixture_backend(monkeypatch, tmp_path)
    backend._process = SimpleNamespace(poll=lambda: None)
    backend._install_proxy()
    received = []
    def request(path, payload):
        received.append((path, payload))
        if path == '/tokenize':
            return {'tokens': [17, 22]}
        return {'prompt': 'publisher rendered history <think>\n'}
    backend._request = request
    class Engine:
        pass
    install(Engine)
    engine = Engine()
    engine.active_backend, engine.gguf_backend = 'gguf', backend
    history = [{'role': 'system', 'content': 'Keep original spacing '},
               {'role': 'user', 'content': ' first user question '},
               {'role': 'assistant', 'content': 'first answer', 'display_thoughts': ['hidden UI metadata'],
                'tool_calls': [{'id': 'call_1', 'type': 'function',
                                'function': {'name': 'demo', 'arguments': '{}'}}]},
               {'role': 'tool', 'content': 'tool result', 'tool_call_id': 'call_1'}]
    rendered = engine._format_prompt_with_history('Follow-up question', history)
    assert rendered == 'publisher rendered history <think>\n'
    body = received[0][1]
    assert received[0][0] == '/apply-template' and body['add_generation_prompt'] is True
    assert body['messages'][0]['content'] == 'Keep original spacing '
    assert body['messages'][2]['tool_calls'] == history[2]['tool_calls']
    assert 'display_thoughts' not in body['messages'][2]
    assert body['messages'][-1] == {'role': 'user', 'content': 'Follow-up question'}
    tokens = backend.tokenizer.apply_chat_template(history, tokenize=True, add_generation_prompt=False,
                                                   tools=[{'type': 'function'}], enable_thinking=False)
    assert tokens == [17, 22] and received[-2][1]['add_generation_prompt'] is False
    assert received[-2][1]['chat_template_kwargs'] == {'enable_thinking': False}
    assert received[-2][1]['tools'] == [{'type': 'function'}]
    backend._request = Mock(side_effect=RuntimeError('publisher template refused'))
    with pytest.raises(RuntimeError, match='publisher template refused'):
        engine._format_prompt_with_history('Follow-up question', history)


@pytest.mark.parametrize('first_content,cache_hit,cancel,expected_attempts', [
    ('', 64, False, 2), ('visible output', 64, False, 1), ('', 0, False, 1), ('', 64, True, 1),
])
def test_empty_cached_eos_retries_once_with_identical_prompt_and_sampling(monkeypatch, tmp_path,
                                                                       first_content, cache_hit, cancel, expected_attempts):
    from core.generation_metrics import observe_generations
    backend, *_ = fixture_backend(monkeypatch, tmp_path)
    backend._prefix_reusable = True
    cancelled = threading.Event()
    requests = []
    meters = []
    def stream(owner, prompt, max_tokens, temperature, top_p, **kwargs):
        payload = owner._completion_payload(prompt, max_tokens, temperature, top_p, seed=kwargs['seed'])
        requests.append(payload)
        meter = TokenMeter(owner, 'native-speculative', prompt_tokens=100)
        if len(requests) == 1:
            meter.observe(count=1, text=bool(first_content), cached_prompt_tokens=cache_hit)
            if first_content:
                yield first_content
            owner.last_generation = {'status': 'completed', 'stop_type': 'eos',
                                     'usage': {'completion_tokens': 1}, 'timings': {'cache_n': cache_hit}}
            if cancel:
                cancelled.set()
        else:
            meter.observe(count=1, text=True, cached_prompt_tokens=0)
            yield 'cold answer'
            meter.observe(count=3, text=True, rate=8)
            owner.last_generation = {'status': 'completed', 'stop_type': 'eos',
                                     'usage': {'completion_tokens': 3}, 'timings': {'cache_n': 0}}
        meter.finish()
        meters.append(meter.snapshot())
    monkeypatch.setattr(PrismSpeculativeReasoningBackend, 'stream_generate_tokens', stream)
    request = RequestMetrics()
    with observe_generations(request.update):
        output = list(backend.stream_generate_tokens('exact full prompt', 20, .4, .9, seed=42,
                                                     cancelled=cancelled.is_set))
    assert len(requests) == expected_attempts
    assert requests[0]['cache_prompt'] is True
    if expected_attempts == 2:
        assert output == ['cold answer'] and requests[1]['cache_prompt'] is False
        assert {k:v for k,v in requests[0].items() if k != 'cache_prompt'} == {k:v for k,v in requests[1].items() if k != 'cache_prompt'}
        snapshot = request.snapshot()
        assert snapshot['empty_cache_retries'] == 1 and snapshot['tokens'] == 3
        assert snapshot['ttft_s'] == meters[1]['first_token_at'] - request.started
        assert 'cold retry after empty cached response' in response_footer(snapshot)
        assert backend.get_speculative_telemetry()['ttft_s'] >= meters[1]['ttft_s']
    else:
        assert request.snapshot()['empty_cache_retries'] == 0


def test_cold_retry_still_empty_is_not_repeated(monkeypatch, tmp_path):
    backend, *_ = fixture_backend(monkeypatch, tmp_path)
    backend._prefix_reusable = True
    requests = []
    def stream(owner, prompt, max_tokens, temperature, top_p, **kwargs):
        requests.append(owner._completion_payload(prompt, max_tokens, temperature, top_p))
        owner.last_generation = {'status': 'completed', 'stop_type': 'eos',
                                 'usage': {'completion_tokens': 1}, 'timings': {'cache_n': 40}}
        yield from ()
    monkeypatch.setattr(PrismSpeculativeReasoningBackend, 'stream_generate_tokens', stream)
    assert list(backend.stream_generate_tokens('same prompt')) == []
    assert [payload['cache_prompt'] for payload in requests] == [True, False]
    assert not backend._prefix_reusable


def test_bonsai25_shared_default_and_tunable_probability(monkeypatch, tmp_path):
    backend, _, _ = fixture_backend(monkeypatch, tmp_path)
    baseline = tune.baseline_profile(backend)
    assert baseline['bonsai_draft'] == 4
    assert baseline['bonsai_draft_pmin_pct'] == 1
    choices = tune.candidates(backend, baseline)
    assert {row['bonsai_draft'] for row in choices} >= {1, 2, 3, 4, 5, 6, 8}
    backend._execution_profile = {**baseline, 'bonsai_draft_pmin_pct': 26}
    command = backend._build_command(9000)
    assert command[command.index('--spec-draft-n-max') + 1] == '4'
    assert command[command.index('--spec-draft-p-min') + 1] == '0.25'


def test_measure_uses_publisher_thinking_sampling_on_actual_native_payload(monkeypatch, tmp_path):
    import hashlib
    backend, _, _ = fixture_backend(monkeypatch, tmp_path)
    backend._calibrating = True
    backend._prefix_reusable = True
    templates, payloads = [], []
    def request(path, payload, *, timeout):
        templates.append((path, payload, timeout))
        return {'prompt': 'publisher template <think>\n'}
    monkeypatch.setattr(backend, '_request', request)
    def stream(owner, prompt, max_tokens, temperature, top_p, **kwargs):
        kwargs.pop('cancelled')
        kwargs.pop('image_bytes')
        kwargs.pop('stop_at_tool_boundary')
        payloads.append(owner._completion_payload(prompt, max_tokens, temperature, top_p, **kwargs))
        owner.last_generation = {'status': 'completed', 'stop_type': 'eos',
                                 'usage': {'prompt_tokens': 849, 'completion_tokens': 24},
                                 'timings': {'cache_n': 0}}
        owner.last_generation_metrics = {'ttft_s': 5.0, 'decode_tps': 14.0}
        yield 'sampled output'
    monkeypatch.setattr(PrismSpeculativeReasoningBackend, 'stream_generate_tokens', stream)
    sample, _ = tune._measure(backend, lambda: False)
    assert templates[0][0] == '/apply-template'
    assert templates[0][1]['add_generation_prompt'] is True
    assert templates[0][1]['chat_template_kwargs'] == {'enable_thinking': True}
    expected = {'temperature': 1.0, 'top_p': .95, 'top_k': 20,
                'min_p': 0.0, 'repeat_penalty': 1.0, 'presence_penalty': 0.0,
                'frequency_penalty': 0.0, 'seed': 0, 'cache_prompt': False}
    assert {key: payloads[0][key] for key in expected} == expected
    assert sample.output_digest == hashlib.sha256(b'sampled output').hexdigest()
    assert sample.prompt_tokens == 849 and sample.generated_tokens == 24
    assert 'publisher-sampled' in tune._VERSION

@pytest.mark.parametrize("precision", ["f16", "q8_0"])
def test_bonsai_explicit_kv_precision_preserves_context_and_mtp(tmp_path, precision):
    backend = Bonsai25ReasoningBackend(str(tmp_path / "model.gguf"), str(tmp_path / "llama-server"),
                                      n_ctx=65536, kv_cache_precision=precision)
    backend._plan = SpeculativePlan("auto", "mtp", "target_digest", None, 4)
    backend._native_help = "--cache-type-k --cache-type-v --spec-draft-type-k --spec-draft-type-v --flash-attn q8_0"
    backend._execution_profile = tune.baseline_profile(backend)
    cmd = backend._build_command(8123)
    assert cmd[cmd.index("-c") + 1] == "65536"
    assert cmd[cmd.index("--cache-type-k") + 1] == precision
    assert cmd[cmd.index("--cache-type-v") + 1] == precision
    assert cmd[cmd.index("--spec-draft-n-max") + 1] == "4"
    if precision == "q8_0":
        assert cmd[cmd.index("--spec-draft-type-k") + 1] == precision
        assert cmd[cmd.index("--spec-draft-type-v") + 1] == precision
        assert cmd[cmd.index("--flash-attn") + 1] == "on"
    else:
        assert "--spec-draft-type-k" not in cmd
    assert backend.get_speculative_telemetry()["kv_cache_precision"] == precision


def test_reapplying_prompt_reuse_and_managed_tool_boundary_preserves_prefix(monkeypatch, tmp_path):
    backend, *_ = fixture_backend(monkeypatch, tmp_path)
    backend._managed_runtime_verified = True
    backend._prefix_reusable = True
    assert backend.configure_native_prompt_reuse(True)
    assert backend._prefix_reusable

    def stream(owner, *args, **kwargs):
        owner.last_generation = {'status': 'completed', 'stop_type': 'tool_boundary'}
        yield '<tool_call>fixture</tool_call>'

    monkeypatch.setattr(PrismSpeculativeReasoningBackend, 'stream_generate_tokens', stream)
    assert list(backend.stream_generate_tokens('first'))
    assert backend._completion_payload('first + result', 16, .7, .8)['cache_prompt']
    backend._managed_runtime_verified = False
    assert list(backend.stream_generate_tokens('first'))
    assert not backend._prefix_reusable


def test_native_media_slot_restores_only_same_runtime_and_complete_state(monkeypatch, tmp_path):
    from pathlib import Path
    first, *_ = fixture_backend(monkeypatch, tmp_path)
    second, *_ = fixture_backend(monkeypatch, tmp_path)
    for owner, name in ((first, 'first'), (second, 'second')):
        directory = tmp_path / name
        directory.mkdir()
        owner._slot_directory = SimpleNamespace(name=str(directory))
        owner._managed_runtime_verified = True
    first._prefix_reusable = True
    data = b'target-checkpoints-draft'
    lease = tmp_path / 'lease'
    lease.mkdir()

    def save(path, payload, timeout):
        assert path == '/slots/0?action=save'
        (Path(first._slot_directory.name) / payload['filename']).write_bytes(data)
        return {'n_saved': 500, 'n_written': len(data)}

    def restore(path, payload, timeout):
        assert path == '/slots/0?action=restore'
        assert (Path(second._slot_directory.name) / payload['filename']).read_bytes() == data
        return {'n_restored': 500, 'n_read': len(data)}

    first._request = save
    second._request = restore
    state = first.save_media_prefix(lease)
    assert state and not list(Path(first._slot_directory.name).iterdir())
    second.kv_cache_precision = 'q8_0'
    assert not second.restore_media_prefix(state) and state[1].exists()
    second.kv_cache_precision = 'f16'
    assert second.restore_media_prefix(state)
    assert second._completion_payload('matching history', 16, .7, .8)['cache_prompt']
    assert not list(lease.iterdir()) and not list(Path(second._slot_directory.name).iterdir())
    state = first.save_media_prefix(lease)
    second._request = lambda *a, **k: {'n_restored': 500, 'n_read': len(data) - 1}
    assert not second.restore_media_prefix(state)
    assert not second._prefix_reusable


def test_retune_restores_prefix_only_with_disk_opt_in(monkeypatch, tmp_path):
    backend, *_ = fixture_backend(monkeypatch, tmp_path)
    backend._prefix_reusable = True
    checkpoint = object()
    saved, restored = [], []
    backend.save_media_prefix = lambda directory: saved.append(directory) or checkpoint
    backend.restore_media_prefix = lambda value: restored.append(value)
    def tune_native(owner, **kwargs):
        owner._prefix_reusable = False
        return {'status': 'baseline'}
    monkeypatch.setattr(tune, 'configure_native_speed', tune_native)
    backend.configure_auto_speed(force=True)
    assert not saved and not restored
    backend._prefix_reusable = True
    backend.configure_native_disk_prompt_cache(True)
    backend.configure_auto_speed(force=True)
    assert len(saved) == 1 and restored == [checkpoint]


def test_idle_stop_does_not_discard_verified_completed_prefix(monkeypatch, tmp_path):
    backend, *_ = fixture_backend(monkeypatch, tmp_path)
    backend._managed_runtime_verified = True
    backend._process = SimpleNamespace(poll=lambda: None)
    backend._prefix_reusable = True
    backend.cancel_generation()
    assert backend._prefix_reusable
    backend._cancelled.clear()
    backend._active_connection = SimpleNamespace(sock=None)
    backend.cancel_generation()
    assert not backend._prefix_reusable
