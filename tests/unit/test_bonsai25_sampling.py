"""Publisher sampling on the actual wrapped desktop single-stream/solve path."""
import threading
from types import SimpleNamespace

import pytest

from core.agent_runtime import _Agent, _Interrupt, _Turn
from core.bonsai_sampling import publisher_defaults, scoped_sampling_kwargs
from core.engines.bonsai25_engine import Bonsai25ReasoningBackend
from core.local_api_engine import LoadedModelAdapter
from tests.unit.test_lossless_app_integration import engine_for, pro_module


def selected_bonsai(module, *, thinking, branches=1, direct_backend='gguf'):
    engine, _ = engine_for(module, branches=branches)
    if direct_backend == 'gguf':
        backend = Bonsai25ReasoningBackend('fixture.gguf', 'fixture-server', mode='none', n_ctx=4096)
        backend.is_loaded = True
        backend.model = object()
        backend._process = SimpleNamespace(poll=lambda: None)
        backend._install_proxy()

        def request(path, data):
            if path == '/apply-template':
                return {'prompt': 'publisher template\n' + ('<think>\n' if thinking else '<think>\n</think>\n')}
            assert path == '/tokenize'
            return {'tokens': list(range(20))}
        backend._request = request
        engine.gguf_backend = backend
    else:
        # The real desktop selects MLX by this exact pinned model-info field.
        backend = SimpleNamespace(model=object(), is_mlx_available=True, model_info={'bonsai25_mtp': True},
                                  tokenizer=SimpleNamespace(encode=lambda _: list(range(20)),
                                      apply_chat_template=lambda *args, **kw: '<think>\n' if thinking else '<think>\n</think>\n'),
                                  supports_entropy=False, n_ctx=4096)
        engine.active_backend = 'mlx'
        engine.mlx_backend = backend
        engine.gguf_backend = None
        engine._gui_force_single_stream = True
    calls = []

    def stream(prompt, max_tokens, temperature, top_p, image_bytes=None, cancelled=None, **sampling):
        calls.append(dict(temperature=temperature, top_p=top_p, **sampling))
        backend.last_generation = {'status': 'completed', 'usage': {
            'prompt_tokens': 20, 'completion_tokens': 2, 'total_tokens': 22}}
        yield 'fixture answer'

    backend.stream_generate_tokens = stream
    return engine, backend, calls


@pytest.mark.parametrize('thinking', [True, False])
@pytest.mark.parametrize('pro_unchecked', [True, False])
def test_desktop_single_stream_uses_actual_publisher_marker(pro_module, thinking, pro_unchecked):
    engine, backend, calls = selected_bonsai(pro_module, thinking=thinking)
    engine._gui_force_single_stream = pro_unchecked
    assert ''.join(engine.stream_solve('synthetic user request')) == 'fixture answer'
    assert calls == [publisher_defaults(thinking)]
    assert scoped_sampling_kwargs(backend) == {}  # no sampler state leaked to later Pro/API work


@pytest.mark.parametrize('thinking', [True, False])
def test_desktop_single_solve_path_preserves_actual_selected_temperature_metadata(pro_module, thinking):
    engine, backend, calls = selected_bonsai(pro_module, thinking=thinking)
    answer, metadata = engine.solve('fixture direct ordinary solve', force_branch_count=1)
    assert answer == 'fixture answer' and calls == [publisher_defaults(thinking)]
    assert metadata['winning_temp'] == publisher_defaults(thinking)['temperature']
    assert engine.settings.search_top_p == .92
    assert scoped_sampling_kwargs(backend) == {}


def test_desktop_subagent_uses_same_scope_and_pro_search_unchanged(pro_module):
    engine, backend, calls = selected_bonsai(pro_module, thinking=False, branches=3)
    agent = _Agent(id='child', name='Child', model='fixture', parent='main', prompt='fixture task',
                   authorization_prompt='fixture task', history=[], pro=False, passes=None)
    agent.interrupt = _Interrupt(agent.stop)
    team = SimpleNamespace(models={'fixture': {'short_name': 'Fixture'}}, roster=lambda: 'Fixture team',
                           controller=SimpleNamespace(app=SimpleNamespace(tools=SimpleNamespace(list_available_tools=lambda: []))))
    turn = _Turn(team, agent, engine)
    assert ''.join(turn.wrap_stream(engine.stream_solve)('fixture task', history=[])) == 'fixture answer'
    assert calls == [publisher_defaults(False)]
    engine._gui_force_single_stream = False
    calls.clear()
    assert ''.join(engine.stream_solve('fixture Pro branch request')) == 'fixture answer'
    assert [row['temperature'] for row in calls] == pro_module.get_ladder_temperatures(3)
    assert all(row['top_p'] == .92 for row in calls)
    assert all(set(row) == {'temperature', 'top_p'} for row in calls)
    assert scoped_sampling_kwargs(backend) == {}


@pytest.mark.parametrize('thinking', [True, False])
def test_desktop_mlx_dispatch_passes_publisher_sampling_to_native_owner(pro_module, thinking):
    engine, backend, calls = selected_bonsai(pro_module, thinking=thinking, direct_backend='mlx')
    assert ''.join(engine.stream_solve('fixture Mac chat')) == 'fixture answer'
    expected = publisher_defaults(thinking)
    temp, cutoff = expected.pop('temperature'), expected.pop('top_p')
    assert calls == [{'temperature': temp, 'top_p': cutoff, 'desktop_sampling': expected}]


def test_local_api_explicit_overrides_stay_independent_from_desktop_defaults(pro_module):
    engine, backend, _ = selected_bonsai(pro_module, thinking=True)
    adapter = LoadedModelAdapter(engine, selected_model=lambda: {'bonsai25_mtp': True})
    supported = {'top_k', 'min_p', 'repeat_penalty', 'presence_penalty', 'frequency_penalty'}
    assert adapter._sampling_defaults(backend, supported, thinking=True) == publisher_defaults(True)
    assert adapter._sampling_defaults(backend, supported, thinking=False) == publisher_defaults(False)
    # Explicit user API overrides live on the native payload; calibration can
    # supply its greedy settings without any intervention from the desktop policy.
    payload = backend._completion_payload('native API prompt', 24, .12, .33, top_k=7, presence_penalty=.4,
                                          min_p=.02, repeat_penalty=1.3, frequency_penalty=.2)
    assert {key: payload[key] for key in ('temperature','top_p','top_k','presence_penalty','min_p','repeat_penalty','frequency_penalty')} == {
        'temperature':.12,'top_p':.33,'top_k':7,'presence_penalty':.4,'min_p':.02,'repeat_penalty':1.3,'frequency_penalty':.2}


def test_explicit_direct_desktop_sampling_is_not_forced(pro_module):
    engine, backend, calls = selected_bonsai(pro_module, thinking=True)
    assert ''.join(engine.stream_solve('fixture override', temperature=.42, top_p=.63)) == 'fixture answer'
    assert calls == [{**publisher_defaults(True), 'temperature':.42,'top_p':.63}]


def test_actual_mlx_vlm_generation_methods_forward_all_publisher_sampler_options(tmp_path):
    """Invoke the real generation methods against an instrumented MLX-VLM API."""
    import types
    from tests.unit.test_mlx_speed_tuning import fake_vlm_runtime, engine_method
    with fake_vlm_runtime(tmp_path) as env:
        env.backend._effective_generation_cap = lambda *args, **kwargs: 4
        env.backend._prepare_optional_warmup = lambda mx: None
        env.backend._prepare_generation_memory = lambda mx: None
        env.backend._stream_with_memory_retry = types.MethodType(
            engine_method('_stream_with_memory_retry', env.state), env.backend)
        env.backend._encode_prompt = env.backend.tokenizer.encode
        env.backend._vlm_reuse_kwargs = lambda *args, **kwargs: {}
        env.backend._finish_vlm_request = lambda **kwargs: None
        env.backend._speed_vlm_prefill_kwargs = types.MethodType(
            engine_method('_speed_vlm_prefill_kwargs', env.state), env.backend)
        env.backend._stream_generate_tokens_impl = types.MethodType(
            engine_method('_stream_generate_tokens_impl', env.state), env.backend)
        stream = engine_method('stream_generate_tokens', env.state)
        branches = engine_method('generate_branches', env.state)
        for thinking in (True, False):
            profile = publisher_defaults(thinking)
            temp, cutoff = profile.pop('temperature'), profile.pop('top_p')
            list(stream(env.backend, 'synthetic prepared text', temperature=temp, top_p=cutoff,
                        desktop_sampling=profile))
            for engine_call in [env.state.calls[-1]]:
                assert engine_call['temperature'] == temp and engine_call['top_p'] == cutoff
                assert engine_call['top_k'] == 20 and engine_call['min_p'] == 0.0
                assert engine_call['repetition_penalty'] == 1.0
                assert engine_call['presence_penalty'] == (0.0 if thinking else 1.5)
                assert engine_call['frequency_penalty'] == 0.0
            branches(env.backend, 'synthetic prepared text', branch_count=1, temperature=temp,
                     top_p=cutoff, desktop_sampling=profile)
            branch = env.state.calls[-1]
            assert branch['temperature'] == temp and branch['top_p'] == cutoff
            assert branch['top_k'] == 20 and branch['min_p'] == 0.0
            assert branch['repetition_penalty'] == 1.0
            assert branch['presence_penalty'] == (0.0 if thinking else 1.5)
            assert branch['frequency_penalty'] == 0.0
        # Ordinary multi-branch callers without a scoped desktop N=1 profile
        # still pass the exact original ladder/cutoff and no new sampling keys.
        branches(env.backend, 'synthetic Pro prompt', branch_count=2, temperature=[.2, .95], top_p=.92)
        assert [row['temperature'] for row in env.state.calls[-2:]] == [.2,.95]
        assert all(row['top_p'] == .92 and 'presence_penalty' not in row for row in env.state.calls[-2:])
