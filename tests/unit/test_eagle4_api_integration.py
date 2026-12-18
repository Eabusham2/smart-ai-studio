"""Model-free tests at the existing API adapter boundary."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from core.local_api import APIError
from core.local_api_engine import FormattedPrompt, LoadedModelAdapter


class ExactPrompt(str):
    input_ids = [21, 98, 7]


def setup_adapter(runtime):
    template = Mock(return_value=ExactPrompt("server-formatted"))
    wrap = Mock(side_effect=lambda prompt, max_tokens=None: prompt)
    backend = SimpleNamespace(runtime=runtime, tokenizer=SimpleNamespace(apply_chat_template=template),
                              wrap_prompt=wrap, stream_generate_tokens=Mock(), n_ctx=4096)
    engine = SimpleNamespace(active_backend="controller", controller_backend=backend, is_model_loaded=True)
    return LoadedModelAdapter(engine), backend


def request(*, pro=False):
    return SimpleNamespace(messages=[{"role": "user", "content": "hello"}], tools=[], tool_choice="auto",
                           max_tokens=512, enable_thinking=None, sampling={}, speedups={}, pro={"enabled": pro},
                           learning_mode=None)


def test_eagle4_preserves_verified_tokens_and_describes_server_acceleration():
    adapter, backend = setup_adapter("eagle4")
    prompt = adapter._format_prompt(backend, request())
    assert prompt.input_ids == [21, 98, 7]
    backend.wrap_prompt.assert_called_once()
    caps = adapter.model_info()["capabilities"]
    assert caps["active_speedups"]["speculative_mode"] == "eagle4"
    assert caps["learning_modes"] == ["off"]
    assert not caps["pro"]["supported"]


def test_eagle4_rejects_api_pro_before_model_input_is_sent():
    adapter, backend = setup_adapter("eagle4")
    with pytest.raises(APIError, match="single-stream"):
        adapter._validate_execution(backend, request(pro=True))
    backend.tokenizer.apply_chat_template.assert_not_called()
    backend.stream_generate_tokens.assert_not_called()


def test_existing_controller_does_not_get_eagle4_behavior():
    adapter, backend = setup_adapter("transformers_auto")
    assert type(adapter._format_prompt(backend, request())) is FormattedPrompt
    backend.wrap_prompt.assert_not_called()
    caps = adapter.model_info()["capabilities"]
    assert caps["active_speedups"].get("speculative_mode") != "eagle4"
    assert caps["pro"]["supported"]


def test_eagle4_child_dispatch_preserves_pro_for_other_models():
    import threading
    from core.agent_runtime import AgentRuntime

    team = AgentRuntime()
    team.models = {"eagle4_server": {"eagle4_server": True}, "local": {}}
    team.main_model = "eagle4_server"
    team.child_pro = (True, 3)
    team.controller = SimpleNamespace(app=SimpleNamespace(_model_is_cached=lambda _: True))
    team._start = Mock()
    parent = SimpleNamespace(id="main", model="eagle4_server", stop=threading.Event(), authorization_prompt="")
    assert team._spawn(parent, [], {"name": "server", "prompt": "one"})[0]
    assert team._spawn(parent, [], {"name": "existing", "prompt": "two", "model": "local"})[0]
    server, local = [call.args[0] for call in team._start.call_args_list]
    assert (server.pro, server.passes) == (False, None)
    assert (local.pro, local.passes) == (True, 3)
