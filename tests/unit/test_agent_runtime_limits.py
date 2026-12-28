"""Desktop agent admission counts the root and its descendants together."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from core.agent_runtime import AgentRuntime, _Agent
from core.gui_agents import AgentPanel


def team_with_main(monkeypatch, limit=4):
    team = AgentRuntime(limit)
    team.models = {"local": {}}
    team.main_model = "local"
    team.child_pro = (False, None)
    team.controller = SimpleNamespace(app=SimpleNamespace(
        engine=SimpleNamespace(is_model_loaded=True), active_tab_id="local",
        models_config={"local": {}},
        _model_is_cached=lambda _: True))
    main = _Agent("main", "main", "local", None, "task", "", [], False, None)
    team._agents[main.id] = main
    team._active.add(main.id)
    # Reserve with the real _start while suppressing model inference.
    monkeypatch.setattr("core.agent_runtime.threading.Thread.start", lambda self: None)
    return team, main


def spawn(team, parent, name):
    return team._spawn(parent, [], {"name": name, "prompt": "task"})


def test_default_four_includes_main_nested_agents_and_restarts(monkeypatch):
    team, main = team_with_main(monkeypatch)
    assert team.snapshot()["running"] == 1
    assert "1/4 agents running" in team.roster()
    assert spawn(team, main, "first")[0]
    first = team._agents["a1"]
    assert spawn(team, first, "nested")[0]
    assert spawn(team, main, "third")[0]
    assert team.snapshot()["running"] == 4
    assert not spawn(team, first, "extra")[0]
    nested = team._agents["a2"]
    team._finish(nested)
    assert team.snapshot()["running"] == 3
    assert spawn(team, main, "replacement")[0]
    assert not team.steer(nested.id, "retry")[0]
    assert team.snapshot()["running"] == 4


def test_limit_one_allows_only_main(monkeypatch):
    team, main = team_with_main(monkeypatch, 1)
    assert not spawn(team, main, "extra")[0]


def test_main_cannot_start_when_all_slots_occupied(monkeypatch):
    team, main = team_with_main(monkeypatch, 1)
    team._active.remove(main.id)
    assert spawn(team, main, "active")[0]
    monkeypatch.setattr(team, "_run", lambda *_: iter(()))
    with pytest.raises(RuntimeError, match="No available agent slot"):
        next(team.stream_solve(team.controller, "new main turn"))
    assert team._active == {"a1"}


def test_main_turn_counts_itself_and_releases_slot(monkeypatch):
    team, main = team_with_main(monkeypatch, 1)
    team._active.remove(main.id)
    def run(agent, options):
        assert team.snapshot()["running"] == 1
        assert not spawn(team, agent, "extra")[0]
        yield "done"
    monkeypatch.setattr(team, "_run", run)
    assert list(team.stream_solve(team.controller, "test")) == ["done"]
    assert team.snapshot()["running"] == 0


def test_cannot_lower_limit_below_active_count(monkeypatch):
    team, main = team_with_main(monkeypatch)
    assert spawn(team, main, "first")[0]
    with pytest.raises(ValueError, match="running"):
        team.set_limit(1)
    assert team.limit == 4


def test_menu_uses_total_agent_limit(monkeypatch):
    panel = object.__new__(AgentPanel)
    panel.runtime = AgentRuntime()
    panel.app = SimpleNamespace(root=object())
    panel.refresh = Mock()
    dialog = Mock(return_value=None)
    monkeypatch.setattr("core.gui_agents.simpledialog.askinteger", dialog)
    panel.set_limit()
    assert dialog.call_args.args[1] == "Maximum concurrent agents:"
    assert dialog.call_args.kwargs["initialvalue"] == 4
