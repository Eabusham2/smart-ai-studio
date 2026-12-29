import json
import threading
from types import SimpleNamespace

import pytest

from core.awake_auto_hook import install_awake_auto_learning
from core.context_memory import ChatArchive, oldest_completed_chunk
from core.media_orchestrator import MediaController
from core.online_consolidator import ManagedAwakeOnlineConsolidator, REPLAY_LIMIT
from tests.unit.context_backend_fixture import TransactionalBackend


@pytest.fixture(autouse=True)
def skip_allocator_cleanup(monkeypatch):
    monkeypatch.setattr("core.online_consolidator.release_training_memory",
                        lambda backend: {"after_mb": 0, "released_mb": 0})


def archive_at(tmp_path):
    return ChatArchive(str(tmp_path / "app.sqlite3"), "model_1")


def add_pair(history, index):
    history.append({"role": "user", "content": f"The archive label for sample {index} is cedar{index}."})
    history.append({"role": "assistant", "content": f"I recorded sample {index} as cedar{index}."})


def test_receipts_match_checkpoint_on_restart_and_model_switch(tmp_path):
    archive = archive_at(tmp_path)
    for i in range(5):
        add_pair(archive, i)
    visible = list(archive)
    service = ManagedAwakeOnlineConsolidator(TransactionalBackend(tmp_path))
    assert service.sleep(archive)["status"] == "success"
    first_remaining = service.active_history(archive)
    assert 0 < len(first_remaining) < len(archive)
    assert archive == visible
    resumed_archive = archive_at(tmp_path)
    resumed = ManagedAwakeOnlineConsolidator(TransactionalBackend(tmp_path))
    assert resumed.active_history(resumed_archive) == first_remaining
    # A genuinely new chat with identical text has unique IDs.
    new_chat = ChatArchive(str(tmp_path / "app.sqlite3"), "other_chat")
    add_pair(new_chat, 0)
    assert resumed.active_history(new_chat) == new_chat
    other_model = ManagedAwakeOnlineConsolidator(TransactionalBackend(tmp_path, identity="different-weights"))
    assert other_model.active_history(resumed_archive) == visible

    while resumed.sleep(resumed_archive)["status"] != "idle":
        pass
    assert resumed.active_history(resumed_archive) == []
    batches = resumed.engine.received_batches
    assert all(row["prompt"] != visible[0]["content"] for batch in batches for row in batch)
    assert len(resumed.engine.learning_state.current_manifest()["metadata"]["memory"]["replay"]) <= REPLAY_LIMIT
    assert "earlier statement" in json.dumps(batches[-1])
    assert [m["content"] for m in archive_at(tmp_path)] == [m["content"] for m in visible]


@pytest.mark.parametrize("reason", ["cancel", "regression"])
def test_rejected_candidate_cannot_hide_archived_turns_or_replace_checkpoint(tmp_path, reason):
    archive = archive_at(tmp_path)
    for i in range(6):
        add_pair(archive, i)
    backend = TransactionalBackend(tmp_path)
    service = ManagedAwakeOnlineConsolidator(backend)
    service.sleep(archive)
    pointer = (backend.learning_state.directory / "current.json").read_bytes()
    active = service.active_history(archive)
    before = backend.weight
    stop = threading.Event()
    if reason == "cancel":
        backend.before_validation = stop.set
    else:
        backend.regress = True
    with pytest.raises(RuntimeError, match="cancelled|regressed"):
        service.sleep(archive, stop)
    assert backend.weight == before
    assert (backend.learning_state.directory / "current.json").read_bytes() == pointer
    assert ManagedAwakeOnlineConsolidator(TransactionalBackend(tmp_path)).active_history(archive) == active


def test_system_tools_and_incomplete_sequences_remain_in_order(tmp_path):
    archive = archive_at(tmp_path)
    archive.append({"role": "system", "content": "Policy"})
    archive.append({"role": "user", "content": "Check a result"})
    archive.append({"role": "assistant", "content": "", "tool_calls": [{"id": "abc"}]})
    archive.append({"role": "tool", "tool_call_id": "abc", "content": "27"})
    archive.append({"role": "assistant", "content": "The result was 27"})
    add_pair(archive, 0)
    add_pair(archive, 1)
    archive.append({"role": "user", "content": "unfinished"})
    selected, retained = oldest_completed_chunk(archive)
    assert selected == archive[5:7]
    assert retained == archive[:5] + archive[7:]
    service = ManagedAwakeOnlineConsolidator(TransactionalBackend(tmp_path))
    assert service.consolidate_chunk_sync(selected)
    assert service.active_history(archive) == retained
    assert not any("Policy" in str(row) or "result was 27" in str(row)
                   for row in service.engine.received_batches[0])


def test_plain_api_resubmission_after_checkpoint_filters_identical_positions(tmp_path):
    history = []
    for _ in range(4):
        add_pair(history, 1)
    service = ManagedAwakeOnlineConsolidator(TransactionalBackend(tmp_path), session_id="named-api-chat")
    active = service.active_history(history)
    first, retained = oldest_completed_chunk(active, 0.1)
    assert service.consolidate_chunk_sync(first)
    assert [t.turn_id for t in service.active_history([dict(t) for t in history])] == [
        t.turn_id for t in retained]
    resumed = ManagedAwakeOnlineConsolidator(TransactionalBackend(tmp_path), session_id="named-api-chat")
    assert resumed.active_history(history) == retained
    other = ManagedAwakeOnlineConsolidator(TransactionalBackend(tmp_path))
    assert other.active_history(history) == history


@pytest.mark.parametrize("best_work", [False, True])
def test_gui_request_copies_keep_retirement_through_both_real_routes(tmp_path, best_work):
    class Engine:
        active_backend = "controller"
        is_model_loaded = True
        _gui_force_single_stream = True

        def __init__(self):
            self.settings = SimpleNamespace(max_new_tokens=64, best_work_passes=1)
            self.controller_backend = TransactionalBackend(tmp_path)
            self.awake_consolidator = ManagedAwakeOnlineConsolidator(self.controller_backend)
            self.router = SimpleNamespace(route=lambda *args, **kwargs: ("Instant", 1))
            self._context_budget_tokens = 155
            self.received = []

        def calculate_token_entropy(self, prompt):
            return 0.1

        def _format_prompt_with_history(self, prompt, history):
            # Use a counting stub insensitive to the two guides' different sizes.
            return " ".join(m["content"] for m in (history or []) if m["role"] != "system") + " " + prompt

        def stream_solve(self, prompt, history=None, **kwargs):
            self.received.append(list(history))
            yield "ok"

        def solve(self, prompt, **kwargs):
            return "ok", {}

    install_awake_auto_learning(Engine)
    engine = Engine()
    archive = archive_at(tmp_path)
    for i in range(10):
        add_pair(archive, i)
    tools = SimpleNamespace(list_available_tools=lambda: [], execute_tool=lambda *args: (False, ""))
    app = SimpleNamespace(engine=engine, models_config={}, tools=tools, active_tab_id="model_1",
                          cancel_event=threading.Event())
    controller = MediaController(app)
    assert "".join(controller.stream_solve("continue", archive, best_work_enabled=best_work)) == "ok"
    first = engine.received[-1]
    assert all(turn["content"] != archive[0]["content"] for turn in first)
    assert len(archive) == 20 and any(turn["role"] == "system" for turn in first)
    calls = engine.controller_backend.train_calls
    assert "".join(controller.stream_solve("again", archive_at(tmp_path), best_work_enabled=best_work)) == "ok"
    assert engine.controller_backend.train_calls == calls
    assert engine.received[-1] == first


def test_projection_follows_rollback_and_never_uses_a_newer_models_receipt(tmp_path):
    archive = archive_at(tmp_path)
    for i in range(8):
        add_pair(archive, i)
    backend = TransactionalBackend(tmp_path)
    service = ManagedAwakeOnlineConsolidator(backend)
    service.sleep(archive)
    pointer = backend.learning_state.directory / "current.json"
    first_checkpoint = pointer.read_bytes()
    first_active = service.active_history(archive)
    stale = ManagedAwakeOnlineConsolidator(TransactionalBackend(tmp_path))
    service.sleep(archive)
    assert len(service.active_history(archive)) < len(first_active)
    with pytest.raises(RuntimeError, match="Reload"):
        stale.active_history(archive)
    # Both committed generations remain. Selecting the older checkpoint must
    # restore its input, including turns retired only by the second update.
    pointer.write_bytes(first_checkpoint)
    restored = ManagedAwakeOnlineConsolidator(TransactionalBackend(tmp_path))
    assert restored.active_history(archive) == first_active


def test_archive_cache_scans_only_new_or_still_active_turns(tmp_path, monkeypatch):
    from core.context_memory import RetirementLedger

    archive = archive_at(tmp_path)
    for i in range(20):
        add_pair(archive, i)
    service = ManagedAwakeOnlineConsolidator(TransactionalBackend(tmp_path))
    service.sleep(archive)
    active = service.active_history(archive)
    assert len(active) < len(archive)
    original = RetirementLedger.active_turns
    visited = []

    def observe(ledger, turns, head):
        rows = list(turns)
        visited.append(len(rows))
        return original(ledger, rows, head)

    monkeypatch.setattr(RetirementLedger, "active_turns", observe)
    add_pair(archive, 22)
    assert len(service.active_history(archive)) == len(active) + 2
    assert visited == []
    service.sleep(archive)
    visited.clear()
    assert len(service.active_history(archive)) < len(active)
    assert visited == [len(active) + 2]


def test_sleep_panel_dispatches_to_selected_backend_and_reports_only_committed_result(tmp_path, monkeypatch):
    import app_gui
    from collections import defaultdict
    from queue import Queue

    widgets = []

    class Widget:
        def __init__(self, *args, **kwargs):
            self.options = kwargs
            self.log = []
            widgets.append(self)

        def configure(self, **kwargs):
            self.options.update(kwargs)

        def insert(self, position, text):
            self.log.append(text)

        def after(self, delay, callback):
            callback()

        def winfo_exists(self):
            return True

        def __getattr__(self, name):
            if name in {"title", "geometry", "minsize", "transient", "pack", "see", "bind"}:
                return lambda *args, **kwargs: None
            raise AttributeError(name)

    for name in ("Toplevel", "Label", "Frame", "Text", "Button"):
        monkeypatch.setattr(app_gui.tk, name, Widget)
    monkeypatch.setattr(app_gui, "fit_window_to_screen", lambda *_args, **_kwargs: None)
    class Variable:
        def __init__(self, **kwargs):
            self.value = kwargs.get("value", "")
        def get(self):
            return self.value
        def set(self, value):
            self.value = value
    monkeypatch.setattr(app_gui.tk, "StringVar", Variable)
    monkeypatch.setattr(app_gui.ttk, "Combobox", Widget)
    monkeypatch.setattr(app_gui.threading, "Thread",
                        lambda target, **kwargs: SimpleNamespace(start=target))
    backend = TransactionalBackend(tmp_path)
    service = ManagedAwakeOnlineConsolidator(backend)
    archive = archive_at(tmp_path)
    add_pair(archive, 0)
    app = SimpleNamespace(engine=SimpleNamespace(awake_consolidator=service), active_tab_id="model_1",
                          models_config={"model_1": {}}, chat_history={"model_1": archive},
                          is_generating=False, root=Widget(), C=defaultdict(str), _make_badge=Widget,
                          _event_queue=Queue(),
                          cancel_event=threading.Event(), multimodal=SimpleNamespace(busy=False),
                          _update_telemetry=lambda: None, _check_and_run_next_queue=lambda: None)
    app._set_generating_state = lambda state: setattr(app, "is_generating", state)
    app_gui.SmartAIChatbotApp._on_open_sleep_consolidation_panel(app)
    button = next(widget for widget in widgets if "command" in widget.options)
    button.options["command"]()
    assert backend.train_calls == 1
    assert app.is_generating
    checkpoint = backend.learning_state.current_checkpoint()
    assert not any(checkpoint in line for widget in widgets for line in widget.log)
    kind, callback = app._event_queue.get_nowait()
    assert kind == "ui_callback"
    callback()
    assert app._event_queue.empty()
    assert not app.is_generating
    assert len(archive) == 2 and service.active_history(archive) == []
    logs = "".join(line for widget in widgets for line in widget.log)
    assert backend.learning_state.current_checkpoint() in logs
    button.options["command"]()
    assert backend.train_calls == 1
    kind, callback = app._event_queue.get_nowait()
    assert kind == "ui_callback"
    callback()
    assert not app.is_generating
    assert any("No pending complete exchanges" in line for widget in widgets for line in widget.log)


@pytest.mark.parametrize("incompatible", [False, True])
def test_legacy_gui_import_is_scoped_to_the_original_model_and_keeps_source(tmp_path, incompatible):
    from app_gui import SmartAIChatbotApp

    source = tmp_path / "old-shared.safetensors"
    source.write_bytes(b"legacy checkpoint fixture")
    info = {"name": "Original base", "repo_id": "local/original", "precision": "original"}
    calls = []
    engine = SimpleNamespace(mlx_backend=SimpleNamespace(last_restored_adapter_path=None))

    def load(name, **kwargs):
        calls.append((name, kwargs))
        selected = kwargs["model_info"].get("legacy_adapter_path")
        if incompatible and selected:
            return {"status": "error", "error": "tensor shape mismatch"}
        engine.mlx_backend.last_restored_adapter_path = selected
        return {"status": "loaded"}

    engine.load_model = load
    app = SimpleNamespace(engine=engine)
    result = SmartAIChatbotApp._reload_legacy_mlx(app, info, "local/original", str(source), threading.Event())
    assert result["status"] == "loaded"
    assert source.read_bytes() == b"legacy checkpoint fixture"
    assert "legacy_adapter_path" not in info
    assert all(name == "Original base" and call["backend"] == "mlx"
               and call["model_path"] == "local/original" for name, call in calls)
    assert calls[0][1]["model_info"]["legacy_adapter_path"] == str(source)
    if incompatible:
        assert len(calls) == 2 and calls[-1][1]["model_info"] == info
        assert "tensor shape mismatch" in result["legacy_import_note"]
    else:
        assert len(calls) == 1
        assert engine.mlx_backend.last_restored_adapter_path == str(source)
        assert "next validated learning update" in result["legacy_import_note"]


@pytest.mark.parametrize("measured,active", [({"ewc_lambda": 400.0}, False), ({"fisher_tensors": 2}, True)])
def test_ewc_status_requires_trainer_evidence(tmp_path, measured, active):
    backend = TransactionalBackend(tmp_path)
    backend.training_metrics = measured
    service = ManagedAwakeOnlineConsolidator(backend)
    archive = archive_at(tmp_path)
    add_pair(archive, 0)
    assert service.sleep(archive)["ewc_active"] is active


def test_legacy_archive_keeps_visible_thinking_and_checkpoint_bound_active_context(tmp_path):
    from core.context_memory import LegacyChatArchive
    from core.gui_thinking import transcript_payload, transcript_segments
    archive = LegacyChatArchive(str(tmp_path / "legacy.sqlite3"), "legacy:normal")
    archive.append({"role": "user", "content": "Old question"})
    archive.append(transcript_payload([(True, "Old reasoning"), (False, "Old answer")]))
    archive.append({"role": "user", "content": "Recent question"})
    archive.append(transcript_payload([(True, "Recent reasoning"), (False, "Recent answer")]))
    all_turns = list(archive)
    state = SimpleNamespace(manifest=None)
    store = SimpleNamespace(directory=tmp_path / "learned", identity_digest="model-identity",
                            current_manifest=lambda **kw: state.manifest)
    backend = SimpleNamespace(learning_state=store, adapter_path=None, _mlx_parent_generation=None)
    active, retired, previous = archive.legacy_projection(backend)
    assert active == all_turns and not retired and previous is None
    checkpoint = store.directory / "generations" / "one" / "adapter.safetensors"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"verified learned adapter")
    state.manifest = {"generation": "one", "parent": None, "checkpoint": checkpoint.name}
    backend.adapter_path = str(checkpoint)
    backend._mlx_parent_generation = "one"
    assert archive.record_legacy_update(backend, previous, retired, active[:2]) is not None
    reopened = LegacyChatArchive(str(tmp_path / "legacy.sqlite3"), "legacy:normal")
    assert list(reopened) == all_turns
    assert reopened.legacy_projection(backend)[0] == all_turns[2:]
    assert (True, "Old reasoning") in transcript_segments(reopened[1])
    assert (True, "Recent reasoning") in transcript_segments(reopened[-1])
    # The same transcript cannot be compacted by a different live model or a
    # checkpoint that was not actually activated.
    backend._mlx_parent_generation = "unloaded"
    assert reopened.legacy_projection(backend)[0] == all_turns
    backend._mlx_parent_generation = "one"
    other = LegacyChatArchive(str(tmp_path / "legacy.sqlite3"), "legacy:crack")
    assert list(other) == []
    assert other.legacy_projection(backend)[0] == []


def test_legacy_archive_compacts_using_original_service_without_deleting_visible_history(tmp_path):
    from core.context_memory import LegacyChatArchive
    from core.awake_auto_hook import prepare_awake_request
    archive = LegacyChatArchive(str(tmp_path / "legacy.sqlite3"), "legacy:normal")
    for i in range(6):
        add_pair(archive, i)
    archive.append({"role": "user", "content": "new question"})
    state = SimpleNamespace(manifest=None, counter=0)
    store = SimpleNamespace(directory=tmp_path / "learned", identity_digest="original",
                            current_manifest=lambda **kw: state.manifest)
    backend = SimpleNamespace(model=object(), tokenizer=SimpleNamespace(encode=lambda text: list(text)),
                              learning_state=store, adapter_path=None, _mlx_parent_generation=None)
    batches = []
    def consolidate(chunk, **kwargs):
        batches.append(list(chunk))
        parent = backend._mlx_parent_generation
        state.counter += 1
        generation = str(state.counter)
        checkpoint = store.directory / "generations" / generation / "adapter.safetensors"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"learned")
        state.manifest = {"generation": generation, "parent": parent, "checkpoint": checkpoint.name}
        backend.adapter_path = str(checkpoint)
        backend._mlx_parent_generation = generation
        return True
    service = SimpleNamespace(engine=backend, learning_implementation="legacy", evict_ratio=.4,
                              consolidate_chunk_sync=consolidate)
    engine = SimpleNamespace(active_backend="mlx", mlx_backend=backend, awake_consolidator=service,
                             _context_budget_tokens=400, _format_prompt_with_history=lambda p, rows:
                             "".join(row["content"] for row in rows) + p)
    saved = list(archive)
    _, active = prepare_awake_request(engine, "new question", archive)
    assert batches and len(active) < len(saved)
    assert active[-1]["content"] == "new question"
    assert list(archive) == saved
    reopened = LegacyChatArchive(str(tmp_path / "legacy.sqlite3"), "legacy:normal")
    assert reopened.legacy_projection(backend)[0] == active


# Desktop stream journal and restart regression coverage.
from core.context_memory import ChatArchive
from core.tool_transcript import project_model_turn, tool_exchange_rows


def _restart_archive(tmp_path, tab='model'):
    return ChatArchive(str(tmp_path / 'chat.db'), tab)


def test_relaunch_recovers_thinking_and_text_only_once(tmp_path):
    a=_restart_archive(tmp_path)
    a.append({'role':'user','content':'question'})
    mark=a.stream_watermark()
    assert a.journal_stream('one',mark,'<think>reason')
    assert a.journal_stream('one',mark,'ing</think>actual answer')
    assert len(a)==1  # in-progress text is not a second model-history turn
    b=_restart_archive(tmp_path); b.recover_stream(); b.recover_stream()
    assert len(b)==2 and b[-1]['interrupted']
    assert b[-1]['content']=='actual answer'
    assert b[-1]['display_thoughts'][0]['text']=='reasoning'
    assert 'reasoning' in project_model_turn(b[-1])['content']
    assert 'actual answer' in project_model_turn(b[-1])['content']


def test_tool_checkpoint_supersedes_partial_without_duplicates(tmp_path):
    a=_restart_archive(tmp_path); a.append({'role':'user','content':'question'}); mark=a.stream_watermark()
    a.journal_stream('one',mark,'<think>look up</think>')
    call,result=tool_exchange_rows('<think>look up</think>','<tool_call>{}</tool_call>','lookup','answer',True)
    a.append_many((call,result)); assert not a.journal_stream('one',mark,'already archived')
    next_mark=a.stream_watermark(); a.journal_stream('one',next_mark,'continued response')
    b=_restart_archive(tmp_path);b.recover_stream();b.recover_stream()
    assert len(b)==4 and b[1]['tool_exchange']['call']==call['tool_exchange']['call']
    assert b[-1]['content']=='continued response'


def test_completed_output_and_measured_context_survive_restart(tmp_path):
    a=_restart_archive(tmp_path);a.append({'role':'user','content':'hello'}); mark=a.stream_watermark()
    a.journal_stream('one',mark,'hello back')
    assert a.finish_stream('one',mark,{'role':'assistant','content':'hello back'},
                           {'prompt_tokens':100,'completion_tokens':12,'invocations':1})
    b=_restart_archive(tmp_path);b.recover_stream();assert len(b)==2
    assert b.saved_context()=={'prompt_tokens':100,'completion_tokens':12,'invocations':1}
    assert _restart_archive(tmp_path,'other').saved_context() is None
    b.clear_conversation(); assert b.saved_context() is None
    assert not b.journal_stream('one',mark,'stale')
    b.recover_stream(); assert len(b)==0


def test_reset_disallows_stale_partial_and_completion(tmp_path):
    a=_restart_archive(tmp_path);a.append({'role':'user','content':'hello'});mark=a.stream_watermark()
    a.journal_stream('one',mark,'partial');a.clear()
    assert not a.finish_stream('one',mark,{'role':'assistant','content':'resurrect'})
    a.recover_stream();assert not a


def test_media_and_status_do_not_invalidate_visible_stream(tmp_path):
    a=_restart_archive(tmp_path);a.append({'role':'user','content':'hi'}); mark=a.stream_watermark()
    a.journal_stream('one',mark,'first ')
    a.append({'role':'assistant','content':'status','studio_status':True})
    a.append({'role':'assistant','content':'image','media':{'kind':'image','path':'x'}})
    a.append({'role':'user','content':'image context','media_context_only':True})
    assert a.journal_stream('one',mark,'second')
    b=_restart_archive(tmp_path);b.recover_stream();assert b[-1]['content']=='first second'
