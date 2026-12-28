"""Selected model and reasoning settings survive reopening without loading weights."""
import json
import tkinter as tk
from tkinter import ttk

import pytest

import app_gui
from config.settings import Settings


def _widgets(widget):
    yield widget
    for child in widget.winfo_children():
        yield from _widgets(child)


def test_selection_and_reasoning_preferences_survive_restart(tmp_path, monkeypatch):
    # Mock model sessions never load MLX weights or generation streams.
    monkeypatch.setattr("core.mlx_thread_owner._bind_mlx_generation_streams", lambda: None)
    path = tmp_path / 'app_preferences.json'
    path.write_text(json.dumps({'memory_limit': {'enabled': False, 'custom': True, 'limit_gb': 14.5},
                                'lossless_speedups': {'speculative_mode': 'none'},
                                'future_preference': {'keep': True}}), encoding='utf-8')
    monkeypatch.setattr(app_gui, 'APP_PREFS_FILE', str(path))
    monkeypatch.setattr(app_gui, 'CUSTOM_MODELS_FILE', str(tmp_path / 'custom_models.json'))
    monkeypatch.setenv('SMARTAI_DATA_DIR', str(tmp_path))
    monkeypatch.setattr(app_gui.SmartAIChatbotApp, '_model_is_cached', lambda *_: False)

    def launch():
        try:
            root = tk.Tk()
        except tk.TclError:
            pytest.skip('A desktop display is required')
        root.withdraw()
        return app_gui.SmartAIChatbotApp(root, settings=Settings(use_mock=True, auto_download=False,
                                                                 database_path=str(tmp_path / 'memory.db')))

    def close(app):
        app.cancel_event.set()
        app.watchdog.stop_monitoring()
        app.engine.unload_model()
        for pending in app.root.tk.splitlist(app.root.tk.call('after', 'info')):
            app.root.tk.call('after', 'cancel', pending)
        app.root.destroy()

    first = launch()
    try:
        assert first.active_tab_id == 'model_1' and first.pro_branches_var.get() is True
        first._on_switch_model_tab('model_2')
        first.is_generating = True
        first._on_switch_model_tab('model_1')  # blocked switch must not overwrite the last accepted selection
        first.is_generating = False
        assert first.active_tab_id == 'model_2'
        first.chk_pro_branches.invoke()
        monkeypatch.setattr("core.gui_agents.simpledialog.askinteger", lambda *a, **kw: 3)
        first.agent_panel.set_limit()
        first._on_open_branch_visualizer()
        modal = next(widget for widget in first.root.winfo_children() if isinstance(widget, tk.Toplevel))
        widgets = list(_widgets(modal))
        count = next(widget for widget in widgets if isinstance(widget, ttk.Spinbox))
        count.delete(0, 'end')
        count.insert(0, '1')
        next(widget for widget in widgets if isinstance(widget, ttk.Button) and widget.cget('text') == 'Apply passes').invoke()
        assert first.settings.best_work_passes == 1
        next(widget for widget in widgets if isinstance(widget, ttk.Checkbutton)
             and widget.cget('text') == 'Subagents use main Pro settings').invoke()
        subagent_passes = [widget for widget in widgets if isinstance(widget, ttk.Spinbox)][1]
        subagent_passes.delete(0, 'end')
        subagent_passes.insert(0, '5')
    finally:
        close(first)

    # A selected cached model must remain unloaded on restart.
    monkeypatch.setattr(app_gui.SmartAIChatbotApp, "_model_is_cached", lambda *_: True)
    second = launch()
    try:
        assert second.active_tab_id == 'model_2'
        assert second.model_var.get() == second.models_config['model_2']['short_name']
        assert not second.pro_branches_var.get()
        assert second.settings.best_work_passes == second.engine.settings.best_work_passes == 1
        assert not second.is_model_loaded
        assert second._memory_limit_gb == 14.5
        assert second.engine.lossless_speed_options["speculative_mode"] == "none"
        assert second.agent_runtime.limit == 3
        assert second.agent_panel.pro is True and second.agent_panel.passes == 5
    finally:
        close(second)
    assert json.loads(path.read_text())['future_preference'] == {'keep': True}
    assert json.loads(path.read_text())['lossless_speedups'] == {'speculative_mode': 'none'}


def test_invalid_or_removed_selection_falls_back_without_discarding_other_preferences(tmp_path):
    from core.gui_session_preferences import load_session_preferences, save_session_preferences
    path = tmp_path / 'app_preferences.json'
    path.write_text(json.dumps({'desktop_session': {'active_model': 'removed-custom-model', 'pro_branches': False,
                                                   'best_work_passes': -1, 'agent_limit': False,
                                                   'subagent_pro': 'yes', 'subagent_passes': 1000,
                                                   'future': 42}, 'unrelated': {'key': 'value'}}))
    prefs = load_session_preferences(path, {'model_1': {}, 'model_2': {}}, default_passes=3)
    assert prefs == {'media_defaults': {}, 'npu_acceleration': False, 'active_model': 'model_1', 'pro_branches': False, 'best_work_passes': 3,
                     'agent_limit': 4, 'subagent_pro': None, 'subagent_passes': None}
    save_session_preferences(path, active_model='model_2', agent_limit=2, subagent_pro=True, subagent_passes=3)
    prefs = load_session_preferences(path, {'model_1': {}, 'model_2': {}})
    assert prefs['active_model'] == 'model_2' and prefs['agent_limit'] == 2
    assert prefs['subagent_pro'] is True and prefs['subagent_passes'] == 3
    stored = json.loads(path.read_text())
    assert stored['desktop_session']['future'] == 42
    assert stored['unrelated'] == {'key': 'value'}
    assert not list(tmp_path.glob('*.tmp'))
    path.write_text('invalid-json')
    assert load_session_preferences(path, {'model_1': {}})['active_model'] == 'model_1'
    with pytest.raises(ValueError):
        save_session_preferences(path, active_model='model_2')
    assert path.read_text() == 'invalid-json'


def test_media_defaults_merge_and_persist(tmp_path):
    from core.gui_session_preferences import load_session_preferences, save_session_preferences
    path=tmp_path / "prefs.json"
    save_session_preferences(path, media_defaults={"image":"custom_image","video":"video_model","audio":"audio_model"}, pro_branches=False)
    save_session_preferences(path, agent_limit=3)
    prefs=load_session_preferences(path,{})
    assert prefs["media_defaults"]=={"image":"custom_image","video":"video_model","audio":"audio_model"}
    assert prefs["agent_limit"]==3 and prefs["pro_branches"] is False


def test_media_defaults_dialog_contains_only_installed_and_saves_independently(tmp_path):
    from types import SimpleNamespace
    from core.gui_session_preferences import load_session_preferences
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip('A desktop display is required')
    root.withdraw()
    path = tmp_path / 'prefs.json'
    models = [('img1', {'model_type':'image','name':'Installed image'}),
              ('img2', {'model_type':'image','name':'Second installed image'}),
              ('vid', {'model_type':'video','name':'Installed video'})]
    app = SimpleNamespace(root=root, multimodal=SimpleNamespace(installed_models=lambda:models),
                          _session_preferences={'media_defaults':{},'active_model':'text'}, _session_preferences_path=path)
    try:
        app_gui.SmartAIChatbotApp._open_media_defaults_dialog(app)
        modal = next(w for w in root.winfo_children() if isinstance(w,tk.Toplevel))
        rows = [w for w in _widgets(modal) if isinstance(w,ttk.Combobox)]
        assert len(rows)==2  # no installed audio models: no selectable audio preset
        assert 'img2' in str(rows[0].cget('values'))
        rows[0].current(2)
        rows[1].current(1)
        next(w for w in _widgets(modal) if isinstance(w,ttk.Button) and w.cget('text')=='Save defaults').invoke()
        assert app._session_preferences['active_model']=='text'
        assert load_session_preferences(path,{})['media_defaults']=={'image':'img2','video':'vid'}
    finally:
        root.destroy()
