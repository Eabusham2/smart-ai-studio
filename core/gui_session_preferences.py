"""Persist desktop choices, not model residency or generation state."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile

from core.gui_speed_tuning import _PREF_LOCK


def load_session_preferences(path, models, *, default_passes=2):
    """Validate individual fields so a stale model or malformed value is harmless."""
    try:
        root = json.loads(Path(path).read_text(encoding='utf-8'))
        values = root.get('desktop_session', {})
        if not isinstance(values, dict):
            values = {}
    except (OSError, ValueError, TypeError, AttributeError):
        values = {}
    model = values.get('active_model')
    pro = values.get('pro_branches')
    passes = values.get('best_work_passes')
    agent_limit = values.get('agent_limit')
    subagent_pro = values.get('subagent_pro')
    subagent_passes = values.get('subagent_passes')
    media = values.get('media_defaults', {})
    media = {kind: value for kind, value in media.items()
             if kind in {'image', 'video', 'audio'} and isinstance(value, str) and value.strip()} if isinstance(media, dict) else {}
    return {
        'media_defaults': media,
        'npu_acceleration': values.get('npu_acceleration') if type(values.get('npu_acceleration')) is bool else False,
        'active_model': model if isinstance(model, str) and model in models else 'model_1',
        'pro_branches': pro if type(pro) is bool else True,
        'best_work_passes': passes if type(passes) is int and passes >= 1 else default_passes,
        'agent_limit': agent_limit if type(agent_limit) is int and agent_limit >= 1 else 4,
        'subagent_pro': subagent_pro if type(subagent_pro) is bool else None,
        'subagent_passes': subagent_passes if type(subagent_passes) is int and 1 <= subagent_passes <= 999 else None,
    }


def save_session_preferences(path, **changes):
    """Merge only changed preferences, atomically and without losing other settings."""
    target = Path(path)
    with _PREF_LOCK:
        data = json.loads(target.read_text(encoding='utf-8')) if target.exists() else {}
        if not isinstance(data, dict):
            raise ValueError('App preferences are not a JSON object')
        previous = data.get('desktop_session', {})
        data['desktop_session'] = {**(previous if isinstance(previous, dict) else {}), **changes}
        target.parent.mkdir(parents=True, exist_ok=True)
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=target.parent,
                                             prefix=target.name + '.', suffix='.tmp', delete=False) as handle:
                temp_path = handle.name
                json.dump(data, handle, indent=2, sort_keys=True, allow_nan=False)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, target)
        finally:
            if temp_path and os.path.exists(temp_path):
                os.unlink(temp_path)


def remember_session_preferences(app, **changes):
    """Read-only/synthetic app instances have no preference destination."""
    current = getattr(app, '_session_preferences', None)
    if isinstance(current, dict):
        current.update(changes)
    path = getattr(app, '_session_preferences_path', None)
    if path is not None:
        try:
            save_session_preferences(path, **changes)
        except (OSError, ValueError, TypeError) as exc:
            print(f'Desktop preferences could not be saved: {exc}')
