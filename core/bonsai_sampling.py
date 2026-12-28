"""Publisher sampling defaults for ordinary Bonsai 2.5 text generation.

The model's actual rendered assistant prefix decides thinking vs instruct mode.
The context-local desktop scope never changes the Pro search ladder, explicit
local API requests, synthetic calibration, or another selected model's policy.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar


_desktop_single = ContextVar('bonsai25_desktop_single_sampling', default=None)


def publisher_defaults(thinking):
    return {'temperature': 1.0 if thinking else .7, 'top_p': .95 if thinking else .8,
            'top_k': 20, 'min_p': 0.0, 'repeat_penalty': 1.0,
            'presence_penalty': 0.0 if thinking else 1.5, 'frequency_penalty': 0.0}


def _kind(owner):
    if getattr(owner, 'publisher_chat_template', False) is True:
        return 'native'
    info = getattr(owner, 'model_info', None)
    if isinstance(info, dict) and info.get('bonsai25_mtp') is True:
        return 'mlx'
    return None


def active_bonsai_owner(engine):
    active = getattr(engine, 'active_backend', None)
    owner = getattr(engine, {'gguf': 'gguf_backend', 'mlx': 'mlx_backend'}.get(active, '_no_bonsai_owner'), None)
    kind = _kind(owner)
    if (active == 'gguf' and kind == 'native') or (active == 'mlx' and kind == 'mlx'):
        return owner
    return None


def desktop_defaults(engine, formatted):
    if active_bonsai_owner(engine) is None or not isinstance(formatted, str):
        return None
    from core.gui_thinking import _OPEN
    return publisher_defaults(formatted.rstrip().casefold().endswith(tuple(_OPEN)))


@contextmanager
def desktop_single_sampling(profile):
    token = _desktop_single.set(profile)
    try:
        yield
    finally:
        _desktop_single.reset(token)


def scoped_top_p(owner, default):
    profile = _desktop_single.get()
    return profile['top_p'] if profile is not None and _kind(owner) else default


def scoped_sampling_kwargs(owner):
    profile = _desktop_single.get()
    kind = _kind(owner)
    if profile is None or kind is None:
        return {}
    extra = {key: value for key, value in profile.items() if key not in {'temperature', 'top_p'}}
    return {'desktop_sampling': extra} if kind == 'mlx' else extra
