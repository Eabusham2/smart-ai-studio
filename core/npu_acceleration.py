"""Exact-artifact NPU discovery and routing. No implicit conversion or replacement.

An installed execution provider is a candidate, not proof that its NPU ran a
model. The worker must successfully load and execute the explicit device.
"""
from __future__ import annotations

import importlib
import json
import platform
from pathlib import Path
from typing import Any

_MAX_CONFIG = 4 * 1024 * 1024
_OPENVINO_FILES = tuple(f'{name}.{ext}' for name in (
    'openvino_model', 'openvino_tokenizer', 'openvino_detokenizer') for ext in ('xml', 'bin'))


def _read_config(path: Path) -> dict:
    if path.stat().st_size > _MAX_CONFIG:
        raise ValueError(f'Configuration is too large: {path.name}')
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise ValueError(f'Invalid configuration: {path.name}')
    return value


def _required_file(root: Path, name: str) -> Path:
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f'Model artifact is outside the selected directory: {name}')
    if not path.is_file() or path.stat().st_size <= 0:
        raise ValueError(f'Missing or empty model artifact: {name}')
    return path


def _positive_context(value, default=1024):
    return value if type(value) is int and 0 < value <= 4_194_304 else default


def _provider_name(value):
    return str(value or '').lower().removesuffix('executionprovider')


def _provider_options(session, provider):
    for row in session.get('provider_options', []) or []:
        if not isinstance(row, dict):
            continue
        for key, values in row.items():
            if _provider_name(key) == provider and isinstance(values, dict):
                return dict(values)
        if _provider_name(row.get('name')) == provider:
            values = row.get('options') or {}
            if isinstance(values, list):
                values = dict(values)
            if isinstance(values, dict):
                return dict(values)
    return {}


def inspect_npu_artifact(path) -> dict | None:
    """Admit an explicitly selected local text export, never infer from a label."""
    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        return None
    common = {'controller_runtime': 'npu_text', 'backend_family': 'npu_text',
              'model_type': 'text', 'task': 'text', 'input_modalities': ['text'],
              'model_path': str(root), 'path': str(root), 'ok': True,
              'source_kind': 'local', 'requires_local_validation': False,
              'precision': 'Selected exported graph; unchanged', 'ternary': False,
              'trainable': False, 'inference_only': True, 'npu_mtp_verified': False,
              'execution_compatibility': 'unverified'}
    if (root / 'openvino_model.xml').exists():
        for name in _OPENVINO_FILES:
            _required_file(root, name)
        config = _read_config(root / 'config.json') if (root / 'config.json').is_file() else {}
        if config.get('vision_config') or config.get('audio_config') or config.get('is_encoder_decoder'):
            raise ValueError('The NPU text route requires a decoder-only text export.')
        context = _positive_context(config.get('max_position_embeddings'))
        return {**common, 'npu_format': 'openvino_ir', 'npu_vendor': 'intel',
                'max_context': context, 'default_context': min(context, 1024),
                'weight_files': ['openvino_model.bin'], 'companion_files': list(_OPENVINO_FILES)}
    if (root / 'genai_config.json').exists():
        data = _read_config(root / 'genai_config.json')
        model = data.get('model') or {}
        decoder = model.get('decoder') or {}
        if not isinstance(decoder, dict) or not decoder.get('filename') or decoder.get('pipeline'):
            raise ValueError('Use a single-decoder ONNX Runtime GenAI text export.')
        if any(model.get(key) for key in ('vision', 'speech', 'encoder', 'embedding')):
            raise ValueError('The NPU text route requires a decoder-only text export.')
        _required_file(root, str(decoder['filename']))
        _required_file(root, 'tokenizer.json')
        _required_file(root, 'tokenizer_config.json')
        if not isinstance(_read_config(root / 'tokenizer_config.json').get('chat_template'), str):
            raise ValueError('Use an export with its original string chat template.')
        session = decoder.get('session_options') or {}
        if not isinstance(session, dict):
            raise ValueError('Missing GenAI decoder session options.')
        if session.get('custom_ops_library'):
            raise ValueError('Local NPU imports cannot load custom executable libraries.')
        providers = {_provider_name(v) for v in session.get('providers', []) or []}
        for row in session.get('provider_options', []) or []:
            if isinstance(row, dict):
                providers |= {_provider_name(row.get('name'))} if row.get('name') else {_provider_name(k) for k in row}
        if providers not in ({'vitisai'}, {'qnn'}):
            raise ValueError('Select a vendor NPU-only GenAI export with one explicit VitisAI or QNN provider.')
        provider = next(iter(providers))
        if session.get('disable_cpu_ep_fallback') is not True:
            raise ValueError('NPU-only GenAI export must explicitly disable CPU fallback.')
        options = _provider_options(session, provider)
        if provider == 'qnn':
            backend = str(options.get('backend_path', '')).lower()
            kind = str(options.get('backend_type', '')).lower()
            if (backend and backend not in {'qnnhtp.dll', 'libqnnhtp.so'}) or (kind and kind != 'htp') or not (backend or kind == 'htp'):
                raise ValueError('Qualcomm NPU requires the official QNN HTP backend, not CPU/GPU or a custom DLL.')
        context = _positive_context(model.get('context_length'))
        return {**common, 'npu_format': 'ort_genai', 'npu_vendor': 'amd' if provider == 'vitisai' else 'qualcomm',
                'max_context': context, 'default_context': min(context, 4096),
                'weight_files': [str(decoder['filename'])], 'companion_files': ['genai_config.json', 'tokenizer.json', 'tokenizer_config.json']}
    return None


def probe_npu_backends() -> dict:
    """Lightweight detection only. OGA provider registration is not device execution."""
    probe = {v: {'available': False, 'verified': False, 'detail': 'Runtime not installed'}
             for v in ('intel', 'amd', 'qualcomm')}
    try:
        ov = importlib.import_module('openvino')
        core = ov.Core()
        matches = [str(d) for d in core.available_devices if str(d).split('.')[0].upper() == 'NPU']
        if matches:
            name = core.get_property(matches[0], 'FULL_DEVICE_NAME')
            probe['intel'] = {'available': True, 'verified': False, 'device': matches[0], 'detail': str(name)}
        else:
            probe['intel']['detail'] = 'OpenVINO installed; no NPU enumerated'
    except (ImportError, OSError, RuntimeError, AttributeError) as exc:
        probe['intel']['detail'] = str(exc)
    try:
        ort = importlib.import_module('onnxruntime')
        providers = set(ort.get_available_providers())
        for vendor, provider in [('amd','VitisAIExecutionProvider'), ('qualcomm','QNNExecutionProvider')]:
            if provider in providers:
                probe[vendor] = {'available': True, 'verified': False, 'provider': provider,
                                 'detail': 'Execution provider registered; NPU execution requires strict model test'}
            else:
                probe[vendor]['detail'] = f'{provider} is not registered'
    except (ImportError, OSError, RuntimeError, AttributeError) as exc:
        for v in ('amd','qualcomm'):
            probe[v]['detail'] = str(exc)
    return probe


def npu_execution_plan(info: dict, enabled: bool, *, available: dict) -> dict:
    fmt, vendor = info.get('npu_format'), info.get('npu_vendor')
    if fmt not in ('openvino_ir', 'ort_genai') or vendor not in ('intel', 'amd', 'qualcomm'):
        raise ValueError('The selected model has no admitted NPU export.')
    if not enabled:
        return {'format': fmt, 'vendor': vendor, 'device': 'CPU', 'requested': False}
    status = available.get(vendor)
    if isinstance(status, dict):
        status = status.get('available')
    if status is not True:
        raise RuntimeError(f'{vendor} NPU runtime unavailable; the selected model was not changed.')
    return {'format': fmt, 'vendor': vendor, 'device': 'NPU', 'requested': True}


def describe_npu_selection(info: dict, enabled: bool) -> dict:
    if not enabled:
        return {'active': False, 'requested': False, 'message': 'NPU acceleration off.'}
    if info.get('npu_format'):
        return {'active': False, 'requested': True, 'message': 'NPU requested; execution must be verified at load/generation.'}
    if info.get('bonsai25_mtp'):
        return {'active': False, 'requested': True, 'message': 'NPU unavailable for the exact Bonsai GGUF/MTP checkpoint; retaining native MTP.'}
    return {'active': False, 'requested': True, 'message': 'No NPU graph for the selected checkpoint; retaining its existing backend.'}
