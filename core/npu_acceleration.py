"""Exact-artifact NPU discovery and routing. No implicit conversion or replacement.

An installed execution provider is a candidate, not proof that its NPU ran a
model. The worker must successfully load and execute the explicit device.
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import json
import os
import platform
from pathlib import Path
from typing import Any

_MAX_CONFIG = 4 * 1024 * 1024
_OPENVINO_FILES = tuple(f'{name}.{ext}' for name in (
    'openvino_model', 'openvino_tokenizer', 'openvino_detokenizer') for ext in ('xml', 'bin'))


_OPENVINO_VLM_FILES = tuple(f'{name}.{ext}' for name in (
    'openvino_language_model', 'openvino_text_embeddings_model',
    'openvino_vision_embeddings_model', 'openvino_tokenizer',
    'openvino_detokenizer') for ext in ('xml', 'bin'))
_LFM3_CONFIG_FILES = ('config.json', 'generation_config.json', 'preprocessor_config.json',
                     'tokenizer_config.json', 'chat_template.jinja')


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
    if (root / 'openvino_language_model.xml').exists():
        for name in _OPENVINO_VLM_FILES + _LFM3_CONFIG_FILES:
            _required_file(root, name)
        config = _read_config(root / 'config.json')
        if (config.get('model_type') != 'lfm3_vl'
                or 'Lfm3VlForConditionalGeneration' not in config.get('architectures', [])
                or not isinstance(config.get('vision_config'), dict)
                or not isinstance(config.get('text_config'), dict)):
            raise ValueError('This OpenVINO multimodal route currently requires an LFM3-VL export.')
        processor = _read_config(root / 'preprocessor_config.json')
        size = processor.get('size') or {}
        if (processor.get('patch_size') != 16 or processor.get('merge_size') != 2
                or size.get('shortest_edge') != 65536 or size.get('longest_edge') != 16777216):
            raise ValueError('LFM3-VL export uses an unverified image processor geometry.')
        context = _positive_context(config['text_config'].get('max_position_embeddings'))
        return {**common, 'npu_format': 'openvino_vlm', 'npu_vendor': 'intel',
                'input_modalities': ['text', 'image'], 'max_context': context,
                'default_context': min(context, 2048),
                'weight_files': [name for name in _OPENVINO_VLM_FILES if name.endswith('.bin')],
                'companion_files': list(_OPENVINO_VLM_FILES + _LFM3_CONFIG_FILES)}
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
        if session.get('custom_ops_library') or session.get('custom_ops_libraries'):
            raise ValueError('Local NPU imports cannot load custom executable libraries.')
        providers = {_provider_name(v) for v in session.get('providers', []) or []}
        for row in session.get('provider_options', []) or []:
            if isinstance(row, dict):
                providers |= {_provider_name(row.get('name'))} if row.get('name') else {_provider_name(k) for k in row}
        if providers not in ({'vitisai'}, {'ryzenai'}, {'qnn'}):
            raise ValueError('Select a vendor NPU-only GenAI export with one explicit VitisAI, RyzenAI or QNN provider.')
        provider = next(iter(providers))
        legacy_fallback = session.get('disable_cpu_ep_fallback')
        strict_fallback = session.get('session.disable_cpu_ep_fallback')
        # Current OGA uses an ORT session config entry consisting of strings.
        # Keep admission of older vendor schemas, but never permit conflicting
        # instructions or explicitly enabled CPU fallback.
        if (('disable_cpu_ep_fallback' in session and legacy_fallback is not True)
                or ('session.disable_cpu_ep_fallback' in session and strict_fallback != '1')
                or (provider != 'ryzenai' and legacy_fallback is not True and strict_fallback != '1')):
            raise ValueError('NPU-only GenAI export must explicitly disable CPU fallback.')
        options = _provider_options(session, provider)
        # Multiple provider rows could override a preceding explicit HTP or NPU setting.
        provider_rows = [row for row in session.get('provider_options', []) or []
                         if isinstance(row, dict) and (_provider_name(row.get('name')) == provider
                             or any(_provider_name(key) == provider for key in row))]
        if len(provider_rows) > 1:
            raise ValueError('Use one unambiguous vendor NPU provider configuration.')
        weight_files = [str(decoder['filename'])]
        if provider == 'qnn':
            backend = str(options.get('backend_path', '')).lower()
            kind = str(options.get('backend_type', '')).lower()
            filtering = options.get('device_filtering_options') or {}
            filter_type = str(filtering.get('hardware_device_type', '')).lower() if isinstance(filtering, dict) else 'invalid'
            if ((backend and backend not in {'qnnhtp.dll', 'libqnnhtp.so'})
                    or (kind and kind != 'htp') or (filter_type and filter_type != 'npu')
                    or not (backend or kind == 'htp' or filter_type == 'npu')):
                raise ValueError('Qualcomm NPU requires the official QNN HTP backend, not CPU/GPU or a custom DLL.')
        elif provider == 'ryzenai':
            # AMD's official NPU-only OGA exports explicitly set this option.
            # The vendor's hybrid GPU/NPU exports require their own verification
            # and are not mislabeled as exclusive NPU generation here.
            if options.get('hybrid_opt_token_backend') != 'npu':
                raise ValueError('Select a RyzenAI NPU-only export with explicit NPU token backend.')
            external = options.get('external_data_file')
            if not isinstance(external, str) or not external:
                raise ValueError('RyzenAI NPU-only export must include its exact external model data.')
            _required_file(root, external)
            weight_files.append(external)
        context = _positive_context(model.get('context_length'))
        return {**common, 'npu_format': 'ort_genai', 'npu_vendor': 'qualcomm' if provider == 'qnn' else 'amd',
                'npu_provider': provider, 'max_context': context, 'default_context': min(context, 4096),
                'weight_files': weight_files, 'companion_files': ['genai_config.json', 'tokenizer.json', 'tokenizer_config.json']}
    return None


def _openvino_cache_root() -> Path:
    """App-owned disposable cache outside the selected model directory."""
    if platform.system() == 'Windows':
        local = Path(os.environ.get('LOCALAPPDATA') or Path.home() / 'AppData' / 'Local')
        return local / 'SmartAI' / 'runtimes' / 'openvino-npu-cache'
    if platform.system() == 'Darwin':
        return Path.home() / 'Library' / 'Caches' / 'SmartAI' / 'openvino-npu-cache'
    base = Path(os.environ.get('XDG_CACHE_HOME') or Path.home() / '.cache')
    if not base.is_absolute():
        base = Path.home() / '.cache'
    return base / 'smart-ai-studio' / 'openvino-npu-cache'


def _openvino_device_cache_identity(ov, core, device, name):
    """Do not reuse binary blobs across runtime, driver or hardware changes."""
    try:
        identity = {'runtime': str(ov.get_version()), 'device': str(device),
                    'name': str(name)}
        for label, key in (('architecture', 'DEVICE_ARCHITECTURE'),
                           ('driver', 'NPU_DRIVER_VERSION'),
                           ('compiler', 'NPU_COMPILER_VERSION')):
            identity[label] = str(core.get_property(device, key))
        return identity if all(identity.values()) else None
    except (AttributeError, RuntimeError, TypeError, ValueError):
        # Inference remains available when older plugins lack a safe cache key.
        return None


def openvino_cache_directory(model_root, plan, properties, genai_version) -> Path | None:
    """Return a fresh identity-specific directory for a weightless NPU blob.

    Only file metadata is read. Hashing multi-GiB weights on every load would
    erase the cache benefit; the runtime still checks the IR/blob contract.
    Missing fingerprints, unwritable roots or suspicious paths disable the
    optional cache without changing model or device selection.
    """
    if (plan.get('format') not in ('openvino_ir', 'openvino_vlm') or plan.get('vendor') != 'intel'
            or plan.get('device') != 'NPU' or plan.get('requested') is not True
            or not isinstance(genai_version, str) or not genai_version):
        return None
    identity = plan.get('cache_identity')
    if not isinstance(identity, dict) or not all(isinstance(identity.get(key), str)
            and identity[key] for key in ('runtime','device','name','architecture','driver','compiler')):
        return None
    try:
        model = Path(model_root).resolve(strict=True)
        files = []
        # Include generation/tokenizer configuration and the graph/weights;
        # also fingerprint any other local IR/config companion used by GenAI.
        for file in sorted(model.iterdir()):
            if file.suffix.lower() not in {'.xml','.bin','.json','.jinja'}:
                continue
            candidate = file.resolve(strict=True)
            if not candidate.is_relative_to(model) or not candidate.is_file():
                return None
            stat = candidate.stat()
            files.append([file.name, stat.st_size, stat.st_mtime_ns, stat.st_ino])
        required = (_OPENVINO_VLM_FILES + _LFM3_CONFIG_FILES
                    if plan['format'] == 'openvino_vlm' else _OPENVINO_FILES)
        if not set(required).issubset(row[0] for row in files):
            return None
        state = {'schema': 1, 'format': plan['format'], 'model': str(model), 'files': files, 'device': identity,
                 'genai': genai_version, 'properties': properties,
                 'cache_mode': 'OPTIMIZE_SIZE'}
        digest = hashlib.sha256(json.dumps(state, sort_keys=True, separators=(',',':'),
                                           allow_nan=False).encode('utf-8')).hexdigest()
        cache = _openvino_cache_root().resolve()
        if cache.is_relative_to(model):
            return None
        folder = cache / digest
        if folder.is_symlink() or folder.resolve().parent != cache:
            return None
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not folder.is_dir() or folder.is_symlink() or folder.resolve().parent != cache:
            return None
        return folder
    except (OSError, RuntimeError, TypeError, ValueError):
        return None


def qnn_provider_plugin() -> tuple[str, str] | None:
    """Locate the official installed QNN EP package, not a model-supplied DLL."""
    try:
        plugin = importlib.import_module('onnxruntime_qnn')
        name = plugin.get_ep_name()
        path = Path(plugin.get_library_path())
        if name == 'QNNExecutionProvider' and path.is_absolute() and path.is_file():
            return name, str(path.resolve())
    except (ImportError, OSError, RuntimeError, AttributeError, TypeError, ValueError):
        pass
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
            # The existing explicit NPU selection addresses the default NPU.
            # Cache only when that device can be identified unambiguously.
            if len(matches) == 1:
                identity = _openvino_device_cache_identity(ov, core, matches[0], name)
                if identity:
                    probe['intel']['cache_identity'] = identity
        else:
            probe['intel']['detail'] = 'OpenVINO installed; no NPU enumerated'
    except (ImportError, OSError, RuntimeError, AttributeError) as exc:
        probe['intel']['detail'] = str(exc)
    try:
        ort = importlib.import_module('onnxruntime')
        providers = set(ort.get_available_providers())
        for vendor, candidates in [('amd',('RyzenAIExecutionProvider','VitisAIExecutionProvider')),
                                   ('qualcomm',('QNNExecutionProvider',))]:
            provider = next((value for value in candidates if value in providers), None)
            if provider:
                probe[vendor] = {'available': True, 'verified': False, 'provider': provider,
                                 'detail': 'Execution provider registered; NPU execution requires strict model test'}
            else:
                probe[vendor]['detail'] = f'{"/".join(candidates)} is not registered'
    except (ImportError, OSError, RuntimeError, AttributeError) as exc:
        for v in ('amd','qualcomm'):
            probe[v]['detail'] = str(exc)
    # Modern Qualcomm OGA uses an EP plugin loaded in its own runtime.
    # An installed plugin or AMD vendor wheel is only an unverified candidate.
    if not probe['qualcomm']['available'] and qnn_provider_plugin():
        try:
            og = importlib.import_module('onnxruntime_genai')
            if callable(getattr(og, 'register_execution_provider_library', None)):
                probe['qualcomm'] = {'available': True, 'verified': False,
                                     'provider': 'QNNExecutionProvider',
                                     'detail': 'Official QNN plugin; NPU execution requires strict model test'}
        except (ImportError, OSError, RuntimeError, AttributeError):
            pass
    if not probe['amd']['available']:
        try:
            importlib.metadata.version('onnxruntime-genai-directml-ryzenai')
            importlib.import_module('onnxruntime_genai')
            probe['amd'] = {'available': True, 'verified': False, 'provider': 'RyzenAI',
                            'detail': 'AMD vendor GenAI runtime; NPU execution requires strict model test'}
        except (ImportError, OSError, RuntimeError, AttributeError, importlib.metadata.PackageNotFoundError):
            pass
    return probe


def probe_openvino_gpu() -> str | None:
    """Return an enumerated Intel GPU for explicit same-export execution (no AUTO)."""
    try:
        ov = importlib.import_module('openvino')
        core = ov.Core()
        candidates = []
        all_gpu_count = 0
        for device in core.available_devices:
            device = str(device)
            if device.split('.')[0].upper() != 'GPU':
                continue
            all_gpu_count += 1
            name = str(core.get_property(device, 'FULL_DEVICE_NAME')).lower()
            if 'intel' not in name:
                continue
            # Arc first on multi-GPU systems; no hidden CPU or NPU substitution.
            candidates.append(('arc' not in name, device))
        return ('GPU' if all_gpu_count == 1 else min(candidates)[1]) if candidates else None
    except (ImportError, OSError, RuntimeError, AttributeError, TypeError, ValueError):
        return None


def npu_execution_plan(info: dict, enabled: bool, *, available: dict) -> dict:
    fmt, vendor = info.get('npu_format'), info.get('npu_vendor')
    if fmt not in ('openvino_ir', 'openvino_vlm', 'ort_genai') or vendor not in ('intel', 'amd', 'qualcomm'):
        raise ValueError('The selected model has no admitted NPU export.')
    provider = info.get('npu_provider')
    if not enabled:
        device = 'CPU'
        gpu = available.get('openvino_gpu')
        if (fmt in ('openvino_ir', 'openvino_vlm') and vendor == 'intel'
                and isinstance(gpu, str) and (gpu == 'GPU' or
                    (gpu.startswith('GPU.') and gpu[4:].isdigit()))):
            device = gpu
        plan = {'format': fmt, 'vendor': vendor, 'device': device, 'requested': False}
        if provider:
            plan['npu_provider'] = provider
        return plan
    details = available.get(vendor)
    status = details.get('available') if isinstance(details, dict) else details
    if status is not True:
        raise RuntimeError(f'{vendor} NPU runtime unavailable; the selected model was not changed.')
    plan = {'format': fmt, 'vendor': vendor, 'device': 'NPU', 'requested': True}
    gpu = available.get('openvino_gpu')
    if (fmt == 'openvino_vlm' and vendor == 'intel'
            and isinstance(gpu, str) and (gpu == 'GPU' or
                (gpu.startswith('GPU.') and gpu[4:].isdigit()))):
        plan['vision_gpu'] = gpu
    if vendor == 'intel' and isinstance(details, dict) and details.get('cache_identity'):
        plan['cache_identity'] = details['cache_identity']
    if provider:
        plan['npu_provider'] = provider
    return plan


def describe_npu_selection(info: dict, enabled: bool) -> dict:
    if not enabled:
        return {'active': False, 'requested': False, 'message': 'NPU acceleration off.'}
    if info.get('npu_format'):
        return {'active': False, 'requested': True, 'message': 'NPU requested; execution must be verified at load/generation.'}
    if info.get('bonsai25_mtp'):
        return {'active': False, 'requested': True, 'message': 'NPU unavailable for the exact Bonsai GGUF/MTP checkpoint; retaining native MTP.'}
    return {'active': False, 'requested': True, 'message': 'No NPU graph for the selected checkpoint; retaining its existing backend.'}
