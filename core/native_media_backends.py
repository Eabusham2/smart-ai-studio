"""Additional exact-revision native media paths, with verified original fallback.

The publisher's ROCm packages are optional and hardware-selected. They are
not bundled into every installation, never change model weights, and need a
working AMD driver before being selected. Existing CUDA/Vulkan/Metal/CPU
packages remain authoritative fallbacks. A locally built, receipt-verified
SYCL bundle can be evaluated without switching source or model revisions.
"""
from __future__ import annotations

import hashlib
from importlib import import_module
import json
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shutil
import stat
import subprocess
import tempfile
import time
import threading
import urllib.request
import zipfile

def _native_runtime():
    """Resolve the current native runtime without retaining a replaced module."""
    return import_module("core.gguf_image_runtime")

_RELEASE = 'master-1352-400a530'
_ASSETS = {
    'Windows': ('sd-master-400a530-bin-win-rocm-10.1.0-x64.zip', 124079072,
                '158885576345388b124c1dc0aed4903c38dae98ca89e02dfbee983d595902447'),
    'Linux': ('sd-master-400a530-bin-Linux-Ubuntu-24.04-x86_64-rocm-10.1.0.zip', 128843273,
              'ad89be621224bf44ea556ea6d3601eb7bb8592992cd6c6e19e79f59440e47b2d'),
}
_LOCK = threading.RLock()
_UNAVAILABLE = set()


def _amd_compatible():
    native = _native_runtime()
    from accelerator_runtime import display_vendors, nvidia_hint
    if (native.SD_CPP_COMMIT != '400a53052b71177602590abfb33f8a39829d7d0a'
            or native.GGML_COMMIT != '1b15aef807daf06dd5b1818970f53a1f1855fc73'
            or native._machine() != 'x86_64' or platform.system() not in _ASSETS):
        return False
    if 'amd' not in display_vendors() or nvidia_hint():
        return False
    if platform.system() == 'Linux':
        # This exact publisher binary was built on Ubuntu 24.04. Do not attempt
        # it on older glibc or without a usable ROCm device/driver installation.
        try:
            libc, version = platform.libc_ver()
            if libc != 'glibc' or tuple(map(int, version.split('.')[:2])) < (2, 39):
                return False
            if not os.access('/dev/kfd', os.R_OK | os.W_OK):
                return False
            import ctypes
            ctypes.CDLL('libamdhip64.so.7')
        except (OSError, ValueError):
            return False
    return True


def _download(asset, target, cancel_event, progress_callback):
    native = _native_runtime()
    name, size, digest = asset
    url = f'https://github.com/leejet/stable-diffusion.cpp/releases/download/{_RELEASE}/{name}'
    h, written = hashlib.sha256(), 0
    req = urllib.request.Request(url, headers={'User-Agent': 'SmartAIStudio/native-media-runtime'})
    with urllib.request.urlopen(req, timeout=45) as source, target.open('wb') as out:
        while chunk := source.read(1024 * 1024):
            native._check_cancelled(cancel_event)
            written += len(chunk)
            if written > size:
                raise RuntimeError('Native ROCm asset exceeded its pinned size')
            h.update(chunk)
            out.write(chunk)
            if progress_callback and written % (16 * 1024 * 1024) < len(chunk):
                progress_callback(0.01, f'Preparing AMD ROCm runtime ({written * 100 // size}%)')
    if written != size or h.hexdigest() != digest:
        raise RuntimeError('Native ROCm publisher asset SHA-256/size mismatch')


def _extract_cli(archive, stage, system, cancel_event=None):
    """Use the pinned archive's CLI and libraries only; regularize safe links."""
    native = _native_runtime()
    with zipfile.ZipFile(archive) as z:
        entries = {}
        for entry in z.infolist():
            name = PurePosixPath(entry.filename)
            if name.is_absolute() or '..' in name.parts or '\\' in entry.filename or ':' in entry.filename:
                raise RuntimeError('Unsafe native runtime archive path')
            if entry.is_dir():
                continue
            parts = name.parts
            if system == 'Linux':
                if len(parts) != 3 or parts[:2] != ('build', 'bin'):
                    continue
            elif len(parts) != 1:
                continue
            item = parts[-1]
            if item.startswith('sd-server') or item.startswith('start-server'):
                continue
            if not (item in {'sd-cli', 'sd-cli.exe'} or item.endswith(('.dll', '.txt')) or '.so' in item):
                continue
            if item in entries:
                raise RuntimeError('Duplicate native runtime filename')
            entries[item] = entry
        if sum(e.file_size for e in entries.values()) > 2_500_000_000:
            raise RuntimeError('Native runtime archive unexpectedly large')
        # Linux archive symlinks are relative links to versioned libraries.
        # Resolve within the allowed manifest and copy bytes, never create links.
        def resolve(name, seen=frozenset()):
            if name in seen or name not in entries:
                raise RuntimeError('Invalid native runtime library link')
            entry = entries[name]
            if not stat.S_ISLNK(entry.external_attr >> 16):
                return entry
            target = z.read(entry).decode('utf-8')
            if PurePosixPath(target).name != target or target in {'', '.', '..'}:
                raise RuntimeError('Unsafe native runtime link')
            return resolve(target, seen | {name})
        for name in entries:
            native._check_cancelled(cancel_event)
            entry = resolve(name)
            with z.open(entry) as src, (stage / name).open('wb') as out:
                while chunk := src.read(1024 * 1024):
                    native._check_cancelled(cancel_event)
                    out.write(chunk)
            if system == 'Linux':
                (stage / name).chmod(0o755 if name == 'sd-cli' or '.so' in name else 0o644)
        if not (stage / ('sd-cli.exe' if system == 'Windows' else 'sd-cli')).is_file():
            raise RuntimeError('Native ROCm archive has no CLI')


def _device(executable, kind, cancel_event):
    native = _native_runtime()
    listing = native.probe_sd_cpp_runtime(executable, cancel_event=cancel_event)
    pattern = r'(?:HIP|ROCm)\d+' if kind == 'hip' else r'SYCL\d+'
    for line in listing.splitlines():
        head = line.split('\t', 1)[0].strip()
        if re.fullmatch(pattern, head, re.I) and not re.search(r'\bCPU\b|software', line, re.I):
            return head.lower(), listing
    raise RuntimeError(f'No real {kind.upper()} graphics device reported')


def _rocm_runtime(cancel_event, progress_callback):
    native = _native_runtime()
    from config.paths import get_portable_data_dir
    system = platform.system()
    asset = _ASSETS[system]
    root = Path(get_portable_data_dir()) / 'runtimes' / 'native-media-rocm' / asset[2][:16]
    executable_name = 'sd-cli.exe' if system == 'Windows' else 'sd-cli'
    with _LOCK:
        if root.exists():
            executable, receipt = native.validate_runtime_bundle(root)
            if receipt.get('publisher_asset_sha256') != asset[2] or receipt.get('backend') != 'hip':
                raise RuntimeError('Native ROCm provenance mismatch')
            return executable, _device(executable, 'hip', cancel_event)[0]
        root.parent.mkdir(parents=True, exist_ok=True)
        failed_probe = root.parent / (asset[2][:16] + '.probe-failed')
        if failed_probe.is_file() and time.time() - failed_probe.stat().st_mtime < 24 * 3600:
            raise RuntimeError('Native ROCm was unavailable recently; retaining the original runtime')
        if shutil.disk_usage(root.parent).free < 5 * 1024**3:
            raise RuntimeError('Insufficient disk space for optional native ROCm runtime')
        with tempfile.TemporaryDirectory(prefix='.rocm-', dir=root.parent) as temporary:
            temporary = Path(temporary)
            archive, stage = temporary / 'publisher.zip', temporary / 'runtime'
            stage.mkdir()
            _download(asset, archive, cancel_event, progress_callback)
            _extract_cli(archive, stage, system, cancel_event)
            # The archive itself is verified against the official release SHA;
            # the exact ggml source gitlink was verified at this commit too.
            executable = stage / executable_name
            try:
                device, listing = _device(executable, 'hip', cancel_event)
            except native.GGUFMediaCancelled:
                raise
            except (RuntimeError, OSError):
                # Do not repeatedly fetch 300 MB on an unsupported driver.
                failed_probe.write_text('Driver/device probe unavailable', encoding='utf-8')
                raise
            failed_probe.unlink(missing_ok=True)
            receipt = {'schema': 1, 'source_commit': native.SD_CPP_COMMIT,
                       'ggml_commit': native.GGML_COMMIT,
                       'source_archives': [list(x) for x in native.media_source_archives('hip')],
                       'publisher_asset_sha256': asset[2], 'publisher_release': _RELEASE,
                       'platform': system, 'machine': native._machine(), 'backend': 'hip',
                       'native_probe': 'passed', 'devices': listing,
                       'files': {p.name: native._sha256(p) for p in stage.iterdir() if p.is_file()}}
            (stage / native.RECEIPT_NAME).write_text(json.dumps(receipt, indent=2), encoding='utf-8')
            native.validate_runtime_bundle(stage)
            stage.replace(root)
            return root / executable_name, device


def additional_runtime(*, cancel_event=None, progress_callback=None):
    """Only choose a verified optional accelerator. Return None for old route."""
    native = _native_runtime()
    # Optional accelerators need the full pinned native runtime interface.
    # An injected or older original runtime remains usable without them.
    if not callable(getattr(native, '_check_cancelled', None)):
        return None
    native._check_cancelled(cancel_event)
    if os.getenv('SMARTAI_GGUF_MEDIA_DIR') or os.getenv('SMARTAI_MEDIA_NATIVE_CONSERVATIVE') == '1':
        return None
    # A SYCL bundle must have the exact source receipt, real GPU and a locally
    # characterized profile. Never guess that a display adapter alone is enough.
    sycl_dir = os.getenv('SMARTAI_MEDIA_SYCL_DIR')
    if sycl_dir:
        try:
            native._check_cancelled(cancel_event)
            executable, receipt = native.validate_runtime_bundle(Path(sycl_dir))
            if receipt.get('backend') != 'sycl':
                raise RuntimeError('Expected native SYCL media bundle')
            device, _ = _device(executable, 'sycl', cancel_event)
            return executable, device
        except native.GGUFMediaCancelled:
            raise
        except (RuntimeError, OSError, ValueError):
            return None
    if not _amd_compatible() or 'hip' in _UNAVAILABLE:
        return None
    try:
        return _rocm_runtime(cancel_event, progress_callback)
    except native.GGUFMediaCancelled:
        raise
    except (RuntimeError, OSError, ValueError, zipfile.BadZipFile):
        _UNAVAILABLE.add('hip')
        return None


def select_runtime(*, cancel_event=None, progress_callback=None, original=None):
    """Return (executable, alternative_selected), preserving explicit overrides."""
    native = _native_runtime()
    alternative = additional_runtime(cancel_event=cancel_event, progress_callback=progress_callback)
    if alternative:
        executable, device = alternative
        native._ACCELERATOR_BY_EXECUTABLE[str(Path(executable).absolute())] = device
        return executable, True
    original = original or native.ensure_sd_cpp_runtime
    return original(cancel_event=cancel_event, progress_callback=progress_callback), False


def original_command(command, executable):
    """Replace only the executable/device routing, never generation settings."""
    native = _native_runtime()
    command = list(command)
    command[0] = executable
    if '--backend' in command:
        index = command.index('--backend')
        del command[index:index+2]
    command.extend(native.native_backend_arguments(executable))
    return command


_DEVICE_LISTINGS = {}
_ARC_TILED_VAE = ('--conv-direct','auto,vae=on','--vae-tiling',
                  '--vae-tile-size','640','--vae-tile-overlap','0.4')


def _vulkaninfo_text():
    """Use the platform Vulkan query, if installed; absence is not a failure."""
    if platform.system() == 'Windows':
        candidate = Path(os.environ.get('SystemRoot', r'C:\Windows')) / 'System32' / 'vulkaninfo.exe'
        executable = str(candidate) if candidate.is_file() else None
    else:
        executable = shutil.which('vulkaninfo')
    if not executable:
        return ''
    try:
        result = subprocess.run([executable], text=True, encoding='utf-8',
                                errors='replace', capture_output=True, timeout=8,
                                **({'creationflags': getattr(subprocess, 'CREATE_NO_WINDOW', 0)}
                                   if os.name == 'nt' else {}))
        return result.stdout if result.returncode == 0 else ''
    except (OSError, subprocess.SubprocessError):
        return ''


def _full_frame_vae_capable(listing, backend, description):
    """Require both the selected runtime's BF16 and the exact GPU's binding cap."""
    index = int(backend.lower().removeprefix('vulkan'))
    runtime_row = re.search(r'^ggml_vulkan:\s*' + str(index) + r'\s*=\s*'
                            + re.escape(description.strip()) + r'[^\r\n]*',
                            listing, re.M | re.I)
    if not runtime_row or not re.search(r'\bbf16:\s*1\b', runtime_row.group(0)):
        return False
    # Vulkan's ordinal can differ from ggml's filtered device ordinal. Match
    # the exact name and reject ambiguous identical devices rather than guess.
    report = _vulkaninfo_text()
    blocks = re.split(r'^GPU\d+:\s*$', report, flags=re.M)[1:]
    matching = []
    for block in blocks:
        name = re.search(r'^\s*deviceName\s*=\s*([^\r\n]+)', block, re.M)
        if name and name.group(1).strip().casefold() == description.strip().casefold():
            matching.append(block)
    if len(matching) != 1:
        return False
    block = matching[0]
    cap = re.search(r'^\s*maxStorageBufferRange\s*=\s*(0x[0-9a-fA-F]+|[0-9]+)\b', block, re.M)
    return bool(cap and int(cap.group(1), 0) >= 2**32 - 4
                and re.search(r'^\s*shaderBFloat16Type\s*=\s*true\b', block, re.M)
                and re.search(r'^\s*shaderBFloat16CooperativeMatrix\s*=\s*true\b', block, re.M))


def identity_scale_capable(executable):
    """The exact multiply-by-one elision is safe for any patched Vulkan route."""
    native = _native_runtime()
    if (platform.system() not in {"Windows", "Linux"}
            or os.getenv("SMARTAI_MEDIA_NATIVE_CONSERVATIVE") == "1"
            or os.getenv("SMARTAI_GGUF_MEDIA_DIR")):
        return False
    try:
        receipt = json.loads((Path(executable).parent / native.RECEIPT_NAME).read_text(encoding="utf-8"))
        backend = native.native_backend_arguments(executable)
        return (receipt.get("backend") == "vulkan"
                and receipt.get("identity_scale") == "identity-scale-v1"
                and len(backend) == 2 and bool(re.fullmatch(r"vulkan\d+", backend[1], re.I)))
    except (OSError, RuntimeError, ValueError, TypeError):
        return False


def xe_unmasked_attention_capable(executable, *, cancel_event=None):
    """Enable only a patched Vulkan bundle on the actual selected compatible Xe2 GPU."""
    native = _native_runtime()
    if (platform.system() not in {"Windows", "Linux"}
            or os.getenv("SMARTAI_MEDIA_NATIVE_CONSERVATIVE") == "1"
            or os.getenv("SMARTAI_GGUF_MEDIA_DIR")):
        return False
    try:
        receipt = json.loads((Path(executable).parent / native.RECEIPT_NAME).read_text(encoding="utf-8"))
        if receipt.get("backend") != "vulkan" or receipt.get("xe_unmasked_attention") != "xe-neutral-mask-v1":
            return False
        backend = native.native_backend_arguments(executable)
        if len(backend) != 2 or not re.fullmatch(r"vulkan\d+", backend[1], re.I):
            return False
        key = str(Path(executable).absolute())
        if key not in _DEVICE_LISTINGS:
            _DEVICE_LISTINGS[key] = native.run_gguf_media_command(
                [executable, "--list-devices"], cancel_event=cancel_event,
                label="Native Xe attention capability probe", timeout=20)
        listing = _DEVICE_LISTINGS[key]
        rows = [line.partition("\t")[2].strip() for line in listing.splitlines()
                if line.partition("\t")[0].strip().casefold() == backend[1].casefold()]
        if len(rows) != 1 or not re.search(r"Intel", rows[0], re.I):
            return False
        description = rows[0]
        index = int(backend[1].lower().removeprefix("vulkan"))
        row = re.search(r"^ggml_vulkan:\s*" + str(index) + r"\s*=\s*"
                        + re.escape(description) + r"[^\r\n]*", listing, re.M | re.I)
        if not row or not all(re.search(p, row.group(0)) for p in (
                r"\bfp16:\s*1\b", r"\bwarp size:\s*32\b",
                r"matrix cores:\s*KHR_coopmat")):
            return False
        shared = re.search(r"\bshared memory:\s*(\d+)\b", row.group(0))
        if not shared or int(shared.group(1)) < 49152:
            return False
        matches = []
        for block in re.split(r"^GPU\d+:\s*$", _vulkaninfo_text(), flags=re.M)[1:]:
            name = re.search(r"^\s*deviceName\s*=\s*([^\r\n]+)", block, re.M)
            if name and name.group(1).strip().casefold() == description.casefold():
                matches.append(block)
        if len(matches) != 1:
            return False
        # GGML's Xe2 architecture classification uses Intel's SIMD16 minimum.
        # Require the same actual features as the existing Xe attention kernel.
        block = matches[0]
        native._check_cancelled(cancel_event)
        return all(re.search(pattern, block, re.M | re.I) for pattern in (
            r"^\s*vendorID\s*=\s*(?:0x8086|32902)\b",
            r"^\s*minSubgroupSize\s*=\s*16\b",
            r"^\s*cooperativeMatrix\s*=\s*true\b",
            r"^\s*workgroupMemoryExplicitLayout\s*=\s*true\b",
            r"^\s*workgroupMemoryExplicitLayout16BitAccess\s*=\s*true\b"))
    except native.GGUFMediaCancelled:
        raise
    except (RuntimeError, OSError, ValueError, TypeError):
        return False


def xe_quant_tile_capable(executable, *, cancel_event=None):
    """Only the checked, integrated Xe2 Vulkan route can opt into wide quant tiles."""
    native = _native_runtime()
    try:
        receipt = json.loads((Path(executable).parent / native.RECEIPT_NAME).read_text(encoding="utf-8"))
        if receipt.get("xe_quant_tile") != "xe2-quant-wide-v1":
            return False
        if not xe_unmasked_attention_capable(executable, cancel_event=cancel_event):
            return False
        backend = native.native_backend_arguments(executable)
        index = int(backend[1].lower().removeprefix("vulkan"))
        listing = _DEVICE_LISTINGS.get(str(Path(executable).absolute()), "")
        return bool(re.search(r"^ggml_vulkan:\s*" + str(index) + r"\s*=.*\buma:\s*1\b", listing, re.M | re.I))
    except native.GGUFMediaCancelled:
        raise
    except (RuntimeError, OSError, ValueError, TypeError, IndexError):
        return False


def image_tuning_fallback_arguments(tuning, architecture, width, height):
    """If the measured full-frame profile fails, first retry the tiled GPU path."""
    if (tuning == ['--flash-attn','on'] and architecture == 'qwen_image_2_1'
            and (int(width), int(height)) == (1024, 1024)):
        return [*tuning, *_ARC_TILED_VAE]
    return []


def image_tuning_arguments(executable, architecture, width, height, *, cancel_event=None):
    """Avoid measured Lunar Lake Vulkan attention and VAE workspace cliffs.

    The publisher's small automatic attention probe can select ordinary
    attention despite the severe high-token-count cost. Restrict the override
    to the tested architecture and comparable Arc 130V/140V (Lunar Lake) GPUs;
    other devices/families keep their existing native auto-tuning.

    Qwen 2.1's Wan VAE can exceed the Arc iGPU's Vulkan storage-buffer
    binding range at large resolutions. Spatially tiled decode avoids
    that CPU spill without constraining model/VRAM size or changing the
    diffusion schedule. The overlap keeps tile seams negligible. Keep
    full-frame decode for small/very narrow images. For the exact measured
    1024-square case, native BF16 plus a verified four-GiB binding range
    allows faster full-frame decode. Unknown capabilities or larger images
    keep tiling, and failed full decode retries tiles before the original.
    """
    native = _native_runtime()
    if (architecture != 'qwen_image_2_1' or int(width) * int(height) < 1024**2
            or platform.system() not in {'Windows','Linux'}
            or os.getenv('SMARTAI_MEDIA_NATIVE_CONSERVATIVE') == '1'
            or os.getenv('SMARTAI_GGUF_MEDIA_DIR')):
        return []
    backend = native.native_backend_arguments(executable)
    if len(backend) != 2 or not re.fullmatch(r'vulkan\d+', backend[1], re.I):
        return []
    key = str(Path(executable).absolute())
    try:
        if key not in _DEVICE_LISTINGS:
            _DEVICE_LISTINGS[key] = native.run_gguf_media_command(
                [executable,'--list-devices'], cancel_event=cancel_event,
                label='Native image GPU profile probe', timeout=20)
        for line in _DEVICE_LISTINGS[key].splitlines():
            name, _, description = line.partition('\t')
            if name.strip().lower() == backend[1].lower() and re.search(r'Intel',description,re.I) and re.search(
                    r'\b(?:130V|140V|Lunar Lake|LNL)\b',description,re.I):
                args = ['--flash-attn','on']
                if min(int(width), int(height)) >= 640:
                    if ((int(width), int(height)) == (1024,1024)
                            and _full_frame_vae_capable(_DEVICE_LISTINGS[key], backend[1], description)):
                        native._check_cancelled(cancel_event)
                        return args
                    args += _ARC_TILED_VAE
                return args
    except native.GGUFMediaCancelled:
        raise
    except (RuntimeError, OSError):
        pass
    return []
