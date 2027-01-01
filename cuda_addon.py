"""NVIDIA components, downloaded once on computers that can use them.

Release packages carry no CUDA binaries, which keeps every download a single
ordinary file. Each package names one add-on archive from its own release, and
this module installs it next to the app's private runtimes. NVIDIA's libraries
come from NVIDIA's packages on PyPI. Every download is pinned by size and
SHA-256, and an interrupted one resumes. No model weights are involved.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
import time
import urllib.request
import zipfile

RECORD = 'cuda-addon.json'
COMPONENTS = ('wheelhouse-cuda', 'runtime/cuda', 'runtime/gguf-media-cuda',
              'runtime/native/recurrent-media-cuda',
              *(f'runtime/native/recurrent-depth/{kind}/cuda' for kind in ('gguf', 'prism', 'strata')))
_RELEASES = 'https://github.com/Eabusham2/smart-ai-studio/releases/download/'
_PYPI = 'https://files.pythonhosted.org/packages/'
_DIGEST = re.compile(r'[a-f0-9]{64}')

# The libraries of CUDA 12.8.1, the toolkit that compiles the add-on's workers.
LIBRARIES = {
    'Windows-x86_64': (
        {'name': 'nvidia_cublas_cu12-12.8.4.1-py3-none-win_amd64.whl', 'size': 567544208,
         'url': _PYPI + '70/61/7d7b3c70186fb651d0fbd35b01dbfc8e755f69fd58f817f3d0f642df20c3/',
         'sha256': '47e9b82132fa8d2b4944e708049229601448aaad7e6f296f630f2d1a32de35af',
         'members': {'nvidia/cublas/bin/cublas64_12.dll': 'bin/cublas64_12.dll',
                     'nvidia/cublas/bin/cublasLt64_12.dll': 'bin/cublasLt64_12.dll',
                     'nvidia_cublas_cu12-12.8.4.1.dist-info/License.txt': 'LICENSE.txt'}},
        {'name': 'nvidia_cuda_runtime_cu12-12.8.90-py3-none-win_amd64.whl', 'size': 944318,
         'url': _PYPI + '30/a5/a515b7600ad361ea14bfa13fb4d6687abf500adc270f19e89849c0590492/',
         'sha256': 'c0c6027f01505bfed6c3b21ec546f69c687689aad5f1a377554bc6ca4aa993a8',
         'members': {'nvidia/cuda_runtime/bin/cudart64_12.dll': 'bin/cudart64_12.dll'}},
    ),
    'Linux-x86_64': (
        {'name': 'nvidia_cublas_cu12-12.8.4.1-py3-none-manylinux_2_27_x86_64.whl', 'size': 594346921,
         'url': _PYPI + 'dc/61/e24b560ab2e2eaeb3c839129175fb330dfcfc29e5203196e5541a4c44682/',
         'sha256': '8ac4e771d5a348c551b2a426eda6193c19aa630236b418086020df5ba9667142',
         'members': {'nvidia/cublas/lib/libcublas.so.12': 'lib64/libcublas.so.12',
                     'nvidia/cublas/lib/libcublasLt.so.12': 'lib64/libcublasLt.so.12',
                     'nvidia_cublas_cu12-12.8.4.1.dist-info/License.txt': 'LICENSE.txt'}},
        {'name': 'nvidia_cuda_runtime_cu12-12.8.90-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl',
         'size': 954765,
         'url': _PYPI + '0d/9b/a997b638fcd068ad6e4d53b8551a7d30fe8b404d6f1804abf1df69838932/',
         'sha256': 'adade8dcbd0edf427b7204d480d6066d33902cab2a4707dcfc48a2d0fd44ab90',
         'members': {'nvidia/cuda_runtime/lib/libcudart.so.12': 'lib64/libcudart.so.12'}},
    ),
}


def archive_name(target):
    return f'SmartAI-{target}-NVIDIA.tar.xz'


def release_url(tag, target):
    return _RELEASES + tag + '/' + archive_name(target)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_record(root):
    """The add-on this package names, or None for a source checkout."""
    path = Path(root) / RECORD
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding='utf-8'))
    target = data.get('target')
    sizes = (data.get('size'), data.get('unpacked'))
    if (data.get('schema') != 1 or target not in LIBRARIES or data.get('name') != archive_name(target)
            or not str(data.get('url', '')).startswith(_RELEASES) or not data['url'].endswith('/' + data['name'])
            or not _DIGEST.fullmatch(str(data.get('sha256', '')))
            or any(type(size) is not int or size <= 0 for size in sizes)):
        raise RuntimeError('The NVIDIA add-on record in this package is invalid')
    return data


def location(root):
    """Folder that holds, or will hold, this app's CUDA components.

    A source checkout uses its own locally built ones. The add-on's folder only
    exists once it is complete, and its name changes only with its contents, so
    an app update that leaves the add-on alone downloads nothing again.
    """
    root = Path(root)
    record = read_record(root)
    if record is None:
        return root
    from bootstrap_runtime import private_root
    parts = [record['sha256'], *(library['sha256'] for library in LIBRARIES[record['target']])]
    return private_root() / 'accelerators' / ('cuda-' + hashlib.sha256('\n'.join(parts).encode()).hexdigest()[:20])


def _transfer(url, path, size, label):
    """Append what is missing to a partial file, or start again if that fails."""
    have = path.stat().st_size if path.is_file() else 0
    if have > size:
        path.unlink()
        have = 0
    if have == size:
        return
    headers = {'User-Agent': 'SmartAI-Studio', 'Accept-Encoding': 'identity'}
    if have:
        headers['Range'] = f'bytes={have}-'
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as response:
        if have and response.status != 206:
            have = 0
        reported = have
        with path.open('ab' if have else 'wb') as output:
            while block := response.read(1024 * 1024):
                have += len(block)
                if have > size:
                    raise RuntimeError(label + ' is larger than its verified size')
                output.write(block)
                if have - reported >= 100 * 1024 * 1024 or have == size:
                    reported = have
                    print(f'{label}: {have // 2**20} of {size // 2**20} MB', flush=True)
    if have != size:
        raise OSError(label + ' stopped early')


def fetch(url, name, size, digest, folder, *, attempts=3):
    """Download one pinned file, resuming after a dropped connection."""
    path = Path(folder) / name
    for attempt in range(attempts):
        try:
            _transfer(url, path, size, name)
            if sha256(path) == digest:
                return path
            path.unlink()
            error = RuntimeError('its SHA-256 does not match')
        except (OSError, RuntimeError, http.client.HTTPException) as exc:
            error = exc
        if attempt + 1 < attempts:
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f'{name} could not be downloaded: {error}')


def add_libraries(target, folder, downloads, *, attempts=3):
    """Put NVIDIA's pinned libraries and license into a component folder."""
    for library in LIBRARIES[target]:
        wheel = fetch(library['url'] + library['name'], library['name'], library['size'],
                      library['sha256'], downloads, attempts=attempts)
        with zipfile.ZipFile(wheel) as archive:
            for member, name in library['members'].items():
                destination = Path(folder) / 'runtime/cuda' / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as source, destination.open('xb') as output:
                    shutil.copyfileobj(source, output, 4 * 1024 * 1024)


def extract(archive, folder):
    """Unpack only regular files that belong to a known component."""
    folder = Path(folder)
    seen = set()
    with tarfile.open(archive, 'r|xz') as source:
        for member in source:
            name = member.name
            path = PurePosixPath(name)
            if (not member.isreg() or any(character in name for character in '\\:\x00') or path.is_absolute()
                    or '..' in path.parts or path.as_posix() != name or name.casefold() in seen
                    or not name.startswith(tuple(part + '/' for part in COMPONENTS))):
                raise RuntimeError('The NVIDIA add-on contains an unexpected path: ' + name)
            seen.add(name.casefold())
            destination = folder / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            with source.extractfile(member) as incoming, destination.open('xb') as output:
                shutil.copyfileobj(incoming, output, 4 * 1024 * 1024)
            if os.name != 'nt':
                destination.chmod(0o755 if member.mode & 0o100 else 0o644)


def _publish(staging, folder):
    """Rename into place; a virus scanner can briefly hold new files on Windows."""
    for attempt in range(10):
        try:
            staging.rename(folder)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(1)


def install(root, *, archive=None, attempts=3):
    """Return the folder with this app's CUDA components, downloading them once.

    ``archive`` uses an already verified local add-on, as the release build does.
    """
    record = read_record(root)
    folder = location(root)
    if record is None or folder.is_dir():
        return folder
    from bootstrap_runtime import setup_lock
    libraries = LIBRARIES[record['target']]
    with setup_lock(folder.with_name(folder.name + '.lock')):
        if folder.is_dir():
            return folder
        downloads = folder.with_name(folder.name + '.download')
        staging = folder.with_name(folder.name + '.installing')
        shutil.rmtree(staging, ignore_errors=True)
        downloads.mkdir(parents=True, exist_ok=True)
        present = sum(path.stat().st_size for path in downloads.iterdir())
        needed = record['size'] + sum(library['size'] for library in libraries) + record['unpacked'] - present
        if shutil.disk_usage(downloads).free < needed:
            raise RuntimeError(f'The NVIDIA components need {needed / 2**30:.1f} GB of free space')
        try:
            if archive is None:
                print('Downloading NVIDIA components for this computer. Model weights are not downloaded.', flush=True)
                archive = fetch(record['url'], record['name'], record['size'], record['sha256'],
                                downloads, attempts=attempts)
            elif sha256(archive) != record['sha256']:
                raise RuntimeError('The local NVIDIA add-on does not match this package')
            extract(archive, staging)
            add_libraries(record['target'], staging, downloads, attempts=attempts)
            _publish(staging, folder)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        shutil.rmtree(downloads, ignore_errors=True)
    return folder
