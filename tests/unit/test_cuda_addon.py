"""The NVIDIA add-on: built once, named by every package, installed on demand."""
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import subprocess
import tarfile
import threading
import zipfile

import pytest

import accelerator_runtime
import bootstrap_runtime as bootstrap
import cuda_addon
from tools import build_release_package as builder

TARGET = 'Linux-x86_64' if os.name != 'nt' else 'Windows-x86_64'
LIBRARY_NAMES = (('bin/cudart64_12.dll', 'bin/cublas64_12.dll', 'bin/cublasLt64_12.dll') if os.name == 'nt' else
                 ('lib64/libcudart.so.12', 'lib64/libcublas.so.12', 'lib64/libcublasLt.so.12'))
IDENTITY = {'tag': 'latest'}


@pytest.fixture
def server(monkeypatch):
    """A local stand-in for GitHub and PyPI that supports ranges and dropped connections."""
    files, requests, drop = {}, [], set()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            name = self.path.rsplit('/', 1)[-1]
            requests.append((name, self.headers.get('Range')))
            data = files.get(name)
            if data is None:
                return self.send_error(404)
            start = int(self.headers['Range'][6:-1]) if self.headers.get('Range') else 0
            self.send_response(206 if start else 200)
            self.send_header('Content-Length', str(len(data) - start))
            self.end_headers()
            if name in drop:
                drop.discard(name)
                self.wfile.write(data[start:start + 5])
                self.wfile.flush()
                self.connection.close()
            else:
                self.wfile.write(data[start:])

        def log_message(self, *_args):
            pass

    http = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{http.server_port}/'
    monkeypatch.setattr(cuda_addon, '_RELEASES', base)
    monkeypatch.setattr(cuda_addon.time, 'sleep', lambda _seconds: None)
    for name in ('http_proxy', 'HTTP_PROXY', 'all_proxy', 'ALL_PROXY'):
        monkeypatch.delenv(name, raising=False)
    wheel = io.BytesIO()
    with zipfile.ZipFile(wheel, 'w') as archive:
        for name in LIBRARY_NAMES:
            archive.writestr('nvidia/' + name, 'library ' + name)
        archive.writestr('License.txt', 'NVIDIA license')
    files['nvidia.whl'] = wheel.getvalue()
    monkeypatch.setitem(cuda_addon.LIBRARIES, TARGET, ({
        'name': 'nvidia.whl', 'url': base, 'size': len(files['nvidia.whl']),
        'sha256': hashlib.sha256(files['nvidia.whl']).hexdigest(),
        'members': {**{'nvidia/' + name: name for name in LIBRARY_NAMES}, 'License.txt': 'LICENSE.txt'}},))
    yield files, requests, drop
    http.shutdown()
    http.server_close()


@pytest.fixture
def release(tmp_path, monkeypatch, server):
    """A packaged app whose add-on was made by the real release builder."""
    files, requests, _ = server
    code, output = tmp_path / 'app', tmp_path / 'release'
    output.mkdir()
    for name in cuda_addon.COMPONENTS:
        (code / name).mkdir(parents=True)
        worker = code / name / 'worker'
        worker.write_text('component ' + name)
        worker.chmod(0o755)
    for name in LIBRARY_NAMES:
        (code / 'runtime/cuda' / name).parent.mkdir(exist_ok=True)
        (code / 'runtime/cuda' / name).write_text('library ' + name)
    (code / 'app_gui.py').write_text('app')
    (code / builder.BUILD_RECORD).write_text('{}')
    monkeypatch.setenv('SMARTAI_SETUP_HOME', str(tmp_path / 'home'))
    monkeypatch.setattr(builder, 'verify_cuda_package', lambda folder: accelerator_runtime._verified_cuda_library_dir(str(folder)))
    (tmp_path / 'work').mkdir()
    archive = builder.build_cuda_addon(code, TARGET, output, tmp_path / 'work', IDENTITY)
    files[archive.name] = archive.read_bytes()
    requests.clear()
    return code, archive


def test_build_moves_every_component_into_one_reproducible_addon(release, tmp_path):
    code, archive = release
    assert sorted(path.name for path in code.iterdir()) == sorted(
        ['app_gui.py', 'runtime', builder.BUILD_RECORD, cuda_addon.RECORD])
    assert not [path for path in code.rglob('*') if 'cuda' in path.name and path.name != cuda_addon.RECORD]
    with tarfile.open(archive) as tar:
        members = {member.name: member for member in tar}
    # NVIDIA's own libraries are never republished; only their checksums are.
    assert not [name for name in members if name.endswith(LIBRARY_NAMES)]
    assert 'runtime/cuda/manifest.json' in members and 'wheelhouse-cuda/worker' in members
    assert {member.mtime for member in members.values()} == {0}
    record = cuda_addon.read_record(code)
    assert record['sha256'] == builder.sha(archive) and record['size'] == archive.stat().st_size
    assert record['url'] == cuda_addon.release_url(builder.release_tag(IDENTITY), TARGET)
    assert not (tmp_path / 'home').exists()  # the build's own test install used a private folder


def test_install_downloads_once_and_the_app_finds_everything(release, server):
    code, archive = release
    _, requests, _ = server
    assert not cuda_addon.location(code).exists()
    with pytest.raises(RuntimeError, match='not installed'):
        accelerator_runtime._verified_cuda_library_dir(str(code))
    folder = cuda_addon.install(code)
    assert folder == cuda_addon.location(code)
    for name in cuda_addon.COMPONENTS[:1] + cuda_addon.COMPONENTS[2:]:
        assert (folder / name / 'worker').read_text() == 'component ' + name
        assert os.name == 'nt' or os.access(folder / name / 'worker', os.X_OK)
    assert accelerator_runtime._verified_cuda_library_dir(str(code)).parent == folder / 'runtime/cuda'
    assert sorted(path.name for path in folder.parent.iterdir()) == [folder.name, folder.name + '.lock']
    count = len(requests)
    assert cuda_addon.install(code) == folder and len(requests) == count == 2


def test_dropped_download_resumes_where_it_stopped(release, server):
    code, archive = release
    _, requests, drop = server
    drop.add(archive.name)
    assert cuda_addon.install(code).is_dir()
    assert requests[:2] == [(archive.name, None), (archive.name, 'bytes=5-')]


def test_wrong_bytes_are_never_installed(release, server):
    code, archive = release
    files, requests, _ = server
    files[archive.name] = bytes(len(files[archive.name]))
    with pytest.raises(RuntimeError, match='SHA-256 does not match'):
        cuda_addon.install(code)
    assert len(requests) == 3 and not cuda_addon.location(code).exists()
    assert not [path for path in cuda_addon.location(code).parent.iterdir() if path.name.endswith('.installing')]


def test_lack_of_space_is_reported_before_downloading(release, server, monkeypatch):
    code, _ = release
    monkeypatch.setattr(cuda_addon.shutil, 'disk_usage', lambda _path: type('Usage', (), {'free': 1})())
    with pytest.raises(RuntimeError, match='free space'):
        cuda_addon.install(code)
    assert not server[1]


@pytest.mark.parametrize('name,kind', [('../outside', tarfile.REGTYPE), ('/absolute', tarfile.REGTYPE),
                                       ('core/app.py', tarfile.REGTYPE), ('runtime/cuda/../../core/x', tarfile.REGTYPE),
                                       ('wheelhouse-cuda/link', tarfile.SYMTYPE), ('runtime/cuda/a:b', tarfile.REGTYPE)])
def test_unexpected_archive_members_are_refused(tmp_path, name, kind):
    archive = tmp_path / 'addon.tar.xz'
    with tarfile.open(archive, 'w:xz') as tar:
        member = tarfile.TarInfo(name)
        member.type, member.linkname = kind, 'target' if kind == tarfile.SYMTYPE else ''
        tar.addfile(member, io.BytesIO())
    with pytest.raises(RuntimeError, match='unexpected path'):
        cuda_addon.extract(archive, tmp_path / 'out')
    assert not (tmp_path / 'out').exists()


@pytest.mark.parametrize('change', [{'url': 'https://example.com/SmartAI.tar.xz'}, {'sha256': 'x'}, {'size': 0},
                                    {'target': 'macOS-arm64'}, {'name': 'other.tar.xz'}, {'schema': 2}])
def test_invalid_records_are_refused(release, change):
    code, _ = release
    path = code / cuda_addon.RECORD
    path.write_text(json.dumps({**json.loads(path.read_text()), **change}))
    with pytest.raises(RuntimeError, match='record in this package is invalid'):
        cuda_addon.location(code)


def test_source_checkout_keeps_its_own_components(tmp_path):
    assert cuda_addon.location(tmp_path) == cuda_addon.install(tmp_path) == tmp_path


def test_pinned_libraries_cover_what_the_loader_requires():
    for target, names in {'Windows-x86_64': ('bin/cudart64_12.dll', 'bin/cublas64_12.dll', 'bin/cublasLt64_12.dll'),
                          'Linux-x86_64': ('lib64/libcudart.so.12', 'lib64/libcublas.so.12', 'lib64/libcublasLt.so.12')}.items():
        libraries = cuda_addon.LIBRARIES[target]
        provided = {name for library in libraries for name in library['members'].values()}
        assert provided == {*names, 'LICENSE.txt'}
        assert all(library['url'].startswith('https://files.pythonhosted.org/') for library in libraries)


def native_wheel(path, entries):
    path.mkdir()
    wheel = path / 'llama_cpp_python-1.0-py3-none-any.whl'
    with zipfile.ZipFile(wheel, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
        archive.writestr('llama_cpp_python-1.0.dist-info/RECORD',
                         ''.join(name + ',sha256=x,1\n' for name in entries) + 'llama_cpp_python-1.0.dist-info/RECORD,,\n')
    return wheel


@pytest.mark.parametrize('stored', [True, False])
def test_native_wheel_keeps_one_copy_of_each_library(tmp_path, stored):
    library = b'cuda kernels' * 1000
    wheel = native_wheel(tmp_path / 'w', {
        'llama_cpp/__init__.py': b'', 'llama_cpp/lib/libggml-cuda.so': library, 'lib/libggml-cuda.so': library,
        'lib64/libllama-common.so': b'command line tools only', 'include/ggml.h': b'header',
        'llama_cpp_python.libs/libgomp.so.1': b'needed by the libraries'})
    assert builder.slim_native_wheel(tmp_path / 'w', stored=stored) == wheel
    with zipfile.ZipFile(wheel) as archive:
        assert archive.testzip() is None
        assert sorted(archive.namelist()) == ['llama_cpp/__init__.py', 'llama_cpp/lib/libggml-cuda.so',
                                              'llama_cpp_python-1.0.dist-info/RECORD', 'llama_cpp_python.libs/libgomp.so.1']
        assert archive.read('llama_cpp/lib/libggml-cuda.so') == library
        record = archive.read('llama_cpp_python-1.0.dist-info/RECORD').decode()
        assert sorted(line.split(',')[0] for line in record.splitlines()) == sorted(archive.namelist())
        assert {item.compress_type for item in archive.infolist()} == {zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED}
    assert [path.name for path in (tmp_path / 'w').iterdir()] == [wheel.name]


def test_native_wheel_is_kept_when_the_package_lacks_a_library(tmp_path):
    wheel = native_wheel(tmp_path / 'w', {'llama_cpp/__init__.py': b'', 'bin/ggml-cuda.dll': b'only here'})
    before = wheel.read_bytes()
    with pytest.raises(RuntimeError, match='missing from llama_cpp/lib'):
        builder.slim_native_wheel(tmp_path / 'w')
    assert wheel.read_bytes() == before


def test_trimming_keeps_everything_the_app_runs(tmp_path):
    kept = ['bin/python3', 'lib/libpython3.11.so.1.0', 'lib/python3.11/site-packages/torch/lib/libtorch_cpu.so',
            'lib/python3.11/site-packages/torch/testing/__init__.py', 'lib/python3.11/site-packages/numpy/testing/__init__.py',
            'lib/python3.11/site-packages/other/tests/needed.py']
    dropped = ['python311.pdb', 'lib/libpython3.11.so', 'bin/python', 'lib/python3.11/site-packages/torch/lib/fbgemm.lib',
               'lib/python3.11/site-packages/torch/include/torch/torch.h',
               'lib/python3.11/site-packages/pandas/tests/frame/test_x.py',
               'lib/python3.11/site-packages/scipy/stats/tests/test_x.py']
    for name in kept[1:] + dropped:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(name)
    (tmp_path / 'bin/python3.11').write_text('interpreter')
    if os.name == 'nt':
        (tmp_path / 'bin/python3').write_text('interpreter')
    else:
        (tmp_path / 'bin/python3').symlink_to('python3.11')
    builder.trim_python(tmp_path)
    builder.trim_site_packages(tmp_path)
    assert sorted(path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob('*') if path.is_file()) == sorted(kept)
    assert not (tmp_path / 'bin/python3').is_symlink() and (tmp_path / 'bin/python3').read_text() == 'interpreter'


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """Record the setup commands a computer with a working NVIDIA driver would run."""
    root, runtime, commands = tmp_path / 'root', tmp_path / 'runtime', []
    runtime.mkdir()
    for folder in ('wheelhouse', 'wheelhouse-gpu'):
        native_wheel_folder(root / folder, folder)
    (root / 'requirements.lock.txt').write_text('numpy==2.0\ntorch==2.16.0+cpu\ntorch-extras==1.0\n')
    monkeypatch.setattr(bootstrap, '_run', lambda command, **_kw: commands.append([str(part) for part in command])
                        or subprocess.CompletedProcess(command, 0))
    monkeypatch.setattr(accelerator_runtime, 'cuda_driver_available', lambda: True)
    monkeypatch.setattr(accelerator_runtime, 'display_vendors', lambda: {'nvidia'})
    monkeypatch.setattr(accelerator_runtime, 'cuda_runtime_env', lambda _root, env=None: dict(env or os.environ))
    return root, runtime, commands


def native_wheel_folder(path, label):
    path.mkdir(parents=True)
    wheel = path / f'llama_cpp_python-1.0+{label.replace("-", ".")}-py3-none-any.whl'
    wheel.write_text(label)
    (path / 'manifest.json').write_text(json.dumps({'files': [
        {'name': wheel.name, 'sha256': builder.sha(wheel), 'size': wheel.stat().st_size}]}))


def test_failed_addon_download_starts_on_vulkan_and_finishes_later(setup, monkeypatch):
    root, runtime, commands = setup
    addon = root.parent / 'addon'
    native_wheel_folder(addon / 'wheelhouse-cuda', 'cuda')

    def offline(_root, **_kw):
        raise OSError('no connection')
    monkeypatch.setattr(cuda_addon, 'install', offline)
    bootstrap.install_native_wheel(Path('python'), runtime, root)
    assert (runtime / '.smartai-native-backend').read_text() == 'vulkan\n'
    assert (runtime / bootstrap.CUDA_PENDING).is_file()
    (runtime / '.smartai-deps-ready').write_text('ready')
    bootstrap.retry_cuda(runtime, root)
    assert (runtime / '.smartai-deps-ready').read_text() == 'ready'

    monkeypatch.setattr(cuda_addon, 'install', lambda _root, **_kw: addon)
    monkeypatch.setattr(bootstrap, 'fingerprint', lambda _root: 'current')
    commands.clear()
    bootstrap.retry_cuda(runtime, root)
    assert (runtime / '.smartai-native-backend').read_text() == 'cuda\n'
    assert not (runtime / bootstrap.CUDA_PENDING).exists()
    assert (runtime / '.smartai-deps-ready').read_text() == 'current\n'
    assert 'wheelhouse-cuda' in commands[0][-1]
    commands.clear()
    bootstrap.retry_cuda(runtime, root)
    assert not commands


def test_computers_without_nvidia_never_download_the_addon(setup, monkeypatch):
    root, runtime, _ = setup
    monkeypatch.setattr(accelerator_runtime, 'cuda_driver_available', lambda: False)
    monkeypatch.setattr(cuda_addon, 'install', lambda *_a, **_k: pytest.fail('must not download'))
    (runtime / bootstrap.CUDA_PENDING).touch()
    bootstrap.install_native_wheel(Path('python'), runtime, root)
    assert not (runtime / bootstrap.CUDA_PENDING).exists()


@pytest.mark.parametrize('system', ['Linux', 'Windows'])
def test_linux_setup_starts_from_the_cpu_torch_build(setup, monkeypatch, system):
    import mlx_setup
    root, runtime, commands = setup
    monkeypatch.setattr(bootstrap.platform, 'system', lambda: system)
    monkeypatch.setattr(bootstrap, 'fingerprint', lambda _root: 'current')
    monkeypatch.setattr(bootstrap, 'install_native_wheel', lambda *_a, **_k: None)
    monkeypatch.setattr(bootstrap, 'verify_runtime', lambda *_a: None)
    monkeypatch.setattr(accelerator_runtime, 'torch_install_channel', lambda: 'default')
    monkeypatch.setattr(mlx_setup, 'install', lambda *_a: None)
    bootstrap.pip_install(runtime, root)
    torch = [index for index, command in enumerate(commands) if 'torch==2.16.0+cpu' in command]
    locked = next(index for index, command in enumerate(commands) if '-r' in command)
    if system == 'Windows':
        assert not torch
    else:
        assert torch and torch[0] < locked
        assert 'https://download.pytorch.org/whl/cpu' in commands[torch[0]] and '--no-deps' in commands[torch[0]]


@pytest.mark.parametrize('driver,channel', [('580.65', 'cu132'), ('595.71.05', 'cu132'), ('579.99', 'cu126'), ('536.23', 'cu126')])
@pytest.mark.parametrize('system', ['Windows', 'Linux'])
def test_torch_channel_follows_the_driver(monkeypatch, driver, channel, system):
    monkeypatch.delenv('SMARTAI_TORCH_CHANNEL', raising=False)
    monkeypatch.setattr(accelerator_runtime, 'display_vendors', lambda: {'nvidia'})
    monkeypatch.setattr(accelerator_runtime, 'nvidia_hint', lambda: True)
    monkeypatch.setattr(accelerator_runtime.subprocess, 'run',
                        lambda command, **_kw: subprocess.CompletedProcess(command, 0, driver + '\n', ''))
    assert accelerator_runtime.torch_install_channel(system=system, machine='x86_64') == channel
