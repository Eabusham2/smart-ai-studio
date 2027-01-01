"""Build a relocatable portable + first-launch setup package on its native OS."""
from __future__ import annotations
import argparse
import hashlib
import json
import lzma
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

# GitHub rejects release files of 2 GiB or more.
RELEASE_FILE_LIMIT = 2 * 1024**3

# One file per library: wheels can't hold symlinks, so each versioned alias
# would be stored as another full copy.
NATIVE_WHEEL_FLAGS = ('-DGGML_NATIVE=OFF -DGGML_BACKEND_DL=OFF '
                      '-DCMAKE_PLATFORM_NO_VERSIONED_SONAME=ON')

BUILD_RECORD = '.smartai-build.json'
_USER_PATHS = {
    'data', 'SmartAI_Data', 'preloaded_models', 'models', 'cache', 'caches',
    '.cache', '.env', '.git', '__pycache__', '.pytest_cache',
}


def release_identity():
    """Identify rolling releases by their actual build, not the reused tag."""
    commit = os.environ.get('GITHUB_SHA', '').strip()
    if not commit:
        commit = subprocess.check_output(
            ['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    if not re.fullmatch(r'[0-9a-fA-F]{40}', commit):
        raise RuntimeError('A full source commit is required for release identity')
    ref = os.environ.get('GITHUB_REF', '')
    name = os.environ.get('GITHUB_REF_NAME', '') or ref.removeprefix('refs/tags/')
    is_tag = os.environ.get('GITHUB_REF_TYPE') == 'tag' or ref.startswith('refs/tags/')
    return {'schema': 1, 'repository': 'Eabusham2/smart-ai-studio',
            'commit': commit.lower(), 'tag': name if is_tag and name.startswith('v') else 'latest'}


def release_tag(identity):
    """The versioned tag this build is published under; branch builds use the project version."""
    from build_app import _project_version
    return identity['tag'] if identity['tag'].startswith('v') else 'v' + _project_version()


def write_build_record(code, app, target, package_kind, identity):
    """Stamp the exact package flavor while keeping user paths out of ownership."""
    code, app = Path(code), Path(app)
    if package_kind not in {'portable', 'setup'}:
        raise ValueError('Unknown package kind')
    managed = {p.name for p in code.iterdir() if p.name not in _USER_PATHS}
    managed.add(BUILD_RECORD)
    installed = {p.name for p in app.iterdir() if p.name not in _USER_PATHS}
    if code == app:
        installed.add(BUILD_RECORD)
    record = dict(identity, target=target, package_kind=package_kind,
                  managed_paths=sorted(managed), install_managed_paths=sorted(installed))
    (code / BUILD_RECORD).write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    return record


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def target_name():
    machine=platform.machine().lower()
    arch='arm64' if machine in ('arm64','aarch64') else 'x86_64' if machine in ('amd64','x86_64') else machine
    return {'Darwin':'macOS','Windows':'Windows','Linux':'Linux'}[platform.system()]+'-'+arch


def extract_python(archive, destination):
    """Extract a checksum-pinned runtime without version-dependent tar filters.

    Validate every member and link before writing. Never extract through a
    symlink, apply archive ownership, or require Windows symlink privileges.
    """
    root = Path(destination).resolve()
    with tarfile.open(archive, 'r:gz') as tar:
        members = tar.getmembers()
        if sum(m.size for m in members) > 2 * 1024**3:
            raise RuntimeError('Python archive exceeds extraction limit')
        entries = {}
        links = {}
        for member in members:
            name = PurePosixPath(member.name)
            if (name.is_absolute() or '..' in name.parts or '\\' in member.name
                    or ':' in member.name or not name.parts or name.parts[0] != 'python'):
                raise RuntimeError('Unsafe Python archive path')
            key = str(name)
            if key in entries:
                raise RuntimeError('Duplicate Python archive path')
            if not (member.isfile() or member.isdir() or member.issym() or member.islnk()):
                raise RuntimeError('Unsupported Python archive entry')
            target = root.joinpath(*name.parts)
            if not target.resolve().is_relative_to(root / 'python'):
                raise RuntimeError('Python archive path escapes runtime')
            entries[key] = member
            if member.issym() or member.islnk():
                link = PurePosixPath(member.linkname)
                parent = target.parent if member.issym() else root
                resolved = (parent / str(link)).resolve()
                if (link.is_absolute() or '\\' in member.linkname or ':' in member.linkname
                        or not resolved.is_relative_to(root / 'python')):
                    raise RuntimeError('Python archive link escapes runtime')
                links[key] = resolved
        # Reject writes through even an internal alias; real runtime archives
        # place aliases after their actual files instead of writing under them.
        for name in entries:
            if any(str(parent) in links for parent in PurePosixPath(name).parents):
                raise RuntimeError('Python archive member has a link parent')
        for member in members:
            if member.issym() or member.islnk():
                continue
            target = root.joinpath(*PurePosixPath(member.name).parts)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as source, target.open('xb') as output:
                    shutil.copyfileobj(source, output, 1024 * 1024)
                target.chmod(member.mode & 0o777)
        # Resolve aliases in dependency order; never follow a missing external
        # target or cyclic link. Windows packages need no administrator rights.
        pending = dict(links)
        while pending:
            progress = False
            for name, resolved in list(pending.items()):
                if not resolved.exists():
                    continue
                target = root.joinpath(*PurePosixPath(name).parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                if os.name == 'nt':
                    if resolved.is_dir():
                        shutil.copytree(resolved, target)
                    else:
                        shutil.copy2(resolved, target)
                elif entries[name].islnk():
                    os.link(resolved, target)
                else:
                    target.symlink_to(os.path.relpath(resolved, target.parent), target_is_directory=resolved.is_dir())
                del pending[name]
                progress = True
            if not progress:
                raise RuntimeError('Python archive has missing or cyclic link targets')


def fetch_runtime(target, destination):
    record=json.loads((ROOT/'packaging/python-runtimes.json').read_text(encoding='utf-8'))['assets'][target]
    dest=Path(destination);dest.mkdir(parents=True,exist_ok=True)
    archive=dest/'python.tar.gz'
    with urllib.request.urlopen(urllib.request.Request(record['url'],headers={'User-Agent':'SmartAI-release-builder'}),timeout=120) as response, archive.open('wb') as out:
        shutil.copyfileobj(response,out,8*1024*1024)
    if archive.stat().st_size!=record['size'] or sha(archive)!=record['sha256']:
        raise RuntimeError('Python runtime checksum or size mismatch')
    extract_python(archive,dest);archive.unlink()
    return dest/'python'


def archive_tree(source, destination, kind='zip'):
    source=Path(source);destination=Path(destination)
    if kind=='zip':
        with zipfile.ZipFile(destination,'w',zipfile.ZIP_DEFLATED,compresslevel=9,allowZip64=True) as z:
            for p in sorted(source.rglob('*')):
                if p.is_file():z.write(p,source.name+'/'+str(p.relative_to(source)))
    else:
        with tarfile.open(destination,'w:gz',compresslevel=4) as t:
            t.add(source,arcname=source.name,recursive=True)


def relocate_macos_app(source, destination):
    """Materialize internal aliases before signing, retaining updater-compatible ZIPs."""
    source, destination = Path(source), Path(destination)
    for path in source.rglob('*'):
        if path.is_symlink() and not path.resolve(strict=True).is_relative_to(source.resolve()):
            raise RuntimeError('Mac bundle link escapes the packaged app: ' + str(path))
    shutil.copytree(source, destination, symlinks=False)
    shutil.rmtree(source)


def archive_macos_app(app, destination, *, setup_home=None):
    """Seal the finished app and prove its ZIP survives extraction and launch."""
    app, destination = Path(app), Path(destination)
    # Ad-hoc signing seals the bundle; it does not claim Developer ID notarization.
    subprocess.run(['/usr/bin/xattr', '-cr', str(app)], check=True)
    subprocess.run(['/usr/bin/codesign', '--force', '--sign', '-', '--timestamp=none',
                    str(app)], check=True)
    archive_tree(app, destination)
    with tempfile.TemporaryDirectory(prefix='verify Mac archive ', dir=destination.parent) as folder:
        subprocess.run(['/usr/bin/ditto', '-x', '-k', str(destination), folder], check=True)
        extracted = Path(folder) / app.name
        verify = ['/usr/bin/codesign', '--verify', '--deep', '--strict', '--verbose=2', str(extracted)]
        subprocess.run(verify, check=True)
        smoke_app(extracted / 'Contents/Resources/app', setup_home=setup_home,
                  smoke_data_dir=Path(folder) / 'launch preferences')
        # Imports and startup must not modify the signed application resources.
        subprocess.run(verify, check=True)


def portable_dependency_lock(frozen, native_version):
    """Do not retain the CI worker's local wheel URL in a shipped setup lock."""
    rows = []
    for line in frozen.splitlines():
        if re.match(r'^llama[-_]cpp[-_]python\s*@', line, flags=re.I):
            line = 'llama-cpp-python==' + native_version
        rows.append(line)
    return '\n'.join(rows) + '\n'


def smoke_app(code, *, setup_home=None, smoke_data_dir=None, launch=1):
    """Launch the packaged interpreter with no host Python/user site fallback."""
    from bootstrap_runtime import macos_native_launcher, python_path
    code = Path(code)
    env = dict(os.environ, PYTHONNOUSERSITE='1', HF_HUB_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1', RUN_REAL_WEIGHTS_EVAL='0')
    env.pop('PYTHONHOME', None)
    env.pop('PYTHONPATH', None)
    if setup_home is not None:
        env['SMARTAI_SETUP_HOME'] = str(setup_home)
    if smoke_data_dir is not None:
        env['SMARTAI_SMOKE_DATA_DIR'] = str(Path(smoke_data_dir).resolve())
    env['SMARTAI_SMOKE_LAUNCH'] = str(launch)
    native = macos_native_launcher(code.resolve()) if launch == 1 else None
    command = ([str(native), '--smoke-test'] if native is not None else
               [str(python_path(code / 'runtime/python')),
                str(code / 'bootstrap_runtime.py'), '--smoke-test'])
    subprocess.run(command, env=env, check=True)


def smoke_recurrent_depth(code):
    """Import the relocated Pro adapter and start all bundled workers, model-free."""
    from bootstrap_runtime import python_path
    code = Path(code).resolve()
    env = dict(os.environ, PYTHONNOUSERSITE='1', HF_HUB_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1', RUN_REAL_WEIGHTS_EVAL='0')
    env.pop('PYTHONHOME', None)
    env.pop('PYTHONPATH', None)
    script = '''
from pathlib import Path
import platform
import subprocess
from core.recurrent_depth_native import _CODE
from tools.native_depth.build_worker import validate_worker
from tools.native_depth.build_media_worker import validate_worker as validate_media_worker
assert _CODE == Path.cwd(), 'Pro adapter did not import from the relocated package'
for kind in ('gguf', 'prism', 'bitnet', 'strata'):
    device = 'metal' if platform.system() == 'Darwin' and kind != 'bitnet' else 'cpu'
    binary = validate_worker(_CODE / 'runtime/native/recurrent-depth' / kind / device, kind, device)
    probe = subprocess.run([str(binary), '--version'], cwd=binary.parent,
                           capture_output=True, text=True, timeout=30)
    if probe.returncode:
        raise RuntimeError(kind + ' worker failed after relocation: ' + (probe.stdout + probe.stderr)[-1600:])
validate_media_worker(_CODE / 'runtime/native/recurrent-media')
print('RECURRENT_DEPTH_SMOKE passed; four language workers and media worker started without model weights')
'''
    subprocess.run([str(python_path(code / 'runtime/python')), '-c', script],
                   cwd=code, env=env, check=True, timeout=150)


def smoke_bonsai_runtime(code, cache_dir):
    """Verify each native OS can install and start the pinned MTP executable.

    Only the small publisher runtime is downloaded; --help exits before loading
    weights. The temporary CI cache is outside the package and never ships.
    """
    from bootstrap_runtime import python_path
    code = Path(code).resolve()
    env = dict(os.environ, PYTHONNOUSERSITE='1', SMARTAI_DATA_DIR=str(cache_dir),
               SMARTAI_BONSAI_NATIVE_VARIANT='cpu', HF_HUB_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1', RUN_REAL_WEIGHTS_EVAL='0')
    for key in ('PYTHONHOME', 'PYTHONPATH', 'SMARTAI_BONSAI_SERVER'):
        env.pop(key, None)
    script = '''
from pathlib import Path
import subprocess
from core.bonsai_native_runtime import ensure_bonsai_server, RELEASE
from core.engines.bonsai25_engine import Bonsai25ReasoningBackend, PUBLISHER_CONTRACT
from core.speculative_runtime import SpeculativePlan
server = ensure_bonsai_server()
backend = Bonsai25ReasoningBackend('no-model-weights.gguf', server_path=server,
                                  n_ctx=4096, n_gpu_layers=0, max_draft_tokens=2,
                                  mmproj_path='no-projector-weights.gguf')
backend._plan = SpeculativePlan('mtp', 'mtp', '0'*64, None, 2,
                                runtime_contract=PUBLISHER_CONTRACT)
result = subprocess.run(backend._build_command(8711) + ['--help'],
                        env=backend._runtime_env(), capture_output=True,
                        text=True, timeout=30)
help_text = result.stdout + result.stderr
required = ('--spec-type', 'draft-mtp', '--spec-draft-n-max',
            '--spec-draft-n-min', '--spec-draft-p-min', '--jinja', '--mmproj')
if result.returncode or not all(flag in help_text for flag in required):
    raise RuntimeError('Pinned Bonsai MTP runtime did not start: ' + help_text[-2000:])
assert ensure_bonsai_server() == server, 'Verified runtime cache could not be reopened'
print('BONSAI_NATIVE_SMOKE', RELEASE, 'passed; no model weights loaded')
'''
    subprocess.run([str(python_path(code / 'runtime/python')), '-c', script],
                   cwd=code, env=env, check=True, timeout=300)


def smoke_bonsai_image_runtime(code, cache_dir):
    """Test private image setup using the relocated Mac app's actual Python."""
    from bootstrap_runtime import python_path
    code = Path(code).resolve()
    env = dict(os.environ, PYTHONNOUSERSITE='1', SMARTAI_DATA_DIR=str(Path(cache_dir).resolve()),
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', RUN_REAL_WEIGHTS_EVAL='0')
    for key in ('PYTHONHOME', 'PYTHONPATH'):
        env.pop(key, None)
    script = '''
from importlib.metadata import version
from core.bonsai_image_runtime import ensure_bonsai_image_runtime
before = version('mlx')
assert before == '0.32.0', 'Unexpected chat MLX runtime'
runtime = ensure_bonsai_image_runtime(force_probe=True)
assert version('mlx') == before, 'Private image setup changed the chat MLX runtime'
assert ensure_bonsai_image_runtime() == runtime, 'The private image runtime could not be reused'
print('BONSAI_IMAGE_NATIVE_SMOKE passed; publisher imports and 2-bit Metal, no model weights')
'''
    subprocess.run([str(python_path(code / 'runtime/python')), '-c', script],
                   cwd=code, env=env, check=True, timeout=1800)


def smoke_restored_media_runtimes(code, cache_dir, *, apple_silicon=False):
    """Exercise packaged native code and tiny operators, without model weights."""
    from bootstrap_runtime import python_path
    code = Path(code).resolve()
    env = dict(os.environ, PYTHONNOUSERSITE='1', SMARTAI_DATA_DIR=str(Path(cache_dir).resolve()),
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', RUN_REAL_WEIGHTS_EVAL='0')
    for key in ('PYTHONHOME', 'PYTHONPATH', 'SMARTAI_GGUF_MEDIA_DIR'):
        env.pop(key, None)
    python = str(python_path(code / 'runtime/python'))
    subprocess.run([python, '-m', 'core.gguf_image_runtime', '--prepare', '--probe'],
                   cwd=code, env=env, check=True, timeout=240)
    if apple_silicon:
        script = '''
from importlib.metadata import version
from core.mlx_video_runtime import ensure_mlx_video_runtime
before = version('mlx')
for backend in ('ltx_mlx', 'minimax_mlx'):
    runtime = ensure_mlx_video_runtime(backend, force_probe=True)
    assert ensure_mlx_video_runtime(backend) == runtime
    assert version('mlx') == before, 'Video runtime setup changed the main chat environment'
print('RESTORED_MLX_VIDEO_SMOKE passed; native code only, no pretrained model weights')
'''
        subprocess.run([python, '-c', script], cwd=code, env=env, check=True, timeout=1800)


def trim_python(base):
    """Drop debug symbols and the extra interpreter copies a link-free tree holds."""
    base = Path(base)
    for path in list(base.rglob('*.pdb')):
        path.unlink()
    interpreter = base / 'bin/python3'
    if interpreter.is_file():
        real = interpreter.resolve()
        if real != interpreter.absolute():
            interpreter.unlink()
            real.rename(interpreter)
        for name in ('bin/python', 'bin/python3.11', 'lib/libpython3.11.so'):
            (base / name).unlink(missing_ok=True)


def trim_site_packages(runtime):
    """Drop files only used to test these libraries or compile extensions against them."""
    sites = [path for path in Path(runtime).rglob('site-packages') if path.is_dir()]
    for site in sites:
        for package in ('mpmath', 'networkx', 'numpy', 'pandas', 'pyarrow', 'scipy', 'sympy'):
            for path in sorted((site / package).rglob('tests')):
                if path.is_dir():
                    shutil.rmtree(path)
        if (site / 'torch/include').is_dir():
            shutil.rmtree(site / 'torch/include')
        for pattern in ('*.lib', '*.a'):
            for path in (site / 'torch/lib').glob(pattern):
                path.unlink()


def single_file(path):
    """Every download is one ordinary file. Outgrowing GitHub's limit fails the build."""
    path = Path(path)
    if path.stat().st_size >= RELEASE_FILE_LIMIT:
        raise RuntimeError(f'{path.name} is {path.stat().st_size} bytes; release files must stay below 2 GiB')
    return path


def slim_native_wheel(directory, *, stored=False):
    """Keep one copy of each library in a llama-cpp-python wheel.

    The upstream build installs every library twice: in llama_cpp/lib, which the
    package loads, and again beside its headers in lib/ or lib64/, bin/ and include/.
    ``stored`` leaves compression to the stronger archive around the wheel.
    """
    wheels = list(Path(directory).glob('llama_cpp_python-*.whl'))
    if len(wheels) != 1:
        raise RuntimeError('Expected one native wheel in ' + str(directory))
    wheel = wheels[0]

    def used(name):
        return name.split('/')[0] not in {'lib', 'lib64', 'bin', 'include'}

    slim = wheel.with_suffix('.slim')
    with zipfile.ZipFile(wheel) as source:
        kept = {PurePosixPath(name).name for name in source.namelist() if name.startswith('llama_cpp/lib/')}
        for item in source.infolist():
            name = PurePosixPath(item.filename).name
            if (not used(item.filename) and re.fullmatch(r'(lib)?(llama|mtmd|ggml(-[a-z0-9]+)*)\.(so|dll)', name)
                    and name not in kept):
                raise RuntimeError(name + ' is missing from llama_cpp/lib')
        method = zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED
        with zipfile.ZipFile(slim, 'w', method, compresslevel=None if stored else 9) as output:
            for item in source.infolist():
                if item.is_dir() or not used(item.filename):
                    continue
                data = source.read(item)
                if item.filename.endswith('.dist-info/RECORD'):
                    data = ''.join(line for line in data.decode().splitlines(keepends=True) if used(line)).encode()
                entry = zipfile.ZipInfo(item.filename, (1980, 1, 1, 0, 0, 0))
                entry.external_attr = item.external_attr
                output.writestr(entry, data, method, None if stored else 9)
    slim.replace(wheel)
    return wheel


def link_cuda_addon(code, target, row, identity):
    """Point a package whose add-on is unchanged at this release's copy of it."""
    import cuda_addon
    record = cuda_addon.read_record(code)
    if record is None or {key: record[key] for key in row} != row:
        raise ValueError('The package does not match its NVIDIA add-on')
    record['url'] = cuda_addon.release_url(release_tag(identity), target)
    (Path(code) / cuda_addon.RECORD).write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')


def build_cuda_addon(code, target, output, work, identity):
    """Move every CUDA component out of the app and into the add-on it downloads.

    The installed result is then rebuilt through the same code users run and
    verified file by file, so a release can't name an add-on it can't install.
    """
    import cuda_addon
    from accelerator_runtime import _verified_cuda_library_dir
    staging, downloads = work / 'nvidia', work / 'nvidia-downloads'
    downloads.mkdir()
    for name in cuda_addon.COMPONENTS:
        destination = staging / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(code / name), str(destination))
    libraries = staging / 'runtime/cuda'
    probe = libraries / ('bin/cudart64_12.dll' if target.startswith('Windows') else 'lib64/libcudart.so.12')
    toolkit = sha(probe)
    shutil.rmtree(libraries)
    cuda_addon.add_libraries(target, staging, downloads)
    if sha(probe) != toolkit:
        raise RuntimeError('cuda_addon.LIBRARIES does not match the CUDA toolkit that built these workers')
    provided = sorted(name for library in cuda_addon.LIBRARIES[target] for name in library['members'].values())
    (libraries / 'manifest.json').write_text(json.dumps({
        'schema': 1, 'files': {name: sha(libraries / name) for name in provided},
        'license': 'https://docs.nvidia.com/cuda/eula/index.html'}, indent=2) + '\n', encoding='utf-8')
    verify_cuda_package(staging)
    archive = output / cuda_addon.archive_name(target)
    files = sorted(path for path in staging.rglob('*') if path.is_file())
    fetched = {libraries / name for name in provided}
    # A fixed order and no timestamps: unchanged components keep the same hash,
    # so installed copies are reused across app updates.
    filters = [{'id': lzma.FILTER_LZMA2, 'preset': 6, 'dict_size': 64 * 1024**2}]
    with lzma.open(archive, 'wb', format=lzma.FORMAT_XZ, filters=filters) as stream, \
            tarfile.open(fileobj=stream, mode='w|', format=tarfile.PAX_FORMAT) as tar:
        for path in files:
            if path in fetched:
                continue
            entry = tarfile.TarInfo(path.relative_to(staging).as_posix())
            entry.size = path.stat().st_size
            entry.mode = 0o755 if path.stat().st_mode & 0o100 else 0o644
            with path.open('rb') as source:
                tar.addfile(entry, source)
    single_file(archive)
    record = {'schema': 1, 'target': target, 'name': archive.name,
              'url': cuda_addon.release_url(release_tag(identity), target),
              'size': archive.stat().st_size, 'sha256': sha(archive),
              'unpacked': sum(path.stat().st_size for path in files)}
    (code / cuda_addon.RECORD).write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    shutil.rmtree(staging)
    home = work / 'nvidia setup home'
    previous = os.environ.get('SMARTAI_SETUP_HOME')
    os.environ['SMARTAI_SETUP_HOME'] = str(home)
    try:
        # The wheels were verified above; reuse them instead of downloading twice.
        ready = Path(str(cuda_addon.location(code)) + '.download')
        ready.parent.mkdir(parents=True)
        shutil.move(str(downloads), str(ready))
        installed = cuda_addon.install(code, archive=archive)
        verify_cuda_package(installed)
        if _verified_cuda_library_dir(str(code)).parents[2] != installed:
            raise RuntimeError('The packaged app does not find its installed NVIDIA add-on')
    finally:
        if previous is None:
            os.environ.pop('SMARTAI_SETUP_HOME')
        else:
            os.environ['SMARTAI_SETUP_HOME'] = previous
        shutil.rmtree(home, ignore_errors=True)
        _verified_cuda_library_dir.cache_clear()
    print('NVIDIA_ADDON_VERIFIED', target, record['size'], record['sha256'], flush=True)
    return archive


def record_native_wheel(directory, *, cuda=False):
    directory = Path(directory)
    wheels = list(directory.glob('llama_cpp_python-*.whl'))
    if len(wheels) != 1:
        raise RuntimeError('Expected one verified native wheel in ' + str(directory))
    with zipfile.ZipFile(wheels[0]) as wheel:
        if wheel.testzip():
            raise RuntimeError('Native wheel failed ZIP integrity')
        if cuda and not any('ggml-cuda' in name.lower() and ('.so' in name or name.endswith('.dll'))
                            for name in wheel.namelist()):
            raise RuntimeError('CUDA GGUF wheel does not contain a CUDA backend')
    (directory / 'manifest.json').write_text(json.dumps({'files': [
        {'name': wheels[0].name, 'sha256': sha(wheels[0]), 'size': wheels[0].stat().st_size}
    ]}, indent=2) + '\n', encoding='utf-8')
    return wheels[0]


def build_cuda_wheelhouses(target, output):
    """Build the CPU fallback and matching CUDA distribution in a separate CI job."""
    from bootstrap_runtime import python_path
    if target != target_name() or target.startswith('macOS'):
        raise RuntimeError('CUDA wheels require the matching native Windows/Linux target')
    output = Path(output).resolve()
    cpu, cuda = output / 'wheelhouse', output / 'wheelhouse-cuda'
    cpu.mkdir(parents=True)
    cuda.mkdir()
    with tempfile.TemporaryDirectory(prefix='wheel-', dir=os.getenv('RUNNER_TEMP') or None) as work:
        runtime = fetch_runtime(target, Path(work))
        python = str(python_path(runtime))
        subprocess.run([python, '-m', 'pip', 'download', '--no-cache-dir', '--no-deps',
                        '--only-binary=:all:', '--extra-index-url',
                        'https://abetlen.github.io/llama-cpp-python/whl/cpu',
                        '--dest', str(cpu), 'llama-cpp-python>=0.3.0'], check=True)
        slim_native_wheel(cpu)
        version = record_native_wheel(cpu).name.split('-')[1]
        if not re.fullmatch(r'[0-9]+(?:\.[0-9]+)+', version):
            raise RuntimeError('Unexpected CPU wheel version: ' + version)
        env = dict(os.environ, CMAKE_ARGS='-DGGML_CUDA=ON ' + NATIVE_WHEEL_FLAGS)
        subprocess.run([python, '-m', 'pip', 'wheel', '--no-cache-dir', '--no-deps',
                        '--no-binary=llama-cpp-python', '--wheel-dir', str(cuda),
                        'llama-cpp-python==' + version], env=env, check=True)
        slim_native_wheel(cuda, stored=True)
        if record_native_wheel(cuda, cuda=True).name.split('-')[1] != version:
            raise RuntimeError('CUDA wheel does not match CPU version')
    print('CUDA_WHEELHOUSES_VERIFIED', target, version, flush=True)


def stage_prebuilt_wheelhouse(source, destination, *, cuda=False):
    from bootstrap_runtime import verified_native_wheel
    source, destination = Path(source), Path(destination)
    wheel = verified_native_wheel(source)
    if wheel is None or {p.name for p in source.iterdir()} != {wheel.name, 'manifest.json'}:
        raise RuntimeError('Missing or unexpected prebuilt native wheelhouse files')
    if any(p.is_symlink() or not p.is_file() for p in source.iterdir()):
        raise RuntimeError('Unsafe prebuilt wheelhouse entry')
    if cuda:
        with zipfile.ZipFile(wheel) as archive:
            if not any('ggml-cuda' in name.lower() and ('.so' in name or name.endswith('.dll'))
                       for name in archive.namelist()):
                raise RuntimeError('Prebuilt wheel lacks CUDA backend')
    shutil.copytree(source, destination)
    copied = verified_native_wheel(destination)
    return copied.name.split('-')[1]


def package_gguf_media_runtime(code, target, build):
    from tools.build_gguf_media_runtime import build_gguf_media_runtime, validate_runtime_bundle

    non_macos = not target.startswith('macOS')

    def compile_media(work_dir):
        build_gguf_media_runtime(code / 'runtime/gguf-media',
                                backend='cpu' if non_macos else 'metal',
                                work_dir=work_dir)
        if non_macos and os.getenv('SMARTAI_REQUIRE_GPU_BUILD') == '1':
            build_gguf_media_runtime(code / 'runtime/gguf-media-gpu', backend='vulkan',
                                    work_dir=work_dir)
        if non_macos and os.getenv('SMARTAI_REQUIRE_CUDA_BUILD') == '1':
            destination = code / 'runtime/gguf-media-cuda'
            prebuilt = os.getenv('SMARTAI_PREBUILT_CUDA_MEDIA_DIR')
            if prebuilt:
                source = Path(prebuilt)
                if not source.is_dir() or source.is_symlink():
                    raise RuntimeError('Prebuilt media artifact must be a real directory')
                _, receipt = validate_runtime_bundle(source)
                if receipt.get('backend') != 'cuda' or receipt.get('native_probe') != 'compiled':
                    raise RuntimeError('Prebuilt native media bundle is not compiled CUDA')
                shutil.copytree(source, destination)
                executable, _ = validate_runtime_bundle(destination)
                if not target.startswith('Windows'):
                    executable.chmod(0o755)  # Actions artifact extraction drops executable modes.
            elif os.getenv('SMARTAI_REQUIRE_PREBUILT_CUDA') == '1':
                raise RuntimeError('Required prebuilt CUDA media artifact missing')
            else:
                build_gguf_media_runtime(destination, backend='cuda', work_dir=work_dir)

    if target.startswith('Windows'):
        # MSVC/NMake manifest linking has a legacy path limit. ggml Vulkan's
        # nested shader generator adds ~180 characters to the build root.
        # Use a short, private scratch tree outside the deep package path;
        # share the verified source between CPU and Vulkan and clean it up.
        with tempfile.TemporaryDirectory(prefix='sd-', dir=os.getenv('RUNNER_TEMP') or None) as work:
            compile_media(Path(work).absolute())
    else:
        compile_media(build / 'gguf-media-build')


def verify_cuda_package(code):
    """Validate compiled CUDA artifacts after relocation, without a GPU/model."""
    from accelerator_runtime import _verified_cuda_library_dir
    from bootstrap_runtime import verified_native_wheel
    from core.gguf_image_runtime import validate_runtime_bundle
    from tools.native_depth.build_worker import validate_worker
    from tools.native_depth.build_media_worker import validate_worker as validate_media_worker
    if _verified_cuda_library_dir(str(Path(code).resolve())) is None:
        raise RuntimeError("CUDA runtime redistributables are missing")
    wheel = verified_native_wheel(code / "wheelhouse-cuda")
    if wheel is None:
        raise RuntimeError("CUDA GGUF wheel is missing")
    with zipfile.ZipFile(wheel) as archive:
        if not any("ggml-cuda" in name.lower() and (".so" in name or name.endswith(".dll"))
                   for name in archive.namelist()):
            raise RuntimeError("CUDA GGUF wheel does not contain a CUDA backend")
    for kind in ("gguf", "prism", "strata"):
        validate_worker(code / "runtime/native/recurrent-depth" / kind / "cuda", kind, "cuda")
    for variant in (code / "runtime/gguf-media-cuda", code / "runtime/native/recurrent-media-cuda"):
        _, receipt = validate_runtime_bundle(variant)
        if receipt.get("backend") != "cuda" or receipt.get("native_probe") != "compiled":
            raise RuntimeError("CUDA native media artifact has an incorrect backend receipt")
    validate_media_worker(code / "runtime/native/recurrent-media-cuda", probe=False)
    print("CUDA_PACKAGE_COMPILED_AND_HASH_VERIFIED (runtime GPU probe on user hardware)", flush=True)


def package(target, output, *, prepare_only=False):
    from bootstrap_runtime import pip_install, fingerprint, python_path
    from tools.bundled_native import embed_native_runtime
    from tools.bundled_recurrent_depth import embed_recurrent_depth
    from tools.bundled_recurrent_media import embed_recurrent_media
    import build_app
    if target!=target_name():raise RuntimeError('Packages must be built on their matching native OS/architecture')
    identity = release_identity()
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    build=output.parent/('package-work-'+target)
    if build.exists():shutil.rmtree(build)
    build.mkdir()
    base=fetch_runtime(target,build/'base')
    if not target.startswith('macOS'):
        trim_python(base)
    # All packages contain the verified private Python runtime.
    os.environ['SMARTAI_EMBEDDED_RUNTIME']=str(base)
    os.environ['SMARTAI_PACKAGE_ASSEMBLY_ONLY']='1'
    os.environ['SMARTAI_MODEL_BUNDLE_RELEASE']='1'
    if target.startswith('macOS'):
        build_app.create_macos_bundle(str(build),'SmartAI')
        app=build/'SmartAI.app';code=app/'Contents/Resources/app'
    elif target.startswith('Windows'):
        build_app.create_windows_bundle(str(build),'SmartAI')
        app=build/'SmartAI-Windows';code=app
    else:
        build_app.create_linux_bundle(str(build),'SmartAI')
        app=build/'SmartAI-Linux';code=app/'SmartAI.AppDir/usr/bin'
    bundled_native = embed_native_runtime(code, target)
    embed_recurrent_depth(code, target)
    embed_recurrent_media(code, target)
    if not target.startswith("macOS") and os.getenv("SMARTAI_REQUIRE_GPU_BUILD") == "1":
        embed_recurrent_media(code, target, gpu=True)
    if not target.startswith("macOS") and os.getenv("SMARTAI_REQUIRE_CUDA_BUILD") == "1":
        from tools.bundle_cuda_runtime import bundle_cuda_runtime
        bundle_cuda_runtime(code)
        embed_recurrent_media(code, target, cuda=True)
    # A matching native build avoids new-OS-only publisher binaries and keeps
    # compilers off users' machines. The same files ship in portable and Setup.
    # Always retain the original portable CPU bundle on Windows/Linux.
    # Release CI provisions a modern Vulkan SDK; a requested GPU build must
    # succeed instead of silently shipping only CPU. Mac uses native Metal.
    non_macos = not target.startswith('macOS')
    package_gguf_media_runtime(code, target, build)
    runtime=code/'runtime/python'
    prebuilt_wheels = os.getenv('SMARTAI_PREBUILT_CUDA_WHEELS_DIR') if non_macos and os.getenv('SMARTAI_REQUIRE_CUDA_BUILD') == '1' else None
    if non_macos and os.getenv('SMARTAI_REQUIRE_CUDA_BUILD') == '1':
        if prebuilt_wheels:
            cpu_version = stage_prebuilt_wheelhouse(Path(prebuilt_wheels) / 'wheelhouse', code / 'wheelhouse')
        elif os.getenv('SMARTAI_REQUIRE_PREBUILT_CUDA') == '1':
            raise RuntimeError('Required prebuilt CUDA wheels missing')
    # Every declared app dependency is installed; no models or inference.
    if target.startswith('macOS'):
        wheelhouse = code / 'wheelhouse'
        wheelhouse.mkdir()
        env = dict(os.environ)
        env['CMAKE_ARGS'] = '-DGGML_METAL=on -DGGML_NATIVE=OFF'
        subprocess.run([str(python_path(runtime)), '-m', 'pip', 'wheel', '--no-cache-dir',
                        '--no-deps', '--no-binary=llama-cpp-python',
                        '--wheel-dir', str(wheelhouse), 'llama-cpp-python>=0.3.0'],
                       env=env, check=True)
        wheels = list(wheelhouse.glob('llama_cpp_python-*.whl'))
        if len(wheels) != 1:
            raise RuntimeError('Expected one locally built Metal wheel')
        with zipfile.ZipFile(wheels[0]) as wheel:
            bad = wheel.testzip()
            if bad:
                raise RuntimeError('Locally built Metal wheel failed integrity: ' + bad)
        (wheelhouse / 'manifest.json').write_text(json.dumps({
            'files': [{'name': wheels[0].name, 'sha256': sha(wheels[0]), 'size': wheels[0].stat().st_size}]
        }, indent=2) + '\n', encoding='utf-8')
    pip_install(runtime, code)
    lock=subprocess.check_output([str(python_path(runtime)),'-m','pip','freeze'],text=True)
    native_version=subprocess.check_output([
        str(python_path(runtime)), '-c',
        'from importlib.metadata import version; print(version("llama-cpp-python"))'
    ], text=True).strip()
    if non_macos and os.getenv('SMARTAI_REQUIRE_GPU_BUILD') == '1':
        # Separate installable distributions avoid loading a Vulkan-linked
        # DLL on a machine that has no Vulkan driver. Both use the exact same
        # llama-cpp-python version as the existing CPU runtime.
        variants = [(code/'wheelhouse', None), (code/'wheelhouse-gpu', 'vulkan')]
        if os.getenv('SMARTAI_REQUIRE_CUDA_BUILD') == '1':
            if prebuilt_wheels:
                cuda_version = stage_prebuilt_wheelhouse(Path(prebuilt_wheels) / 'wheelhouse-cuda',
                                                        code / 'wheelhouse-cuda', cuda=True)
                if native_version != cpu_version or cuda_version != cpu_version:
                    raise RuntimeError('Prebuilt CPU/CUDA wheel versions do not match installed runtime')
                variants = [(code/'wheelhouse-gpu', 'vulkan')]
            else:
                variants.append((code/'wheelhouse-cuda', 'cuda'))
        for directory, gpu in variants:
            directory.mkdir()
            if gpu:
                env = dict(os.environ, CMAKE_ARGS='-DGGML_' + gpu.upper() + '=ON ' + NATIVE_WHEEL_FLAGS)
                cmd = [str(python_path(runtime)), '-m', 'pip', 'wheel', '--no-cache-dir',
                       '--no-deps', '--no-binary=llama-cpp-python', '--wheel-dir', str(directory),
                       'llama-cpp-python==' + native_version]
            else:
                env = dict(os.environ)
                cmd = [str(python_path(runtime)), '-m', 'pip', 'download', '--no-cache-dir',
                       '--no-deps', '--only-binary=:all:', '--extra-index-url',
                       'https://abetlen.github.io/llama-cpp-python/whl/cpu',
                       '--dest', str(directory), 'llama-cpp-python==' + native_version]
            subprocess.run(cmd, env=env, check=True)
            slim_native_wheel(directory, stored=gpu == 'cuda')
            record_native_wheel(directory, cuda=gpu == 'cuda')
    lock=portable_dependency_lock(lock, native_version)
    (code/'requirements.lock.txt').write_text(lock,encoding='utf-8')
    (code/'runtime/python/.smartai-deps-ready').write_text(fingerprint(code)+'\n',encoding='utf-8')
    # Prove the installed interpreter survives relocation and an empty user home.
    relocated=build/'relocated with spaces'/app.name
    relocated.parent.mkdir()
    if target.startswith('macOS'):
        relocate_macos_app(app, relocated)
    else:
        shutil.move(str(app),str(relocated))
    app=relocated
    code=app/'Contents/Resources/app' if target.startswith('macOS') else app/'SmartAI.AppDir/usr/bin' if target.startswith('Linux') else app
    if target.startswith('macOS'):
        (code / '.smartai-full-install-commit').write_text(identity['commit'] + '\n', encoding='utf-8')
    cuda_compiled = non_macos and os.getenv("SMARTAI_REQUIRE_CUDA_BUILD") == "1"
    files = [build_cuda_addon(code, target, output, build, identity)] if cuda_compiled else []
    trim_site_packages(code / 'runtime/python')
    write_build_record(code, app, target, 'portable', identity)
    portable_smoke_data = build / 'portable launch preferences'
    smoke_app(code, smoke_data_dir=portable_smoke_data)
    smoke_app(code, smoke_data_dir=portable_smoke_data, launch=2)
    smoke_recurrent_depth(code)
    smoke_bonsai_runtime(code, build / 'bonsai-runtime-smoke')
    if target.startswith('macOS'):
        smoke_bonsai_image_runtime(code, build / 'bonsai-image-runtime-smoke')
    smoke_restored_media_runtimes(code, build / 'restored-media-runtime-smoke',
                                 apple_silicon=target.startswith('macOS'))
    if prepare_only:return app
    portable=output/f'SmartAI-{target}-portable.zip'
    if target.startswith('macOS'):
        archive_macos_app(app, portable)
    else:
        archive_tree(app,portable)
    files.append(single_file(portable))
    # Setup is the same app and pinned Python, with packages installed on demand
    # into a user-owned directory, never into /Applications or system Python.
    shutil.rmtree(code/'runtime/python');shutil.copytree(base,code/'runtime/python',symlinks=False)
    write_build_record(code, app, target, 'setup', identity)
    # The private Setup environment is intentionally empty: exercise its real
    # first-launch installation before certifying the non-portable format.
    setup_home=build/'clean setup home with spaces'
    if setup_home.exists():
        raise RuntimeError('Setup smoke directory is not initially empty')
    try:
        setup_smoke_data = build / 'setup launch preferences'
        smoke_app(code, setup_home=setup_home, smoke_data_dir=setup_smoke_data)
        markers = list(setup_home.glob('runtimes/*/.smartai-deps-ready'))
        if len(markers) != 1 or markers[0].read_text(encoding='utf-8').strip() != fingerprint(code):
            raise RuntimeError('Setup did not initialize its isolated private runtime')
        first_marker = markers[0].stat().st_mtime_ns
        # A second launch must reuse the complete private environment.
        smoke_app(code, setup_home=setup_home, smoke_data_dir=setup_smoke_data, launch=2)
        if markers[0].stat().st_mtime_ns != first_marker:
            raise RuntimeError('Second Setup launch unexpectedly reinstalled dependencies')
        setup=output/f'SmartAI-{target}-Setup.zip'
        if target.startswith('macOS'):
            archive_macos_app(app, setup, setup_home=setup_home)
        else:
            archive_tree(app,setup)
    finally:
        if setup_home.exists():
            shutil.rmtree(setup_home)
    files.append(single_file(setup))
    receipt={'schema':1,'target':target,'commit':identity['commit'],
             'model_inference_run':False,'gui_smoke':'passed','setup_smoke':'passed',
             'relaunch_smoke':'passed',
             'macos_app_identity':'passed' if target.startswith('macOS') else 'not_applicable',
             'macos_archive_signature':'passed' if target.startswith('macOS') else 'not_applicable',
             'bonsai_native_smoke':'passed',
             'bonsai_image_runtime_smoke':'passed' if target.startswith('macOS') else 'not_applicable',
             'gguf_media_runtime_smoke':'passed',
             'mlx_video_runtime_smoke':'passed' if target.startswith('macOS') else 'not_applicable',
             'bundled_native_verified':'passed' if bundled_native else 'not_applicable',
             'recurrent_depth_workers_verified':'passed',
             'recurrent_media_worker_verified':'passed',
             'cuda_native_bundle': 'compiled_and_hash_verified' if cuda_compiled else 'not_applicable',
             'cuda_hardware_execution': 'not_tested',
             'files':[{'name':p.name,'size':p.stat().st_size,'sha256':sha(p)} for p in files]}
    (output/f'SmartAI-{target}.receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    print('PACKAGES_VERIFIED',target,len(files),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--target',default=target_name());parser.add_argument('--output',default='release-packages')
    parser.add_argument('--cuda-wheelhouses-only', action='store_true')
    opts=parser.parse_args()
    if opts.cuda_wheelhouses_only:
        build_cuda_wheelhouses(opts.target, opts.output)
    else:
        package(opts.target,opts.output)
