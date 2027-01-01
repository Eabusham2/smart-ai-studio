"""Release entry point: bundled Python, offline portable launch, private setup.

The release builder validates this same entry point. No model weights are loaded
or downloaded during dependency installation or the --smoke-test command.
"""
from __future__ import annotations
import sys

if sys.platform == 'darwin':
    # Also protect direct bootstrap launches before importing bundled modules.
    sys.dont_write_bytecode = True

import contextlib
import hashlib
import json
import os
from pathlib import Path
import platform
import plistlib
import shutil
import subprocess
from accelerator_runtime import gui_child_options

TORCH_WHEELS = 'https://download.pytorch.org/whl/'
CUDA_PENDING = '.smartai-cuda-pending'


def _run(*args, **kwargs):
    return subprocess.run(*args, **gui_child_options(kwargs))


def _check_output(*args, **kwargs):
    return subprocess.check_output(*args, **gui_child_options(kwargs, redirect=False))


def _call(*args, **kwargs):
    return subprocess.call(*args, **gui_child_options(kwargs))


def requirements_file(root):
    locked = root / 'requirements.lock.txt'
    return locked if locked.is_file() else root / 'requirements.txt'


def fingerprint(root):
    req = requirements_file(root)
    payload = req.read_bytes()
    accelerator = root / 'accelerator_runtime.py'
    if accelerator.is_file():
        from accelerator_runtime import torch_install_channel, display_vendors
        payload += accelerator.read_bytes()
        payload += torch_install_channel().encode()
        payload += ','.join(sorted(display_vendors())).encode()
    mlx_setup = root / 'mlx_setup.py'
    if platform.system() in {'Linux', 'Windows'} and mlx_setup.is_file():
        payload += mlx_setup.read_bytes()
        mlx_compat = root / 'mlx_import_compat.py'
        if mlx_compat.is_file():
            payload += mlx_compat.read_bytes()
        payload += os.environ.get('SMARTAI_MLX_BACKEND', 'auto').encode('utf-8')
    return hashlib.sha256(payload).hexdigest()


def python_path(runtime):
    return runtime / ('python.exe' if os.name == 'nt' else 'bin/python3')


def ready(runtime, root):
    try:
        return (runtime / '.smartai-deps-ready').read_text(encoding='utf-8').strip() == fingerprint(root)
    except (OSError, ValueError):
        return False


def verified_native_wheel(wheelhouse):
    manifest = wheelhouse / 'manifest.json'
    if not manifest.is_file():
        return None
    rows = json.loads(manifest.read_text(encoding='utf-8')).get('files', [])
    if len(rows) != 1:
        raise RuntimeError('Invalid bundled native wheel manifest')
    row = rows[0]
    name = row['name']
    if Path(name).name != name or not name.startswith('llama_cpp_python-') or not name.endswith('.whl'):
        raise RuntimeError('Invalid bundled native wheel path')
    wheel = wheelhouse / name
    with wheel.open('rb') as handle:
        digest = hashlib.sha256()
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    if wheel.stat().st_size != row['size'] or digest.hexdigest() != row['sha256']:
        raise RuntimeError('Bundled native wheel checksum mismatch')
    return wheel


def torch_requirement(root):
    """The Torch line of the tested lock, or of the plain requirements."""
    lines = requirements_file(root).read_text(encoding='utf-8').splitlines()
    return next(line.strip() for line in lines if line.lower().startswith(('torch=', 'torch>')))


def cuda_components(runtime, root, *, attempts=3):
    """Folder with the NVIDIA components, or None when this computer cannot use them.

    A failed download never blocks the app: it starts on Vulkan or the CPU, and
    the marker makes the next launch try again.
    """
    from accelerator_runtime import cuda_driver_available
    pending = runtime / CUDA_PENDING
    if not cuda_driver_available():
        pending.unlink(missing_ok=True)
        return None
    import cuda_addon
    try:
        folder = cuda_addon.install(root, attempts=attempts)
    except Exception as exc:
        pending.touch()
        print(f'NVIDIA components are not available yet and will be tried again: {exc}', flush=True)
        return None
    pending.unlink(missing_ok=True)
    return folder


def install_native_wheel(python, runtime, root, *, attempts=3):
    """Prefer the CUDA text runtime, then Vulkan, and keep the CPU one otherwise."""
    from accelerator_runtime import cuda_runtime_env, display_vendors
    wheel = verified_native_wheel(root / 'wheelhouse')
    gpu_wheel = verified_native_wheel(root / 'wheelhouse-gpu')
    cuda = cuda_components(runtime, root, attempts=attempts)
    cuda_wheel = verified_native_wheel(cuda / 'wheelhouse-cuda') if cuda is not None else None
    candidates = []
    if cuda_wheel is not None:
        candidates.append(('cuda', cuda_wheel))
    if gpu_wheel is not None and display_vendors():
        candidates.append(('vulkan', gpu_wheel))
    marker = runtime / '.smartai-native-backend'
    marker.unlink(missing_ok=True)
    if candidates and wheel is None:
        raise RuntimeError('GPU wheel requires a verified CPU fallback wheel')
    install = [str(python), '-m', 'pip', 'install', '--no-cache-dir', '--no-deps', '--force-reinstall']
    for backend, candidate in candidates:
        try:
            env = cuda_runtime_env(root) if backend == 'cuda' else dict(os.environ)
            _run([*install, str(candidate)], check=True, env=env)
            probe = 'import llama_cpp; assert llama_cpp.llama_supports_gpu_offload()'
            if backend == 'cuda':
                probe += '; llama_cpp.llama_backend_init(); assert b"CUDA" in llama_cpp.llama_print_system_info()'
            _run([str(python), '-c', probe], check=True, env=env)
            marker.write_text(backend + '\n', encoding='utf-8')
            break
        except subprocess.CalledProcessError:
            print(f'{backend} native text runtime unavailable; trying the next verified wheel.', flush=True)
            _run([*install, str(wheel)], check=True)


def verify_runtime(python, runtime, root):
    """Load the tensor and text runtimes together, replacing a conflicting CUDA wheel."""
    combined_probe = [str(python), '-c', 'import tkinter,sqlite3,torch,transformers,llama_cpp; tkinter.Tcl()']
    try:
        _run(combined_probe, check=True, env=native_launch_env(root, runtime))
    except subprocess.CalledProcessError:
        marker = runtime / '.smartai-native-backend'
        if not marker.is_file() or marker.read_text(encoding='utf-8').strip() != 'cuda':
            raise
        # A CUDA wheel can initialize by itself but conflict with another
        # vendor library loaded by Torch in the same process. Keep the
        # working neural runtime and fall back to the next native GGUF wheel.
        print('CUDA GGUF wheel conflicts with the installed tensor runtime; trying the verified fallback.', flush=True)
        marker.unlink()
        wheel = verified_native_wheel(root / 'wheelhouse')
        gpu_wheel = verified_native_wheel(root / 'wheelhouse-gpu')
        install = [str(python), '-m', 'pip', 'install', '--no-cache-dir', '--no-deps', '--force-reinstall']
        for fallback in (gpu_wheel, wheel):
            if fallback is None:
                continue
            try:
                _run([*install, str(fallback)], check=True)
                _run(combined_probe, check=True)
                if fallback == gpu_wheel:
                    marker.write_text('vulkan\n', encoding='utf-8')
                break
            except subprocess.CalledProcessError:
                if fallback == wheel:
                    raise
        else:
            raise


def retry_cuda(runtime, root):
    """Finish a setup that had to start without its NVIDIA components."""
    if not (runtime / CUDA_PENDING).is_file() or cuda_components(runtime, root, attempts=1) is None:
        return
    (runtime / '.smartai-deps-ready').unlink(missing_ok=True)
    python = python_path(runtime)
    install_native_wheel(python, runtime, root, attempts=1)
    verify_runtime(python, runtime, root)
    (runtime / '.smartai-deps-ready').write_text(fingerprint(root)+'\n', encoding='utf-8')


def pip_install(runtime, root):
    python = python_path(runtime)
    if platform.system() in {'Linux', 'Windows'}:
        (runtime / '.smartai-deps-ready').unlink(missing_ok=True)
    wheel_kind = 'metal' if platform.system() == 'Darwin' and platform.machine() == 'arm64' else 'cpu'
    options = ['--prefer-binary', '--only-binary=llama-cpp-python',
               '--extra-index-url', f'https://abetlen.github.io/llama-cpp-python/whl/{wheel_kind}']
    wheelhouse = root / 'wheelhouse'
    wheel = verified_native_wheel(wheelhouse)
    if wheel is not None:
        _run([str(python), '-m', 'pip', 'install', '--no-cache-dir',
                        '--no-deps', str(wheel)], check=True)
        options = ['--prefer-binary', '--only-binary=llama-cpp-python', '--find-links', str(wheelhouse)]
    if platform.system() == 'Linux':
        # PyPI's Linux Torch brings several GB of NVIDIA libraries to every
        # computer. Start from the official CPU build; the accelerator step
        # below replaces it on computers with a supported GPU.
        _run([str(python), '-m', 'pip', 'install', '--no-cache-dir', '--no-deps',
              '--index-url', TORCH_WHEELS + 'cpu', torch_requirement(root)], check=True)
    # On setup, install the exact tested lock; preserve installed native wheel.
    _run([str(python), '-m', 'pip', 'install', '--no-cache-dir', *options,
                    '-r', str(requirements_file(root))], check=True)
    if platform.system() in {'Linux', 'Windows'}:
        from accelerator_runtime import torch_install_channel
        install_native_wheel(python, runtime, root)
        channel = torch_install_channel()
        if channel != 'default':
            version = _check_output([str(python), '-c',
                'from importlib.metadata import version; print(version("torch").split("+")[0])'], text=True).strip()
            device = 'xpu' if channel == 'xpu' else 'cuda'
            probe = ('import torch; '
                     + ('assert torch.version.hip is not None; ' if channel.startswith('rocm') else
                        'assert torch.version.cuda is not None; ' if channel.startswith('cu') else '')
                     + f'assert torch.{device}.is_available(); '
                     + f'x=torch.ones((8,8),device="{device}",requires_grad=True); '
                     + f'y=(x@x).sum(); y.backward(); assert y.item()==512 and x.grad is not None; torch.{device}.synchronize()')
            # The same base version from the official accelerator index keeps
            # the tested app dependency lock; run both forward and backward
            # operations before marking the private environment as ready.
            if _run([str(python), '-c', probe], capture_output=True).returncode != 0:
                try:
                    _run([str(python), '-m', 'pip', 'install', '--no-cache-dir',
                                    '--index-url', TORCH_WHEELS + channel,
                                    '--extra-index-url', 'https://pypi.org/simple',
                                    'torch==' + version + '+' + channel], check=True)
                    _run([str(python), '-c', probe], check=True)
                except subprocess.CalledProcessError:
                    if os.getenv('SMARTAI_TORCH_CHANNEL', 'auto').lower() != 'auto':
                        raise
                    if channel == 'cu132':
                        try:
                            _run([str(python), '-m', 'pip', 'install', '--no-cache-dir',
                                  '--index-url', TORCH_WHEELS + 'cu126',
                                  'torch==' + version + '+cu126'], check=True)
                            _run([str(python), '-c', probe], check=True)
                        except subprocess.CalledProcessError:
                            pass
                        else:
                            channel = 'fallback_cuda'
                    if channel != 'fallback_cuda':
                        print('Accelerator Torch setup or kernel probe failed; restoring the same-version CPU Torch wheel.', flush=True)
                        _run([str(python), '-m', 'pip', 'install', '--no-cache-dir',
                                    '--index-url', TORCH_WHEELS + 'cpu',
                                    '--force-reinstall', '--no-deps', 'torch==' + version + '+cpu'], check=True)
        from mlx_setup import install as install_native_mlx
        install_native_mlx(python, os.environ.get('SMARTAI_MLX_BACKEND', 'auto'))
    verify_runtime(python, runtime, root)
    (runtime / '.smartai-deps-ready').write_text(fingerprint(root)+'\n', encoding='utf-8')


def native_launch_env(root, runtime, env=None):
    """Only the verified CUDA wheel needs the shared CUDA DLL/library path."""
    env = dict(os.environ if env is None else env)
    marker = runtime / '.smartai-native-backend'
    if marker.is_file() and marker.read_text(encoding='utf-8').strip() == 'cuda':
        from accelerator_runtime import cuda_runtime_env
        return cuda_runtime_env(root, env)
    return env


def private_root():
    # The release smoke test must not accidentally reuse a runner's previous
    # installation. Also permit an explicit user-owned setup destination.
    override = os.environ.get('SMARTAI_SETUP_HOME')
    if override:
        return Path(override).expanduser().resolve()
    if os.name == 'nt':
        return Path(os.environ.get('LOCALAPPDATA', Path.home() / 'AppData/Local')) / 'SmartAI'
    if sys.platform == 'darwin':
        return Path.home() / 'Library/Application Support/SmartAI'
    return Path(os.environ.get('XDG_DATA_HOME', Path.home() / '.local/share')) / 'SmartAI'


@contextlib.contextmanager
def setup_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as handle:
        handle.seek(0)
        if os.name == 'nt':
            import msvcrt
            handle.write(b'0'); handle.flush(); handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == 'nt':
                handle.seek(0); msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def ensure_runtime(root):
    bundled = root / 'runtime/python'
    if not python_path(bundled).is_file():
        raise RuntimeError('This release is missing its bundled Python runtime. Re-extract the complete package.')
    if ready(bundled, root):
        return bundled
    private = private_root() / 'runtimes' / (platform.system()+'-'+platform.machine()+'-'+fingerprint(root)[:20])
    with setup_lock(private.parent / (private.name+'.lock')):
        if ready(private, root):
            retry_cuda(private, root)
            return private
        if not python_path(private).exists():
            temporary = private.with_name(private.name+'.installing')
            if temporary.exists():
                shutil.rmtree(temporary)
            shutil.copytree(bundled, temporary, symlinks=False)
            temporary.rename(private)
        print('Installing Smart AI Studio dependencies. Model weights are not downloaded.', flush=True)
        pip_install(private, root)
    return private


def macos_native_launcher(root):
    """Find this app's native entry point, including a renamed/relocated app."""
    if sys.platform != 'darwin' or root.name != 'app' or root.parent.name != 'Resources' or root.parent.parent.name != 'Contents':
        return None
    bundle = root.parent.parent.parent
    if bundle.suffix != '.app':
        return None
    try:
        with (bundle / 'Contents/Info.plist').open('rb') as handle:
            info = plistlib.load(handle)
    except (OSError, ValueError):
        return None
    if info.get('SmartAINativeLauncher') != 1:
        return None
    executable = bundle / 'Contents/MacOS/applet'
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise RuntimeError('This release is missing its native Mac launcher. Re-extract the complete app.')
    return executable


def main(argv=None):
    if sys.platform == 'darwin':
        os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    root = Path(__file__).resolve().parent
    args = list(sys.argv[1:] if argv is None else argv)
    if '--gui-launch' in args:
        args.remove('--gui-launch')
        os.environ['SMARTAI_GUI_LAUNCH'] = '1'
    runtime = ensure_runtime(root)
    if '--install-only' in args:
        print('Smart AI Studio dependencies are ready.', flush=True)
        return 0
    target = root / ('package_smoke.py' if '--smoke-test' in args else 'app_gui.py')
    args = [a for a in args if a != '--smoke-test']
    env = native_launch_env(root, runtime)
    env.pop('PYTHONHOME', None); env.pop('PYTHONPATH', None)
    env['PYTHONNOUSERSITE'] = '1'
    # The updater must also wait for this parent to release the bundled runtime.
    env['SMARTAI_BOOTSTRAP_PID'] = str(os.getpid())
    native = macos_native_launcher(root)
    if native is not None:
        # Keep the actual GUI executable inside SmartAI.app on first launch,
        # private Setup reuse, and the updater's direct bootstrap restart path.
        os.execve(str(native), [str(native), '--smartai-run-python',
                               str(runtime.resolve()), str(target), *args], env)
        return 0  # execve replaces this process; useful to mocked launch tests.
    # Run the owned interpreter, not a machine/global Python discovered on PATH.
    return _call([str(python_path(runtime)), str(target), *args], cwd=str(root), env=env)


def _entry_point():
    gui = os.name == 'nt' and '--gui-launch' in sys.argv
    if not gui:
        try:
            return main()
        except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
            print('Smart AI Studio setup failed: '+str(exc), file=sys.stderr, flush=True)
            return 1
    import ctypes
    os.environ['SMARTAI_GUI_LAUNCH'] = '1'
    log_path = private_root() / 'logs' / 'startup.log'
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open('a', encoding='utf-8', buffering=1) as log, \
                contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            try:
                result = main()
                if result:
                    raise RuntimeError('The application exited with status ' + str(result))
                return 0
            except Exception:
                import traceback
                traceback.print_exc()
                raise
    except Exception as exc:
        ctypes.windll.user32.MessageBoxW(None,
            'Smart AI Studio could not start. Details: ' + str(exc) + '\n\nStartup log: ' + str(log_path),
            'Smart AI Studio', 0x10)
        return 1


if __name__ == '__main__':
    raise SystemExit(_entry_point())
