"""Exercise update identity through small, real portable and Setup archives."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import bootstrap_runtime as bootstrap
import build_app
from tools import build_release_package as builder
from tools import bundled_native


COMMIT = 'a' * 40


class UpdatePackagingTests(unittest.TestCase):
    def test_windows_media_build_uses_short_shared_runner_scratch(self):
        # The shader generator's ExternalProject adds a deep CMakeScratch
        # hierarchy. Keep its source/build tree outside the package workspace.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner = root / 't'
            runner.mkdir()
            package = root / ('deep-workspace-' * 6)
            code = package / 'app'
            code.mkdir(parents=True)
            calls = []
            def compile_media(destination, *, backend, work_dir):
                calls.append((destination, backend, work_dir))
                self.assertTrue(work_dir.is_dir())
                self.assertEqual(work_dir.parent, runner)
                self.assertLessEqual(len(work_dir.name), 12)
                self.assertFalse(work_dir.is_relative_to(package))
            with patch.dict(os.environ, {'RUNNER_TEMP': str(runner),
                                         'SMARTAI_REQUIRE_GPU_BUILD': '1'}), \
                 patch('tools.build_gguf_media_runtime.build_gguf_media_runtime',
                       side_effect=compile_media):
                builder.package_gguf_media_runtime(code, 'Windows-x86_64', package)
            self.assertEqual([x[1] for x in calls], ['cpu', 'vulkan'])
            self.assertEqual(calls[0][2], calls[1][2])
            self.assertEqual([x[0] for x in calls],
                             [code / 'runtime/gguf-media', code / 'runtime/gguf-media-gpu'])
            self.assertFalse(calls[0][2].exists())

    def test_verified_prebuilt_cuda_wheel_is_staged_and_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'source'; source.mkdir()
            wheel = source / 'llama_cpp_python-0.3.38-py3-none-win_amd64.whl'
            with zipfile.ZipFile(wheel, 'w') as archive:
                archive.writestr('llama_cpp/lib/ggml-cuda.dll', b'fixture')
            builder.record_native_wheel(source, cuda=True)
            destination = root / 'destination'
            self.assertEqual(builder.stage_prebuilt_wheelhouse(source, destination, cuda=True), '0.3.38')
            self.assertEqual(bootstrap.verified_native_wheel(destination).read_bytes(), wheel.read_bytes())
            wheel.write_bytes(b'tampered')
            with self.assertRaisesRegex(RuntimeError, 'checksum mismatch'):
                builder.stage_prebuilt_wheelhouse(source, root / 'tampered', cuda=True)
            with zipfile.ZipFile(wheel, 'w') as archive:
                archive.writestr('llama_cpp/lib/ggml-cpu.dll', b'fixture')
            builder.record_native_wheel(source)
            with self.assertRaisesRegex(RuntimeError, 'lacks CUDA backend'):
                builder.stage_prebuilt_wheelhouse(source, root / 'not-cuda', cuda=True)
            (source / 'unexpected.dll').write_bytes(b'fixture')
            with self.assertRaisesRegex(RuntimeError, 'unexpected prebuilt'):
                builder.stage_prebuilt_wheelhouse(source, root / 'unexpected')

    def test_cuda_media_prebuilt_is_verified_not_compiled_again(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'artifact'; source.mkdir()
            (source / 'sd-cli.exe').write_bytes(b'fixture')
            code = root / 'code'; (code / 'runtime').mkdir(parents=True)
            with patch.dict(os.environ, {'SMARTAI_REQUIRE_CUDA_BUILD': '1',
                                         'SMARTAI_REQUIRE_GPU_BUILD': '1',
                                         'SMARTAI_REQUIRE_PREBUILT_CUDA': '1',
                                         'SMARTAI_PREBUILT_CUDA_MEDIA_DIR': str(source)}), \
                 patch('tools.build_gguf_media_runtime.build_gguf_media_runtime') as compile_media, \
                 patch('tools.build_gguf_media_runtime.validate_runtime_bundle', return_value=(None, {'backend': 'cuda', 'native_probe': 'compiled'})) as validate:
                builder.package_gguf_media_runtime(code, 'Windows-x86_64', root)
                self.assertEqual([call.kwargs['backend'] for call in compile_media.call_args_list], ['cpu', 'vulkan'])
                self.assertEqual(validate.call_count, 2)
                self.assertEqual((code / 'runtime/gguf-media-cuda/sd-cli.exe').read_bytes(), b'fixture')

    def test_linux_downloaded_cuda_media_restores_executable_mode(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'artifact'; source.mkdir()
            (source / 'sd-cli').write_bytes(b'fixture')
            (source / 'sd-cli').chmod(0o644)
            code = root / 'code'; (code / 'runtime').mkdir(parents=True)
            def verify(path):
                return Path(path) / 'sd-cli', {'backend': 'cuda', 'native_probe': 'compiled'}
            with patch.dict(os.environ, {'SMARTAI_REQUIRE_CUDA_BUILD': '1',
                                         'SMARTAI_REQUIRE_GPU_BUILD': '1',
                                         'SMARTAI_REQUIRE_PREBUILT_CUDA': '1',
                                         'SMARTAI_PREBUILT_CUDA_MEDIA_DIR': str(source)}), \
                 patch('tools.build_gguf_media_runtime.build_gguf_media_runtime'), \
                 patch('tools.build_gguf_media_runtime.validate_runtime_bundle', side_effect=verify):
                builder.package_gguf_media_runtime(code, 'Linux-x86_64', root)
                if os.name != 'nt':
                    self.assertEqual((code / 'runtime/gguf-media-cuda/sd-cli').stat().st_mode & 0o777, 0o755)

    def test_rolling_and_version_tags_keep_full_source_identity(self):
        examples = [
            ({'GITHUB_REF': 'refs/heads/master', 'GITHUB_REF_NAME': 'master'}, 'latest'),
            ({'GITHUB_REF_TYPE': 'branch', 'GITHUB_REF_NAME': 'v-next'}, 'latest'),
            ({'GITHUB_REF_TYPE': 'tag', 'GITHUB_REF_NAME': 'v2.1.0'}, 'v2.1.0'),
            ({'GITHUB_REF': 'refs/tags/v2.2.0'}, 'v2.2.0'),
        ]
        for environment, tag in examples:
            with self.subTest(tag=tag, environment=environment), patch.dict(
                os.environ, {'GITHUB_SHA': COMMIT, **environment}, clear=True
            ):
                record = builder.release_identity()
                self.assertEqual(record['commit'], COMMIT)
                self.assertEqual(record['tag'], tag)
                self.assertEqual(record['repository'], 'Eabusham2/smart-ai-studio')

    def test_local_build_reads_git_and_malformed_commit_is_rejected(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(
            builder.subprocess, 'check_output', return_value=COMMIT + '\n'
        ) as git:
            self.assertEqual(builder.release_identity()['commit'], COMMIT)
            self.assertEqual(git.call_args.args[0],
                             ['git', '-C', str(builder.ROOT), 'rev-parse', 'HEAD'])
        with patch.dict(os.environ, {'GITHUB_SHA': 'short-sha'}, clear=True):
            with self.assertRaisesRegex(RuntimeError, 'full source commit'):
                builder.release_identity()

    def test_owned_paths_exclude_models_data_and_user_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            code = Path(directory)
            for name in ('data', 'SmartAI_Data', 'preloaded_models', 'models',
                         'cache', 'caches', '.cache', '.git', '__pycache__', 'core', 'runtime'):
                (code / name).mkdir()
            (code / '.env').write_text('PRIVATE_SETTING=1\n', encoding='utf-8')
            (code / 'app_gui.py').write_text('# application\n', encoding='utf-8')
            record = builder.write_build_record(
                code, code, 'Windows-x86_64', 'portable',
                {'schema': 1, 'repository': 'Eabusham2/smart-ai-studio',
                 'commit': COMMIT, 'tag': 'latest'})
            self.assertEqual(record['managed_paths'],
                             ['.smartai-build.json', 'app_gui.py', 'core', 'runtime'])
            self.assertEqual(record['install_managed_paths'], record['managed_paths'])
            self.assertEqual(json.loads((code / builder.BUILD_RECORD).read_text()), record)

    def _package_fixture(self, directory, target, *, prepare_only=False, split_portable=False):
        directory = Path(directory)
        output = directory / 'release'
        smoke_kinds = []

        def code_root(app):
            if target.startswith('macOS'):
                return app / 'Contents/Resources/app'
            if target.startswith('Linux'):
                return app / 'SmartAI.AppDir/usr/bin'
            return app

        def fetch_runtime(_target, destination):
            runtime = Path(destination) / 'python'
            executable = bootstrap.python_path(runtime)
            executable.parent.mkdir(parents=True)
            executable.write_bytes(b'fixture interpreter')
            return runtime

        def create_bundle(destination, _name):
            name = ('SmartAI.app' if target.startswith('macOS') else
                    'SmartAI-Linux' if target.startswith('Linux') else 'SmartAI-Windows')
            app = Path(destination) / name
            code = code_root(app)
            code.mkdir(parents=True)
            (code / 'app_gui.py').write_text('# fixture app\n', encoding='utf-8')
            (code / 'requirements.txt').write_text('fixture==1\n', encoding='utf-8')
            (code / 'bootstrap_runtime.py').write_text('# fixture bootstrap\n', encoding='utf-8')
            (code / 'core').mkdir()
            shutil.copytree(os.environ['SMARTAI_EMBEDDED_RUNTIME'], code / 'runtime/python')
            if target.startswith('Linux'):
                (app / 'SmartAI.sh').write_text('#!/bin/sh\n', encoding='utf-8')

        def check_output(command, **_kwargs):
            return 'fixture==1\n' if command[-1] == 'freeze' else '0.3.37\n'

        def run(command, **_kwargs):
            # Native wheel-building is not part of this metadata contract.
            wheelhouse = Path(command[command.index('--wheel-dir') + 1])
            with zipfile.ZipFile(wheelhouse / 'llama_cpp_python-0.3.37-fixture.whl', 'w') as wheel:
                wheel.writestr('fixture', b'native wheel fixture')
            return subprocess.CompletedProcess(command, 0)

        smoke_directories = {}
        def smoke(code, *, setup_home=None, smoke_data_dir=None, launch=1):
            record = json.loads((code / builder.BUILD_RECORD).read_text(encoding='utf-8'))
            smoke_kinds.append(record['package_kind'])
            self.assertEqual(record['commit'], COMMIT)
            self.assertIsNotNone(smoke_data_dir)
            self.assertFalse(smoke_data_dir.is_relative_to(code))
            if launch == 1:
                smoke_directories[record['package_kind']] = smoke_data_dir
            else:
                self.assertEqual(launch, 2)
                self.assertEqual(smoke_data_dir, smoke_directories[record['package_kind']])
            if setup_home is not None:
                self.assertEqual(record['package_kind'], 'setup')
                self.assertFalse((code / 'runtime/python/.smartai-deps-ready').exists())
                marker = setup_home / 'runtimes/fixture/.smartai-deps-ready'
                if not marker.exists():
                    marker.parent.mkdir(parents=True)
                    marker.write_text(bootstrap.fingerprint(code) + '\n', encoding='utf-8')
            else:
                self.assertEqual(record['package_kind'], 'portable')
                self.assertTrue(bootstrap.ready(code / 'runtime/python', code))

        def embed_native(code, native_target):
            self.assertEqual(native_target, target)
            if target.startswith('Windows'):
                return None
            destination = code / 'runtime/native'; destination.mkdir()
            (destination / 'llama-server').write_bytes(b'fixture verified native')
            (destination / 'llama-server.smartai.json').write_text('{"fixture": true}')
            (destination / 'Prism-llama-LICENSE').write_text('fixture license')
            return destination

        def embed_gguf(destination, **_kwargs):
            destination.mkdir(parents=True)
            (destination / 'sd-cli').write_bytes(b'fixture verified media runtime')
            return destination

        def embed_depth(code, native_target):
            self.assertEqual(native_target, target)
            destination = code / 'runtime/native/recurrent-depth'
            filename = 'llama-server.exe' if target.startswith('Windows') else 'llama-server'
            for kind in ('gguf', 'prism', 'bitnet', 'strata'):
                device = 'metal' if target.startswith('macOS') and kind != 'bitnet' else 'cpu'
                worker = destination / kind / device
                worker.mkdir(parents=True)
                (worker / filename).write_bytes(b'fixture verified recurrent ' + kind.encode())
            return destination

        def embed_media_depth(code, native_target):
            self.assertEqual(native_target, target)
            destination = code / 'runtime/native/recurrent-media'
            destination.mkdir(parents=True)
            (destination / 'sd-cli').write_bytes(b'fixture verified recurrent media')
            return destination

        original_split = builder.split_large
        def split(path):
            return original_split(path, limit=256 if split_portable and path.name.endswith('-portable.zip')
                                  else 1_850_000_000)

        with patch.dict(os.environ, {'GITHUB_SHA': COMMIT, 'GITHUB_REF_TYPE': 'tag',
                                     'GITHUB_REF_NAME': 'v2.3.0'}, clear=True), \
             patch.object(builder, 'target_name', return_value=target), \
             patch.object(builder, 'fetch_runtime', side_effect=fetch_runtime), \
             patch.object(bootstrap, 'pip_install'), \
             patch.object(build_app, 'create_macos_bundle', side_effect=create_bundle), \
             patch.object(build_app, 'create_windows_bundle', side_effect=create_bundle), \
             patch.object(build_app, 'create_linux_bundle', side_effect=create_bundle), \
             patch.object(builder.subprocess, 'check_output', side_effect=check_output), \
             patch.object(builder.subprocess, 'run', side_effect=run), \
             patch.object(builder, 'archive_macos_app', side_effect=lambda app, output, **_kw: builder.archive_tree(app, output)), \
             patch.object(builder, 'smoke_app', side_effect=smoke), \
             patch.object(builder, 'smoke_recurrent_depth') as recurrent_smoke, \
             patch.object(builder, 'smoke_bonsai_runtime') as native_smoke, \
             patch.object(builder, 'smoke_bonsai_image_runtime') as image_smoke, \
             patch.object(builder, 'smoke_restored_media_runtimes') as media_smoke, \
             patch('tools.build_gguf_media_runtime.build_gguf_media_runtime', side_effect=embed_gguf) as build_media, \
             patch('tools.bundled_recurrent_depth.embed_recurrent_depth', side_effect=embed_depth) as embed_pro, \
             patch('tools.bundled_recurrent_media.embed_recurrent_media', side_effect=embed_media_depth) as embed_media_pro, \
             patch.object(builder, 'split_large', side_effect=split), \
             patch.object(bundled_native, 'embed_native_runtime', side_effect=embed_native) as embed:
            result = builder.package(target, output, prepare_only=prepare_only)
            native_smoke.assert_called_once()
            recurrent_smoke.assert_called_once()
            self.assertEqual(image_smoke.call_count, 1 if target.startswith('macOS') else 0)
            media_smoke.assert_called_once()
            self.assertEqual(media_smoke.call_args.kwargs['apple_silicon'], target.startswith('macOS'))
            build_media.assert_called_once()
            embed.assert_called_once()
            embed_pro.assert_called_once()
            embed_media_pro.assert_called_once()
        return output, result, smoke_kinds

    def test_each_platform_archives_its_own_portable_and_setup_identity(self):
        for target in ('macOS-arm64', 'Windows-x86_64', 'Linux-x86_64'):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as directory:
                output, _, smoke_kinds = self._package_fixture(directory, target)
                self.assertEqual(smoke_kinds, ['portable', 'portable', 'setup', 'setup'])
                for suffix, expected in (('portable', 'portable'), ('Setup', 'setup')):
                    with zipfile.ZipFile(output / f'SmartAI-{target}-{suffix}.zip') as archive:
                        stamp = next(name for name in archive.namelist()
                                     if name.endswith('/' + builder.BUILD_RECORD))
                        record = json.loads(archive.read(stamp))
                        self.assertEqual(record['package_kind'], expected)
                        self.assertEqual(record['target'], target)
                        self.assertEqual(record['commit'], COMMIT)
                        self.assertEqual(record['tag'], 'v2.3.0')
                        if target.startswith('macOS'):
                            self.assertEqual(archive.read('SmartAI.app/Contents/Resources/app/.smartai-full-install-commit').decode(), COMMIT + '\n')
                        self.assertIn('requirements.lock.txt', record['managed_paths'])
                        media = next(name for name in archive.namelist()
                                     if name.endswith('/runtime/gguf-media/sd-cli'))
                        self.assertEqual(archive.read(media), b'fixture verified media runtime')
                        recurrent_media = next(name for name in archive.namelist()
                                               if name.endswith('/runtime/native/recurrent-media/sd-cli'))
                        self.assertEqual(archive.read(recurrent_media), b'fixture verified recurrent media')
                        workers = [name for name in archive.namelist()
                                   if '/runtime/native/recurrent-depth/' in name]
                        self.assertEqual(len(workers), 4)
                        self.assertEqual({archive.read(name) for name in workers},
                                         {b'fixture verified recurrent ' + kind.encode()
                                          for kind in ('gguf', 'prism', 'bitnet', 'strata')})
                        if not target.startswith('Windows'):
                            native = next(name for name in archive.namelist()
                                          if name.endswith('/runtime/native/llama-server'))
                            self.assertEqual(archive.read(native), b'fixture verified native')
                receipt = json.loads((output / f'SmartAI-{target}.receipt.json').read_text())
                self.assertEqual(receipt['commit'], COMMIT)
                self.assertEqual(receipt['bonsai_native_smoke'], 'passed')
                self.assertEqual(receipt['gguf_media_runtime_smoke'], 'passed')
                self.assertEqual(receipt['mlx_video_runtime_smoke'],
                                 'passed' if target.startswith('macOS') else 'not_applicable')
                self.assertEqual(receipt['relaunch_smoke'], 'passed')
                self.assertEqual(receipt['macos_app_identity'],
                                 'passed' if target.startswith('macOS') else 'not_applicable')
                self.assertEqual(receipt['macos_archive_signature'],
                                 'passed' if target.startswith('macOS') else 'not_applicable')
                self.assertEqual(receipt['bundled_native_verified'],
                                 'not_applicable' if target.startswith('Windows') else 'passed')
                self.assertEqual(receipt['recurrent_depth_workers_verified'], 'passed')
                self.assertEqual(receipt['recurrent_media_worker_verified'], 'passed')
                self.assertEqual({path.name for path in output.iterdir()}, {
                    f'SmartAI-{target}-portable.zip', f'SmartAI-{target}-Setup.zip',
                    f'SmartAI-{target}.receipt.json'})

    def test_split_linux_has_one_automatic_downloader_and_matching_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            output, _, _ = self._package_fixture(directory, 'Linux-x86_64', split_portable=True)
            helper = output / 'Download-SmartAI-Linux.sh'
            self.assertIn('fetch_part ', helper.read_text())
            receipt = json.loads((output / 'SmartAI-Linux-x86_64.receipt.json').read_text())
            actual = {path.name for path in output.iterdir() if not path.name.endswith('.receipt.json')}
            self.assertEqual({row['name'] for row in receipt['files']}, actual)
            self.assertIn(helper.name, actual)
            self.assertIn('SmartAI-Linux-x86_64-portable.zip.parts.json', actual)
            self.assertFalse(any(name.endswith(('.ps1', '.sha256', '.tar.gz')) for name in actual))

    def test_prepare_only_returns_a_stamped_portable_app(self):
        with tempfile.TemporaryDirectory() as directory:
            output, app, smoke_kinds = self._package_fixture(
                directory, 'Windows-x86_64', prepare_only=True)
            self.assertEqual(smoke_kinds, ['portable', 'portable'])
            self.assertEqual(json.loads((app / builder.BUILD_RECORD).read_text())['package_kind'], 'portable')
            self.assertEqual(list(output.iterdir()), [])

    def test_bootstrap_passes_its_actual_pid_to_the_gui(self):
        with patch.object(bootstrap, 'ensure_runtime', return_value=Path('/fixture/runtime')), \
             patch.object(bootstrap.subprocess, 'call', return_value=0) as launch, \
             patch.dict(os.environ, {'SMARTAI_BOOTSTRAP_PID': 'stale-parent'}):
            self.assertEqual(bootstrap.main(['--example']), 0)
        options = launch.call_args.kwargs
        self.assertEqual(options['env']['SMARTAI_BOOTSTRAP_PID'], str(os.getpid()))
        self.assertEqual(launch.call_args.args[0][-1], '--example')


if __name__ == '__main__':
    unittest.main()
