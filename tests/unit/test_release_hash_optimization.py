"""Per-platform release verification: whole files only, each matching its receipt."""
import json
from pathlib import Path
import zipfile

import pytest

from tools.build_macos_full_installer import write_installer_zip
from tools.verify_release_packages import (
    INSTALLER, TARGETS, file_record, verify, verify_mac_installer,
)

COMMIT = 'a' * 40
TAG = 'v2.3.16'
REPO = 'owner/repo'


def fixture(root, target):
    root.mkdir(exist_ok=True)
    files = []
    members = {'SmartAI.app/app.py': 'app'}
    if not target.startswith('macOS'):
        addon = root / f'SmartAI-{target}-NVIDIA.tar.xz'
        addon.write_bytes(b'verified NVIDIA components')
        files.append(file_record(addon))
        code = 'SmartAI-Linux/SmartAI.AppDir/usr/bin/' if target.startswith('Linux') else 'SmartAI-Windows/'
        members = {code + 'cuda-addon.json': json.dumps({
            **files[0], 'target': target,
            'url': f'https://github.com/{REPO}/releases/download/{TAG}/{addon.name}'})}
    for kind in ('portable', 'Setup'):
        archive = root / f'SmartAI-{target}-{kind}.zip'
        with zipfile.ZipFile(archive, 'w') as package:
            for name, content in members.items():
                package.writestr(name, content)
        files.append(file_record(archive))
    receipt = root / f'SmartAI-{target}.receipt.json'
    receipt.write_text(json.dumps({
        'schema': 1, 'target': target, 'commit': COMMIT,
        'gui_smoke': 'passed', 'setup_smoke': 'passed',
        'bonsai_native_smoke': 'passed', 'macos_archive_signature': 'passed',
        'bundled_native_verified': 'not_applicable' if target.startswith('Windows') else 'passed',
        'recurrent_depth_workers_verified': 'passed',
        'recurrent_media_worker_verified': 'passed',
        'cuda_native_bundle': 'not_applicable' if target.startswith('macOS') else 'compiled_and_hash_verified',
        'files': files,
    }))
    return receipt


def rewrite(root, target, change):
    """Repack both packages with a changed add-on record and matching receipt rows."""
    receipt = root / f'SmartAI-{target}.receipt.json'
    record = json.loads(receipt.read_text())
    for kind in ('portable', 'Setup'):
        archive = root / f'SmartAI-{target}-{kind}.zip'
        with zipfile.ZipFile(archive) as package:
            name = package.namelist()[0]
            addon = json.loads(package.read(name))
        change(addon)
        with zipfile.ZipFile(archive, 'w') as package:
            package.writestr(name, json.dumps(addon))
        record['files'] = [file_record(archive) if row['name'] == archive.name else row for row in record['files']]
    receipt.write_text(json.dumps(record))


@pytest.mark.parametrize('target', TARGETS)
def test_every_platform_publishes_only_whole_files(tmp_path, target):
    fixture(tmp_path, target)
    expected = verify(tmp_path, COMMIT, require_cuda=True, targets=(target,), repository=REPO, tag=TAG)
    names = {f'SmartAI-{target}-portable.zip', f'SmartAI-{target}-Setup.zip', f'SmartAI-{target}.receipt.json'}
    if not target.startswith('macOS'):
        names.add(f'SmartAI-{target}-NVIDIA.tar.xz')
    assert [row['name'] for row in expected] == sorted(names)


@pytest.mark.parametrize('name', ['SmartAI-Linux-x86_64-portable.zip.part000',
                                  'SmartAI-Linux-x86_64-portable.zip.parts.json', 'Download-SmartAI-Linux.sh'])
def test_split_files_are_refused(tmp_path, name):
    target = TARGETS[0]
    receipt = fixture(tmp_path, target)
    (tmp_path / name).write_bytes(b'piece')
    record = json.loads(receipt.read_text())
    record['files'].append(file_record(tmp_path / name))
    receipt.write_text(json.dumps(record))
    with pytest.raises(RuntimeError, match='Unexpected release file'):
        verify(tmp_path, COMMIT, require_cuda=True, targets=(target,))


@pytest.mark.parametrize('target', TARGETS[:2])
@pytest.mark.parametrize('change', [
    lambda addon: addon.update(sha256='b' * 64), lambda addon: addon.update(size=1),
    lambda addon: addon.update(url=addon['url'].replace(TAG, 'v1.0.0')),
    lambda addon: addon.update(url=addon['url'].replace('github.com', 'example.com'))])
def test_packages_must_name_the_published_addon(tmp_path, target, change):
    fixture(tmp_path, target)
    rewrite(tmp_path, target, change)
    with pytest.raises(RuntimeError, match='different NVIDIA add-on'):
        verify(tmp_path, COMMIT, require_cuda=True, targets=(target,), repository=REPO, tag=TAG)


def test_missing_addon_is_refused(tmp_path):
    target = TARGETS[1]
    receipt = fixture(tmp_path, target)
    record = json.loads(receipt.read_text())
    (tmp_path / record['files'].pop(0)['name']).unlink()
    receipt.write_text(json.dumps(record))
    with pytest.raises(RuntimeError, match='NVIDIA add-on are required'):
        verify(tmp_path, COMMIT, require_cuda=True, targets=(target,))


def test_link_check_needs_a_version_tag(tmp_path):
    with pytest.raises(ValueError, match='fixed release tag'):
        verify(tmp_path, COMMIT, targets=(TARGETS[0],), repository=REPO, tag='latest')


def test_mac_installer_uses_verified_assets(tmp_path):
    target = TARGETS[2]
    fixture(tmp_path, target)
    expected = verify(tmp_path, COMMIT, require_cuda=True, targets=(target,))
    portable = next(row for row in expected if row['name'].endswith('-portable.zip'))
    write_installer_zip(f'#!/bin/bash\nCOMMIT="{COMMIT}"\nARCHIVE_NAME="{portable["name"]}"\nARCHIVE_SHA256="{portable["sha256"]}"\n', tmp_path)
    installer = verify_mac_installer(tmp_path, COMMIT, expected)
    assert installer['name'] == INSTALLER
    assert verify(tmp_path, COMMIT, require_cuda=True, include_installer=True, targets=(target,)) == sorted([*expected, installer], key=lambda row: row['name'])
    with pytest.raises(RuntimeError, match='does not pin'):
        verify_mac_installer(tmp_path, 'b' * 40, expected)


def test_target_selection_is_exact(tmp_path):
    fixture(tmp_path, TARGETS[0])
    fixture(tmp_path, TARGETS[2])
    with pytest.raises(RuntimeError, match='Unexpected files'):
        verify(tmp_path, COMMIT, targets=(TARGETS[0],))
    with pytest.raises(ValueError, match='duplicate'):
        verify(tmp_path, COMMIT, targets=(TARGETS[0], TARGETS[0]))
    with pytest.raises(ValueError, match='requires'):
        verify(tmp_path, COMMIT, targets=(TARGETS[0],), include_installer=True)
