"""Per-platform release verification keeps the same integrity with one payload read."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import pytest

from tools.build_macos_full_installer import write_installer_zip
from tools.prepare_release_helpers import prepare
from tools.verify_release_packages import (
    INSTALLER, TARGETS, file_record, verify, verify_mac_installer,
)

COMMIT = 'a' * 40
TAG = 'v2.3.16'
REPO = 'owner/repo'


def fixture(root, target, *, split=False, helper=True):
    root.mkdir(exist_ok=True)
    files = []
    payload = b'verified archive contents'
    for kind in ('portable', 'Setup'):
        archive = root / f'SmartAI-{target}-{kind}.zip'
        if split:
            parts = []
            for i, data in enumerate((payload[:10], payload[10:])):
                path = root / f'{archive.name}.part{i:03d}'
                path.write_bytes(data)
                parts.append(file_record(path))
            meta = root / f'{archive.name}.parts.json'
            meta.write_text(json.dumps({
                'archive': archive.name, 'sha256': hashlib.sha256(payload).hexdigest(),
                'parts': parts,
            }))
            files.extend([*parts, file_record(meta)])
            if helper:
                platform = 'Linux' if target.startswith('Linux') else 'Windows'
                suffix = '' if kind == 'portable' else '-Setup'
                extension = '.sh' if platform == 'Linux' else '.ps1'
                downloader = root / f'Download-SmartAI-{platform}{suffix}{extension}'
                downloader.write_text('old trusted downloader')
                files.append(file_record(downloader))
        else:
            archive.write_bytes(payload)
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


def payload_reads(monkeypatch, root):
    original = Path.open
    counts = Counter()

    def opened(self, mode='r', *args, **kwargs):
        if self.parent == root and mode == 'rb' and (self.suffix == '.zip' or self.suffix.startswith('.part') and self.suffix[5:].isdigit()):
            counts[self.name] += 1
        return original(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', opened)
    return counts


@pytest.mark.parametrize('target,split', [(TARGETS[0], True), (TARGETS[1], True), (TARGETS[2], False)])
def test_verify_reads_each_payload_once(tmp_path, monkeypatch, target, split):
    fixture(tmp_path, target, split=split)
    counts = payload_reads(monkeypatch, tmp_path)
    expected = verify(tmp_path, COMMIT, require_cuda=True, targets=(target,))
    payloads = [row['name'] for row in expected if row['name'].endswith('.zip')
                or row['name'].endswith(('.part000', '.part001'))]
    assert counts == Counter(payloads)
    assert expected == sorted(expected, key=lambda row: row['name'])


@pytest.mark.parametrize('target', TARGETS[:2])
@pytest.mark.parametrize('original_helper', [True, False])
def test_prepare_pins_helpers_in_one_payload_pass(tmp_path, monkeypatch, target, original_helper):
    fixture(tmp_path, target, split=True, helper=original_helper)
    counts = payload_reads(monkeypatch, tmp_path)
    prepared = prepare(tmp_path, COMMIT, TAG, REPO, targets=(target,))
    assert counts == Counter(row['name'] for row in prepared if row['name'].endswith(('.part000', '.part001')))
    helpers = [tmp_path / row['name'] for row in prepared if row['name'].startswith('Download-')]
    assert len(helpers) == 2
    assert all(f'https://github.com/{REPO}/releases/download/{TAG}' in path.read_text() for path in helpers)
    assert verify(tmp_path, COMMIT, require_cuda=True, targets=(target,)) == prepared


def test_tampered_original_helper_is_never_rewritten(tmp_path):
    target = TARGETS[0]
    receipt = fixture(tmp_path, target, split=True)
    helper = tmp_path / 'Download-SmartAI-Linux.sh'
    helper.write_text('bad altered downloader')
    # same byte length, so the digest comparison must catch the tampering
    assert len(helper.read_bytes()) == len(b'old trusted downloader')
    assert_before = receipt.read_bytes()
    with pytest.raises(RuntimeError, match='hash mismatch'):
        prepare(tmp_path, COMMIT, TAG, REPO, targets=(target,))
    assert receipt.read_bytes() == assert_before
    assert helper.read_text() == 'bad altered downloader'


def test_manifest_combined_hash_is_verified(tmp_path):
    target = TARGETS[0]
    receipt = fixture(tmp_path, target, split=True)
    meta = tmp_path / f'SmartAI-{target}-portable.zip.parts.json'
    manifest = json.loads(meta.read_text())
    manifest['sha256'] = 'b' * 64
    meta.write_text(json.dumps(manifest))
    record = json.loads(receipt.read_text())
    record['files'] = [file_record(meta) if row['name'] == meta.name else row for row in record['files']]
    receipt.write_text(json.dumps(record))
    with pytest.raises(RuntimeError, match='Complete split archive checksum mismatch'):
        prepare(tmp_path, COMMIT, TAG, REPO, targets=(target,))


def test_mac_installer_uses_verified_assets(tmp_path):
    target = TARGETS[2]
    fixture(tmp_path, target)
    expected = prepare(tmp_path, COMMIT, TAG, REPO, targets=(target,))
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
