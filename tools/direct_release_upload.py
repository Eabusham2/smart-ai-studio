"""Stage verified platform downloads directly on their native CI runner.

Only an exact, still-private master release draft is eligible. The final gate
matches all local verification receipts to GitHub's stored asset digests before
publishing; full package Actions artifacts remain available for fallback/reuse.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import shutil
import subprocess
import time
import tempfile

from tools.build_macos_full_installer import build as build_mac_installer
from tools.prepare_release_helpers import prepare
from tools.verify_release_packages import TARGETS, HASH, INSTALLER, file_record, verify_mac_installer

HELPERS = {'Download-SmartAI-Linux.sh', 'Download-SmartAI-Linux-Setup.sh',
           'Download-SmartAI-Windows.ps1', 'Download-SmartAI-Windows-Setup.ps1'}
WORKERS = {'Linux-x86_64': 6, 'Windows-x86_64': 4, 'macOS-arm64': 2}


def gh_json(*args):
    return json.loads(subprocess.check_output(['gh', 'api', *args], text=True))


def draft_assets(repo, release_id, tag, commit):
    if (not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', repo)
            or not re.fullmatch(r'v[0-9][A-Za-z0-9_.+-]*', tag)
            or not re.fullmatch(r'[a-f0-9]{40}', commit) or int(release_id) <= 0):
        raise ValueError('Invalid direct release identity')
    ref = gh_json(f'repos/{repo}/git/ref/heads/master')
    if ref.get('object', {}).get('sha') != commit:
        raise RuntimeError('Direct release commit is no longer master')
    release = gh_json(f'repos/{repo}/releases/{release_id}')
    if (release.get('id') != int(release_id) or release.get('tag_name') != tag
            or release.get('target_commitish') != commit or not release.get('draft')):
        raise RuntimeError('Direct release destination is not this exact private draft')
    pages = gh_json('--paginate', '--slurp', f'repos/{repo}/releases/{release_id}/assets?per_page=100')
    assets = [asset for page in pages for asset in page]
    if len({item.get('name') for item in assets}) != len(assets):
        raise RuntimeError('Duplicate draft asset names')
    return {item['name']: item for item in assets}


def matches(item, stored):
    return (stored.get('state') == 'uploaded' and stored.get('size') == item['size']
            and stored.get('digest') == 'sha256:' + item['sha256'])


def validate_rows(rows):
    if not isinstance(rows, list) or not rows or len(rows) > 64:
        raise ValueError('Invalid direct release asset list')
    names = set()
    for item in rows:
        if (not isinstance(item, dict) or set(item) != {'name', 'size', 'sha256'}
                or not isinstance(item['name'], str) or not re.fullmatch(r'[A-Za-z0-9_.-]+', item['name'])
                or item['name'] in ('.', '..') or item['name'] in names
                or type(item['size']) is not int or not 0 < item['size'] < 2 * 1024**3
                or not isinstance(item['sha256'], str) or not HASH.fullmatch(item['sha256'])):
            raise ValueError('Invalid or duplicate direct release file')
        names.add(item['name'])
    return {item['name']: item for item in rows}


def upload_verified(root, rows, *, repo, release_id, tag, commit, workers):
    validate_rows(rows)
    uploaded = draft_assets(repo, release_id, tag, commit)
    root = Path(root)

    def batch(items, count, attempts):
        def upload(item):
            if matches(item, uploaded.get(item['name'], {})):
                return
            for attempt in range(attempts):
                started = time.monotonic()
                try:
                    subprocess.run(['gh', 'release', 'upload', tag, str(root / item['name']), '--clobber'], check=True)
                    print(f"DIRECT_UPLOAD {item['name']} {item['size']} bytes {time.monotonic()-started:.2f}s", flush=True)
                    return
                except subprocess.CalledProcessError:
                    if attempt + 1 == attempts:
                        raise
                    time.sleep(5 * (attempt + 1))
        failed = []
        with ThreadPoolExecutor(max_workers=count) as pool:
            futures = [(item, pool.submit(upload, item)) for item in sorted(items, key=lambda x: (-x['size'], x['name']))]
            for item, future in futures:
                try:
                    future.result()
                except subprocess.CalledProcessError:
                    failed.append(item)
        return failed

    failed = batch(rows, workers, 1)
    if failed:
        uploaded = draft_assets(repo, release_id, tag, commit)
        if batch(failed, min(3, workers), 3):
            raise RuntimeError('Direct platform upload failed; use centralized fallback')
    actual = draft_assets(repo, release_id, tag, commit)
    if not all(matches(item, actual.get(item['name'], {})) for item in rows):
        raise RuntimeError('GitHub does not report every verified platform digest')


def stage(root, metadata, *, target, repo, release_id, tag, commit):
    if target not in TARGETS:
        raise ValueError('Unknown platform')
    started = time.monotonic()
    root, metadata = Path(root), Path(metadata)
    # Fail before changing local helper metadata if this snapshot isn't eligible.
    draft_assets(repo, release_id, tag, commit)
    rows = prepare(root, commit, tag, repo, targets=(target,))
    if target == 'macOS-arm64':
        build_mac_installer(root / f'SmartAI-{target}.receipt.json', root, repo=repo, tag=tag, commit=commit)
        # Same standalone installer ZIP and shell syntax checks as the final job.
        import zipfile
        with zipfile.ZipFile(root / INSTALLER) as archive:
            from tools.verify_release_packages import INSTALLER_COMMAND
            subprocess.run(['/bin/bash', '-n'], input=archive.read(INSTALLER_COMMAND), check=True)
        rows.append(verify_mac_installer(root, commit, rows))
    rows = sorted(rows, key=lambda item: item['name'])
    upload_verified(root, rows, repo=repo, release_id=release_id, tag=tag, commit=commit, workers=WORKERS[target])
    metadata.mkdir(parents=True, exist_ok=False)
    names = {item['name'] for item in rows}
    small = (names & HELPERS) | {f'SmartAI-{target}.receipt.json'}
    if target == 'macOS-arm64':
        small.add(INSTALLER)
    for name in small:
        shutil.copy2(root / name, metadata / name)
    (metadata / f'{target}.verified.json').write_text(json.dumps({
        'schema': 1, 'target': target, 'commit': commit, 'tag': tag,
        'release_id': int(release_id), 'assets': rows}, indent=2) + '\n', encoding='utf-8')
    print(f'DIRECT_PLATFORM_VERIFIED {target} {len(rows)} assets {time.monotonic()-started:.2f}s', flush=True)


def assemble(metadata, dist, manifest, *, repo, release_id, tag, commit):
    """Join only small verified metadata; never download large native assets."""
    metadata, dist, manifest = Path(metadata), Path(dist), Path(manifest)
    if dist.exists() or manifest.exists():
        raise FileExistsError('Direct verification output already exists')
    all_rows = []
    copy_names = set()
    for target in TARGETS:
        record = json.loads((metadata / f'{target}.verified.json').read_text(encoding='utf-8'))
        if (set(record) != {'schema', 'target', 'commit', 'tag', 'release_id', 'assets'}
                or record['schema'] != 1 or record['target'] != target or record['commit'] != commit
                or record['tag'] != tag or record['release_id'] != int(release_id)):
            raise ValueError('Wrong platform verification identity')
        assets = validate_rows(record['assets'])
        receipt_name = f'SmartAI-{target}.receipt.json'
        receipt_path = metadata / receipt_name
        receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
        if (receipt.get('schema') != 1 or receipt.get('target') != target or receipt.get('commit') != commit
                or receipt.get('gui_smoke') != 'passed' or receipt.get('setup_smoke') != 'passed'):
            raise ValueError('Unverified direct package receipt')
        receipt_files = validate_rows(receipt['files'])
        required = dict(receipt_files)
        required[receipt_name] = file_record(receipt_path)
        if target == 'macOS-arm64':
            required[INSTALLER] = verify_mac_installer(metadata, commit, list(receipt_files.values()))
            copy_names.add(INSTALLER)
        if assets != required:
            raise ValueError('Platform asset manifest differs from verified receipt')
        for name in HELPERS & assets.keys():
            if file_record(metadata / name) != assets[name]:
                raise ValueError('Helper changed after direct verification')
            copy_names.add(name)
        copy_names.add(receipt_name)
        all_rows.extend(assets.values())
    expected = validate_rows(all_rows)
    actual = draft_assets(repo, release_id, tag, commit)
    if not all(matches(item, actual.get(item['name'], {})) for item in all_rows):
        raise RuntimeError('At least one direct release asset is missing or mismatched')
    # These small actual files are sufficient for the existing release-note
    # renderer; the final JS gate independently rechecks every remote asset.
    dist.parent.mkdir(parents=True, exist_ok=True)
    installed_dist = False
    installed_manifest = False
    try:
        with tempfile.TemporaryDirectory(prefix='smartai-direct-', dir=dist.parent) as tmp:
            temp = Path(tmp) / 'dist'
            temp.mkdir()
            for name in sorted(copy_names):
                shutil.copy2(metadata / name, temp / name)
            with manifest.open('x', encoding='utf-8') as output:
                installed_manifest = True
                json.dump({'schema': 1, 'commit': commit, 'assets': sorted(expected.values(), key=lambda x: x['name'])}, output, indent=2)
                output.write('\n')
            temp.rename(dist)
            installed_dist = True
    except BaseException:
        if installed_dist:shutil.rmtree(dist)
        if installed_manifest:manifest.unlink(missing_ok=True)
        raise
    print(f'DIRECT_RELEASE_VERIFIED {len(all_rows)} assets', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    stage_parser = sub.add_parser('stage')
    stage_parser.add_argument('--root', required=True, type=Path)
    stage_parser.add_argument('--metadata', required=True, type=Path)
    stage_parser.add_argument('--target', required=True, choices=TARGETS)
    assemble_parser = sub.add_parser('assemble')
    assemble_parser.add_argument('--metadata', required=True, type=Path)
    assemble_parser.add_argument('--dist', required=True, type=Path)
    assemble_parser.add_argument('--manifest', required=True, type=Path)
    for command in (stage_parser, assemble_parser):
        command.add_argument('--repo', required=True)
        command.add_argument('--release-id', required=True, type=int)
        command.add_argument('--tag', required=True)
        command.add_argument('--commit', required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    (stage if action == 'stage' else assemble)(**args)


if __name__ == '__main__':
    main()
