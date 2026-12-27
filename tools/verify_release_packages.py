"""Verify the small, canonical download set before publishing a release."""
from pathlib import Path
import argparse
import hashlib
import gzip
import importlib.util
import json
import re
import stat
import zipfile


TARGETS = ('Linux-x86_64', 'Windows-x86_64', 'macOS-arm64')
INSTALLER = 'Install-SmartAI-macOS-Full.zip'
INSTALLER_COMMAND = 'Install-SmartAI-macOS-Full.command'
LINUX_DOWNLOADER = 'Download-SmartAI-Linux.sh'
WINDOWS_DOWNLOADER = 'Download-SmartAI-Windows.ps1'
MAX_RELEASE_ASSETS = 64
HASH = re.compile(r'^[a-f0-9]{64}$')


def file_record(path):
    path = Path(path)
    h = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b''):
            h.update(block)
    return {'name': path.name, 'size': path.stat().st_size, 'sha256': h.hexdigest()}


def optional_asset_names(record, target, commit):
    names=set()
    kinds={'portable','setup'}
    inventories=record.get('inventories',[])
    incrementals=record.get('incremental',[])
    if not isinstance(inventories,list) or not isinstance(incrementals,list):
        raise RuntimeError('Invalid incremental metadata')
    for rows,inventory in ((inventories,True),(incrementals,False)):
        seen=set()
        for row in rows:
            if not isinstance(row,dict) or row.get('package_kind') not in kinds or row['package_kind'] in seen:
                raise RuntimeError('Invalid incremental asset metadata')
            kind=row['package_kind'];seen.add(kind)
            if inventory:
                name=f'SmartAI-{target}-{kind}.inventory.json.gz'
            else:
                base=row.get('base_commit','')
                if not isinstance(base,str) or not re.fullmatch(r'[a-f0-9]{40}',base) or base==commit:
                    raise RuntimeError('Invalid incremental base identity')
                name=f'SmartAI-{target}-{kind}-from-{base}.delta.zip'
                if not any(item.get('package_kind')==kind for item in inventories):
                    raise RuntimeError('Incremental asset requires target inventory')
            if row.get('name')!=name or name in names:
                raise RuntimeError('Invalid incremental asset name')
            names.add(name)
    return names


def verify_incremental_assets(root,record,target,commit):
    spec=importlib.util.spec_from_file_location('_package_delta_verify',Path(__file__).resolve().parents[1]/'core/package_delta.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    manifests={}
    for row in record.get('inventories',[]):
        with gzip.open(root/row['name'],'rb') as src:
            raw=src.read(module.MAX_MANIFEST+1)
        if len(raw)>module.MAX_MANIFEST:raise RuntimeError('Oversized inventory')
        inventory=json.loads(raw)
        module._validate(inventory,target,row['package_kind'],commit)
        manifests[row['package_kind']]=inventory
    for row in record.get('incremental',[]):
        with zipfile.ZipFile(root/row['name']) as archive:
            infos=archive.infolist();names={i.filename:i for i in infos}
            info=names.get('manifest.json')
            if not info or info.file_size>module.MAX_MANIFEST or len(infos)!=len(names):
                raise RuntimeError('Invalid delta archive')
            patch=json.loads(archive.read(info))
            inventory=manifests[row['package_kind']]
            if patch.get('schema')!=1 or patch.get('base_commit')!=row['base_commit'] or patch.get('target')!=inventory:
                raise RuntimeError('Delta identity mismatch')
            changed=patch.get('changed')
            if not isinstance(changed,list) or any(not isinstance(n,str) or n not in inventory['files'] for n in changed) or len(set(changed))!=len(changed):
                raise RuntimeError('Invalid delta members')
            if set(names)!={'manifest.json',*('files/'+n for n in changed)}:
                raise RuntimeError('Unexpected delta members')
            for name in changed:
                item=inventory['files'][name];member=names['files/'+name]
                if member.file_size!=item['size'] or stat.S_IFMT(member.external_attr>>16) not in (0,stat.S_IFREG):
                    raise RuntimeError('Invalid delta member size/type')
                digest=hashlib.sha256()
                with archive.open(member) as stream:
                    for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
                if digest.hexdigest()!=item['sha256']:raise RuntimeError('Delta member hash mismatch')


def verify(root, commit, *, include_installer=False, require_cuda=False):
    root = Path(root)
    expected = []
    for target in TARGETS:
        receipt_path = root / f'SmartAI-{target}.receipt.json'
        record = json.loads(receipt_path.read_text(encoding='utf-8'))
        if (record.get('schema') != 1 or record.get('target') != target
                or record.get('commit') != commit or record.get('gui_smoke') != 'passed'):
            raise RuntimeError('Package receipt does not describe the tested commit: ' + target)
        if record.get('setup_smoke') != 'passed':
            raise RuntimeError('Setup first launch was not verified: ' + target)
        if record.get('bonsai_native_smoke') != 'passed':
            raise RuntimeError('Bonsai MTP runtime launch was not verified: ' + target)
        native_status = 'not_applicable' if target.startswith('Windows') else 'passed'
        if record.get('bundled_native_verified') != native_status:
            raise RuntimeError('Bundled native runtime was not verified: ' + target)
        if record.get('recurrent_depth_workers_verified') != 'passed':
            raise RuntimeError('Bundled Pro recurrent worker set was not verified: ' + target)
        if record.get('recurrent_media_worker_verified') != 'passed':
            raise RuntimeError('Bundled Pro recurrent media worker was not verified: ' + target)
        if target.startswith('macOS') and record.get('macos_archive_signature') != 'passed':
            raise RuntimeError('Extracted Mac app signature was not verified after launch: ' + target)
        if require_cuda:
            expected_cuda = 'not_applicable' if target.startswith('macOS') else 'compiled_and_hash_verified'
            if record.get('cuda_native_bundle') != expected_cuda:
                raise RuntimeError('Required CUDA package artifacts were not verified: ' + target)
        files = record.get('files')
        if not isinstance(files, list) or len(files) < 2:
            raise RuntimeError('Package files missing: ' + target)
        portable = f'SmartAI-{target}-portable.zip'
        setup = f'SmartAI-{target}-Setup.zip'
        optional = optional_asset_names(record, target, commit)
        allowed = {portable, setup, *optional}
        downloader = LINUX_DOWNLOADER if target.startswith('Linux') else WINDOWS_DOWNLOADER if target.startswith('Windows') else None
        if downloader:
            setup_downloader = downloader.replace(".sh","-Setup.sh") if downloader.endswith(".sh") else downloader.replace(".ps1","-Setup.ps1")
            allowed.update({portable + ".parts.json", setup + ".parts.json", downloader, setup_downloader})
        else:
            setup_downloader = None
        names = set()
        rows = {}
        for item in files:
            name = item.get('name')
            if (not isinstance(name, str) or Path(name).name != name or name in names
                    or '\\' in name or not HASH.fullmatch(str(item.get('sha256', '')))):
                raise RuntimeError('Unsafe, duplicate or unverified package name')
            is_part = downloader is not None and any(re.fullmatch(re.escape(archive) + r'\.part\d{3}', name) for archive in (portable,setup))
            if name not in allowed and not is_part:
                raise RuntimeError('Unexpected release file: ' + name)
            names.add(name)
            path = root / name
            if not path.is_file() or path.is_symlink():
                raise RuntimeError('Package file missing or linked: ' + name)
            actual = file_record(path)
            if (not isinstance(item.get('size'), int) or isinstance(item['size'], bool)
                    or not 0 < item['size'] < 2 * 1024 ** 3 or actual['size'] != item['size']):
                raise RuntimeError('Package size mismatch: ' + name)
            if actual['sha256'] != item['sha256']:
                raise RuntimeError('Package hash mismatch: ' + name)
            rows[name] = item
            expected.append(actual)
        if not optional.issubset(names):
            raise RuntimeError("Optional package asset missing")
        if optional:
            verify_incremental_assets(root,record,target,commit)
        names -= optional
        required=set()
        for archive,helper in ((portable,downloader),(setup,setup_downloader)):
            if archive in names:
                required.add(archive)
                continue
            metadata=archive+'.parts.json'
            if not helper or metadata not in names or helper not in names:
                raise RuntimeError('Both portable and setup packages are required; split archive or automatic downloader is missing: '+target)
            manifest=json.loads((root/metadata).read_text(encoding='utf-8'))
            parts=manifest.get('parts')
            if (manifest.get('archive')!=archive or not HASH.fullmatch(str(manifest.get('sha256','')))
                    or not isinstance(parts,list) or not 1<=len(parts)<=100):
                raise RuntimeError('Invalid split archive manifest: '+target)
            digest=hashlib.sha256()
            for index,part in enumerate(parts):
                name=archive+f'.part{index:03d}'
                if not isinstance(part,dict) or part.get('name')!=name or rows.get(name)!=part:
                    raise RuntimeError('Incomplete or inconsistent split archive: '+target)
                required.add(name)
                with (root/name).open('rb') as incoming:
                    for block in iter(lambda:incoming.read(8*1024*1024),b''):digest.update(block)
            if digest.hexdigest()!=manifest['sha256']:
                raise RuntimeError('Complete split archive checksum mismatch: '+archive)
            required.update({metadata,helper})
        if names!=required:
            raise RuntimeError('Split or unsplit package contains redundant files: '+target)
        expected.append(file_record(receipt_path))
    if include_installer:
        path = root / INSTALLER
        if not path.is_file() or path.is_symlink():
            raise RuntimeError('Mac installer ZIP is missing or linked')
        with zipfile.ZipFile(path) as archive:
            entries = archive.infolist()
            if (len(entries) != 1 or entries[0].filename != INSTALLER_COMMAND
                    or entries[0].create_system != 3
                    or entries[0].external_attr >> 16 != stat.S_IFREG | 0o755):
                raise RuntimeError('Mac installer ZIP must contain one executable command')
            script = archive.read(entries[0]).decode('utf-8')
        portable_name = 'SmartAI-macOS-arm64-portable.zip'
        portable = next(row for row in expected if row['name'] == portable_name)
        if (f'COMMIT="{commit}"' not in script or f'ARCHIVE_NAME="{portable_name}"' not in script
                or f'ARCHIVE_SHA256="{portable["sha256"]}"' not in script):
            raise RuntimeError('Mac installer does not pin the verified app archive and commit')
        expected.append(file_record(path))
    names = [item['name'] for item in expected]
    if len(names) != len(set(names)) or len(names) > MAX_RELEASE_ASSETS:
        raise RuntimeError('The release has duplicate or too many assets')
    actual_names = {path.name for path in root.iterdir()}
    if actual_names != set(names):
        raise RuntimeError('Unexpected files in release directory: ' + ', '.join(sorted(actual_names - set(names))))
    print('All portable/setup package receipts verified for', commit)
    return sorted(expected, key=lambda item: item['name'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root')
    parser.add_argument('--commit', required=True)
    parser.add_argument('--include-installer', action='store_true')
    parser.add_argument('--manifest')
    parser.add_argument('--require-cuda', action='store_true')
    args = parser.parse_args()
    assets = verify(args.root, args.commit, include_installer=args.include_installer, require_cuda=args.require_cuda)
    if args.manifest:
        Path(args.manifest).write_text(json.dumps({'schema': 1, 'commit': args.commit, 'assets': assets}, indent=2) + '\n', encoding='utf-8')
