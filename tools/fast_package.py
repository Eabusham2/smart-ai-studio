"""Reassemble an exact previous verified native package after code-only edits.

The normal native compiler and package pipeline is the fallback. No existing
package is modified, and all relocated launch and CUDA checks still execute.
"""
from __future__ import annotations
import argparse
import hashlib
import gzip
import json
import os
from pathlib import Path, PurePosixPath
import plistlib
import re
import shutil
import stat
import struct
import subprocess
import tempfile
import time
import zipfile

from tools import build_release_package as builder
from tools.build_incremental_packages import archive_reader, ROOT_NAMES, delta
from tools.portable_download import write_linux_downloader, write_windows_downloader
from tools.verify_release_packages import file_record
from tools.ci_reuse_contract import media_fingerprint, package_recipe_fingerprint

ROOT=Path(__file__).resolve().parents[1]
VERSION=re.compile(r'^version\s*=\s*"([^"]+)"\s*$',re.M)
APP_ROOTS={'core','config','memory','consolidation','eval'}
APP_FILES={'app_gui.py','main.py','master_4000_eval_suite.py','run_studio_complete.py'}
APP_DOCS={'docs/ternary-speedups.md','docs/bonsai25-models.md','docs/local-model-api.md',
          'docs/eagle4-acceleration.md','docs/qwen4-presets.md'}
NATIVE_FILES={'core/native_exactness.py','core/prism_speculative_engine.py',
              'core/recurrent_depth_native.py','core/recurrent_media_native.py'}
# These are release assembly/verification scripts, not files in the packaged
# application's dependency tree. The current versions execute after overlay.
RELEASE_ONLY={'tools/build_incremental_packages.py','tools/fast_package.py',
              'tools/portable_download.py','tools/prepare_release_helpers.py',
              'tools/render_release_notes.py','tools/run_ci_tests.py',
              'tools/verify_release_packages.py','tools/ci_reuse_contract.py','tools/direct_release_upload.py'}


# Source-only standalone predecessors of the canonical desktop/evaluation entry
# points. Eligible only for deletion; they were never embedded in release assets.
RETIRED_ROOT_ONLY={'complete_unified_engine.py','engine_addon_full_completion.py','eval_telemetry_monitor.py','live_monitor.py','live_stats.py','mem_watchdog.py','ogp_dashboard.py','run_autonomous_benchmarks.py','run_flagship_evaluation.py','run_frontier_benchmarks.py','run_live_master_evaluation.py','run_master.py','run_master_autonomous_pipeline.py','run_real_mlx_pipeline.py','studio_addon_enhancer.py','test_live_outputs.py','test_live_pipeline.py','verify_full_codebase_integrity.py','.github/workflows/feature-audit.yml'}

def git(root,*args):
    return subprocess.check_output(['git','-C',str(root),*args],text=True)


def code_changes(root,base,head):
    """Return tracked packaged source additions/deletions; reject runtime changes."""
    root=Path(root)
    if not all(re.fullmatch(r'[a-f0-9]{40}',c) for c in (base,head)) or git(root,'rev-parse','HEAD').strip()!=head:
        raise ValueError('Invalid source identity; full build required')
    if subprocess.run(['git','-C',str(root),'merge-base','--is-ancestor',base,head]).returncode:
        raise ValueError('Unrelated base; full build required')
    fields=git(root,'diff','--no-renames','--name-status','-z',base,head).rstrip('\x00').split('\x00')
    changes=[]
    if fields==['']:return changes
    if len(fields)%2:raise ValueError('Invalid diff; full build required')
    for status,name in zip(fields[::2],fields[1::2]):
        path=PurePosixPath(name)
        if path.is_absolute() or path.as_posix()!=name or '..' in path.parts or status not in ('A','M','D'):
            raise ValueError('Unsafe source change; full build required')
        if name=='pyproject.toml':
            before=git(root,'show',base+':'+name);after=git(root,'show',head+':'+name)
            if len(VERSION.findall(before))!=1 or len(VERSION.findall(after))!=1 or VERSION.sub('version="VERSION"',before)!=VERSION.sub('version="VERSION"',after):
                raise ValueError('Project dependencies changed; full build required')
        elif name == 'core/gguf_image_runtime.py':
            if status != 'M' or media_fingerprint(git(root,'show',base+':'+name)) != media_fingerprint(git(root,'show',head+':'+name)):
                raise ValueError('Native media build contract changed; full build required')
        elif name == '.github/workflows/ci-build-release.yml':
            if status != 'M' or package_recipe_fingerprint(git(root,'show',base+':'+name)) != package_recipe_fingerprint(git(root,'show',head+':'+name)):
                raise ValueError('Package build recipe changed; full build required')
            continue
        elif name in RELEASE_ONLY:
            continue
        elif status == 'D' and name in RETIRED_ROOT_ONLY:
            continue
        elif name in NATIVE_FILES:
            raise ValueError('Native runtime changed; full build required')
        elif name in APP_FILES or name in APP_DOCS or (path.parts[0] in APP_ROOTS and path.suffix=='.py'):
            pass
        elif path.parts[0] in ('tests','docs') and name not in APP_DOCS:
            continue
        else:
            raise ValueError('Runtime or package input changed; full build required: '+name)
        changes.append((status,name))
    return changes


def overlay_code(source,code,changes):
    for status,name in changes:
        path=PurePosixPath(name)
        destination=Path(code)
        for part in path.parts:
            destination=destination/part
            if destination.is_symlink():raise ValueError('Unsafe staged source file')
        if status=='D':
            destination.unlink(missing_ok=True)
        else:
            src=Path(source)
            for part in path.parts:
                src=src/part
                if src.is_symlink():raise ValueError('Unsafe source link')
            if not src.is_file():raise ValueError('Missing tracked source file')
            destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(src,destination)
    # Reused packaged source may have interpreter caches from its old build.
    for folder in APP_ROOTS:
        for path in (Path(code)/folder).rglob('__pycache__'):
            if path.is_dir() and not path.is_symlink():shutil.rmtree(path)


def _verified_base(root,target,commit):
    root=Path(root)
    record=json.loads((root/f'SmartAI-{target}.receipt.json').read_text())
    if record.get('schema')!=1 or record.get('target')!=target or record.get('commit')!=commit:
        raise ValueError('Wrong previous package receipt')
    for key in ('gui_smoke','setup_smoke','relaunch_smoke','bonsai_native_smoke','recurrent_depth_workers_verified','recurrent_media_worker_verified','gguf_media_runtime_smoke'):
        if record.get(key)!='passed':raise ValueError('Previous smoke test failed')
    if target.startswith('macOS'):
        if record.get('macos_archive_signature')!='passed':raise ValueError('Previous Mac signature unverified')
    elif record.get('cuda_native_bundle')!='compiled_and_hash_verified':
        raise ValueError('Previous CUDA bundle unverified')
    seen=set();verified_records={}
    for row in record['files']:
        name=row['name']
        if not isinstance(name,str) or not re.fullmatch(r'[A-Za-z0-9_.-]+',name) or name in ('.','..') or name in seen:raise ValueError('Unsafe prior receipt')
        seen.add(name)
        path=root/name
        if path.is_symlink() or not path.is_file() or file_record(path)!=row:raise ValueError('Previous package digest mismatch')
        verified_records[name]=row
    for label in ('portable','Setup'):
        name=f'SmartAI-{target}-{label}.zip'
        if name not in seen:
            if name+'.parts.json' not in seen:raise ValueError('Previous package missing')
            manifest=json.loads((root/(name+'.parts.json')).read_text())
            if manifest.get('archive')!=name or not manifest.get('parts'):raise ValueError('Previous split package malformed')
            for index,row in enumerate(manifest['parts']):
                if row['name']!=name+f'.part{index:03d}' or verified_records.get(row['name'])!=row:raise ValueError('Previous split part mismatch')
    return record


def _extract(archive_path,root,target,*,digests=None):
    name=ROOT_NAMES[target];prefix=name+'/'
    root=Path(root)
    with archive_reader(archive_path) as archive:
        seen=set();total=0
        for info in archive.infolist():
            if info.is_dir():continue
            if not info.orig_filename.startswith(prefix):raise ValueError('Wrong package directory')
            relative=info.orig_filename[len(prefix):]
            path=delta._path(relative,target)
            key=relative if target.startswith('Linux') else relative.casefold()
            mode=info.external_attr>>16
            total+=info.file_size
            if key in seen or total>delta.MAX_BYTES or len(seen)>=delta.MAX_FILES or stat.S_IFMT(mode) not in (0,stat.S_IFREG):raise ValueError('Unsafe prior package entry')
            seen.add(key)
            out=root/name/path
            out.parent.mkdir(parents=True,exist_ok=True)
            with archive.open(info) as incoming,out.open('xb') as outgoing:
                if digests is None:
                    shutil.copyfileobj(incoming,outgoing,1024*1024)
                else:
                    digest=hashlib.sha256()
                    for block in iter(lambda:incoming.read(4*1024*1024),b''):
                        digest.update(block);outgoing.write(block)
                    digests[info.orig_filename]=digest.hexdigest()
            if mode&0o777:out.chmod(mode&0o777)
    return root/name


def _copy_compressed_member(old, output, info, current):
    """Write a fresh ZIP header around previously verified compressed bytes.

    The original ZIP was SHA-256 verified and each member was decompressed
    during extraction. The staged tree is compared by SHA-256 before this
    helper is invoked. No compressed data is trusted from a changed file.
    A new local and central header handles ZIP64 offsets independently of the
    previous archive. The usual ZipFile writer handles all changed entries.
    """
    old.fp.seek(info.header_offset)
    header=old.fp.read(30)
    if len(header)!=30:raise ValueError('Truncated ZIP member header')
    signature,version,flags,method,mtime,mdate,crc,compressed,uncompressed,namesize,extrasize=struct.unpack('<4s5H3I2H',header)
    if (signature!=b'PK\x03\x04' or method!=info.compress_type
            or flags&1 or info.flag_bits&1 or method not in (zipfile.ZIP_STORED,zipfile.ZIP_DEFLATED)):
        raise ValueError('Unable to safely reuse compressed ZIP member')
    start=info.header_offset+30+namesize+extrasize
    if start+info.compress_size>old.start_dir:raise ValueError('ZIP member exceeds data region')
    old.fp.seek(start)
    current.compress_type=info.compress_type
    current.compress_size=info.compress_size
    current.file_size=info.file_size
    current.CRC=info.CRC
    output.fp.seek(output.start_dir)
    current.header_offset=output.fp.tell()
    output._writecheck(current)
    output._didModify=True
    output.fp.write(current.FileHeader(current.file_size>zipfile.ZIP64_LIMIT or current.compress_size>zipfile.ZIP64_LIMIT))
    remaining=info.compress_size
    while remaining:
        block=old.fp.read(min(4*1024*1024,remaining))
        if not block:raise ValueError('Truncated compressed member')
        output.fp.write(block);remaining-=len(block)
    output.start_dir=output.fp.tell()
    output.filelist.append(current);output.NameToInfo[current.filename]=current


def _archive_reusing_members(app, destination, base_archive, original_digests, target):
    """Repack the exact staged tree without re-deflating unchanged files."""
    app,destination=Path(app),Path(destination)
    if destination.exists():raise FileExistsError(destination)
    reused=rewritten=bytes_reused=0
    files={};crcs={}
    started=time.monotonic()
    try:
        with archive_reader(base_archive) as previous, zipfile.ZipFile(destination,'x',zipfile.ZIP_DEFLATED,compresslevel=4,allowZip64=True) as output:
            for path in sorted(app.rglob('*')):
                if path.is_symlink():raise ValueError('Unexpected link in staged package')
                if not path.is_file():continue
                relative=path.relative_to(app).as_posix()
                delta._path(relative,target)
                name=app.name+'/'+relative
                digest=original_digests.get(name)
                info=previous.NameToInfo.get(name)
                current=zipfile.ZipInfo.from_file(path,arcname=name)
                if (digest is not None and info is not None and info.file_size==current.file_size
                        and builder.sha(path)==digest):
                    _copy_compressed_member(previous,output,info,current)
                    reused+=1;bytes_reused+=info.compress_size
                else:
                    # Hash exactly the byte stream delivered to the ZIP writer,
                    # so optional inventories never have to decompress it again.
                    h=hashlib.sha256();current.compress_type=zipfile.ZIP_DEFLATED;current._compresslevel=4
                    with path.open('rb') as incoming,output.open(current,'w') as outgoing:
                        for block in iter(lambda:incoming.read(4*1024*1024),b''):
                            h.update(block);outgoing.write(block)
                    digest=h.hexdigest();rewritten+=1
                files[relative]={'size':current.file_size,'sha256':digest,'mode':(current.external_attr>>16)&0o777 or 0o644}
                crcs[relative]=current.CRC
        print(f'ZIP_MEMBER_REUSE {target}: {reused} unchanged, {rewritten} new/changed, {bytes_reused} compressed bytes, {time.monotonic()-started:.2f}s',flush=True)
        return {'files':files,'crcs':crcs}
    except (OSError,ValueError,AttributeError,NotImplementedError,zipfile.BadZipFile) as exc:
        # A nonstandard ZIP implementation or unsupported old entry must not
        # change package contents or prevent the ordinary verified release.
        destination.unlink(missing_ok=True)
        print(f'ZIP_MEMBER_REUSE_FALLBACK {target}: {type(exc).__name__}: {exc}',flush=True)
        builder.archive_tree(app,destination)
        return None


def _split_archive_once(path, limit=1_850_000_000):
    """Keep the canonical split format; hash while streaming instead of rereading."""
    path=Path(path)
    if path.stat().st_size<=limit:return [path]
    rows=[];full=hashlib.sha256()
    with path.open('rb') as source:
        index=0
        while True:
            block=source.read(min(8*1024*1024,limit))
            if not block:break
            part=path.with_name(path.name+f'.part{index:03d}')
            digest=hashlib.sha256();written=0
            with part.open('xb') as output:
                while block:
                    output.write(block);digest.update(block);full.update(block);written+=len(block)
                    if written>=limit:break
                    block=source.read(min(8*1024*1024,limit-written))
            rows.append({'name':part.name,'size':written,'sha256':digest.hexdigest()})
            index+=1
    manifest=path.with_name(path.name+'.parts.json')
    with manifest.open('x',encoding='utf-8') as output:
        output.write(json.dumps({'archive':path.name,'sha256':full.hexdigest(),'parts':rows},indent=2)+'\n')
    path.unlink()
    return [path.parent/row['name'] for row in rows]+[manifest]


def _archive_verified_mac(app, destination, base_archive, original_digests, target, *, setup_home=None):
    # Keep exactly the normal signing, extraction, verification and launch
    # checks; only archive construction uses the compressed-member fast path.
    subprocess.run(['/usr/bin/xattr','-cr',str(app)],check=True)
    subprocess.run(['/usr/bin/codesign','--force','--sign','-','--timestamp=none',str(app)],check=True)
    inventory=_archive_reusing_members(app,destination,base_archive,original_digests,target)
    with tempfile.TemporaryDirectory(prefix='verify Mac archive ',dir=destination.parent) as folder:
        subprocess.run(['/usr/bin/ditto','-x','-k',str(destination),folder],check=True)
        extracted=Path(folder)/app.name
        verify=['/usr/bin/codesign','--verify','--deep','--strict','--verbose=2',str(extracted)]
        subprocess.run(verify,check=True)
        builder.smoke_app(extracted/'Contents/Resources/app',setup_home=setup_home,smoke_data_dir=Path(folder)/'launch preferences')
        subprocess.run(verify,check=True)
    return inventory


def write_inventory_cache(directory,receipt_path,target,commit,inventories):
    """Internal same-job cache, never an unverified downloaded release asset."""
    if set(inventories)!={'portable','setup'} or any(value is None for value in inventories.values()):
        return
    prepared={}
    for kind,value in inventories.items():
        manifest={'schema':1,'target':target,'kind':kind,'commit':commit,'files':value['files']}
        delta._validate(manifest,target,kind,commit)
        prepared[kind]={'manifest':manifest,'crcs':value['crcs']}
    receipt=json.loads(Path(receipt_path).read_text(encoding='utf-8'))
    files_raw=json.dumps(receipt['files'],sort_keys=True,separators=(',',':')).encode()
    data={'schema':1,'target':target,'commit':commit,'package_records_sha256':hashlib.sha256(files_raw).hexdigest(),'inventories':prepared}
    raw=json.dumps(data,separators=(',',':')).encode()
    if len(raw)>3*delta.MAX_MANIFEST:return
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    path=directory/f'{target}.json.gz'
    with gzip.open(path,'xb',compresslevel=4) as stream:stream.write(raw)
    # Bind the internal cache in the verified build receipt, without a circular
    # receipt hash. The next stage removes this internal field before publishing.
    receipt['inventory_cache_sha256']=builder.sha(path)
    Path(receipt_path).write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')


def fast_package(target,base,base_commit,output,*,inventory_cache=None):
    from bootstrap_runtime import fingerprint
    from build_app import _project_version
    if builder.target_name()!=target:raise ValueError('Prior package must be assembled on matching OS')
    identity=builder.release_identity()
    changes=code_changes(ROOT,base_commit,identity['commit'])
    receipt=_verified_base(base,target,base_commit)
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    outputs=[];inventories={}
    try:
        with tempfile.TemporaryDirectory(prefix='smartai-reuse-',dir=output.parent) as temp:
            work=Path(temp)
            for kind,label in [('portable','portable'),('setup','Setup')]:
                name=f'SmartAI-{target}-{label}.zip'
                folder=work/('relocated '+kind);folder.mkdir()
                original_digests={}
                base_archive=Path(base)/name
                started=time.monotonic()
                app=_extract(base_archive,folder,target,digests=original_digests)
                print(f'PACKAGE_EXTRACT {target} {kind}: {time.monotonic()-started:.2f}s',flush=True)
                code=app/'Contents/Resources/app' if target.startswith('macOS') else app/'SmartAI.AppDir/usr/bin' if target.startswith('Linux') else app
                original=json.loads((code/builder.BUILD_RECORD).read_text())
                if original.get('commit')!=base_commit or original.get('target')!=target or original.get('package_kind')!=kind:
                    raise ValueError('Previous embedded identity mismatch')
                overlay_code(ROOT,code,changes)
                if target.startswith('macOS'):
                    plist=app/'Contents/Info.plist'
                    # Preserve all existing launcher keys, update version only.
                    info=plistlib.loads(plist.read_bytes());info['CFBundleShortVersionString']=_project_version()
                    plist.write_bytes(plistlib.dumps(info,sort_keys=False))
                    (code/'.smartai-full-install-commit').write_text(identity['commit']+'\n')
                builder.write_build_record(code,app,target,kind,identity)
                if target.startswith('macOS'):
                    subprocess.run(['/usr/bin/codesign','--force','--sign','-','--timestamp=none',str(app)],check=True)
                smoke_data=work/(kind+' preferences')
                started=time.monotonic()
                if kind=='portable':
                    if (code/'runtime/python/.smartai-deps-ready').read_text().strip()!=fingerprint(code):raise ValueError('Dependency fingerprint changed')
                    builder.smoke_app(code,smoke_data_dir=smoke_data);builder.smoke_app(code,smoke_data_dir=smoke_data,launch=2)
                    builder.smoke_recurrent_depth(code)
                    if not target.startswith('macOS'):builder.verify_cuda_package(code)
                    builder.smoke_bonsai_runtime(code,work/'bonsai-runtime-smoke')
                    if target.startswith('macOS'):builder.smoke_bonsai_image_runtime(code,work/'bonsai-image-runtime-smoke')
                    builder.smoke_restored_media_runtimes(code,work/'restored-media-runtime-smoke',apple_silicon=target.startswith('macOS'))
                    setup_home=None
                else:
                    setup_home=work/'clean setup home with spaces'
                    builder.smoke_app(code,setup_home=setup_home,smoke_data_dir=smoke_data)
                    markers=list(setup_home.glob('runtimes/*/.smartai-deps-ready'))
                    if len(markers)!=1 or markers[0].read_text().strip()!=fingerprint(code):raise ValueError('Setup dependencies not verified')
                    mtime=markers[0].stat().st_mtime_ns
                    builder.smoke_app(code,setup_home=setup_home,smoke_data_dir=smoke_data,launch=2)
                    if markers[0].stat().st_mtime_ns!=mtime:raise ValueError('Setup unexpectedly reinstalled dependencies')
                print(f'PACKAGE_SMOKE {target} {kind}: {time.monotonic()-started:.2f}s',flush=True)
                archive=output/name
                if target.startswith('macOS'):inventories[kind]=_archive_verified_mac(app,archive,base_archive,original_digests,target,setup_home=setup_home)
                else:inventories[kind]=_archive_reusing_members(app,archive,base_archive,original_digests,target)
                started=time.monotonic()
                outputs+=_split_archive_once(archive)
                print(f'PACKAGE_SPLIT {target} {kind}: {time.monotonic()-started:.2f}s',flush=True)
                if kind=='portable' and not archive.exists():
                    if target.startswith('Windows'):outputs.append(write_windows_downloader(archive.with_name(name+'.parts.json'),output,repository=identity['repository'],tag=identity['tag']))
                    elif target.startswith('Linux'):outputs.append(write_linux_downloader(archive.with_name(name+'.parts.json'),output,repository=identity['repository'],tag=identity['tag']))
                shutil.rmtree(folder)
            receipt.pop('inventories',None);receipt.pop('incremental',None);receipt.pop('inventory_cache_sha256',None)
            receipt.update(commit=identity['commit'],files=[file_record(path) for path in outputs],reused_base_commit=base_commit)
            receipt_path=output/f'SmartAI-{target}.receipt.json'
            receipt_path.write_text(json.dumps(receipt,indent=2)+'\n')
            if inventory_cache is not None:
                try:write_inventory_cache(inventory_cache,receipt_path,target,identity['commit'],inventories)
                except (OSError,ValueError,RuntimeError) as exc:
                    print(f'Inventory cache unavailable; normal archive scan will run: {exc}',flush=True)
    except Exception:
        shutil.rmtree(output,ignore_errors=True)
        raise
    print('REUSED_PACKAGE_VERIFIED',target,base_commit,identity['commit'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target',required=True);parser.add_argument('--base',required=True,type=Path)
    parser.add_argument('--base-commit',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--inventory-cache',type=Path)
    args=parser.parse_args();fast_package(args.target,args.base,args.base_commit,args.output,inventory_cache=args.inventory_cache)
