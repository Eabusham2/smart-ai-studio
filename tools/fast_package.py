"""Reassemble an exact previous verified native package after code-only edits.

The normal native compiler and package pipeline is the fallback. No existing
package is modified, and all relocated launch and CUDA checks still execute.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path, PurePosixPath
import plistlib
import re
import shutil
import stat
import subprocess
import tempfile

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
              'tools/verify_release_packages.py','tools/ci_reuse_contract.py'}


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
    seen=set()
    for row in record['files']:
        name=row['name']
        if not isinstance(name,str) or not re.fullmatch(r'[A-Za-z0-9_.-]+',name) or name in ('.','..') or name in seen:raise ValueError('Unsafe prior receipt')
        seen.add(name)
        path=root/name
        if path.is_symlink() or not path.is_file() or file_record(path)!=row:raise ValueError('Previous package digest mismatch')
    for label in ('portable','Setup'):
        name=f'SmartAI-{target}-{label}.zip'
        if name not in seen:
            if name+'.parts.json' not in seen:raise ValueError('Previous package missing')
            manifest=json.loads((root/(name+'.parts.json')).read_text())
            if manifest.get('archive')!=name or not manifest.get('parts'):raise ValueError('Previous split package malformed')
            for index,row in enumerate(manifest['parts']):
                if row['name']!=name+f'.part{index:03d}' or row['name'] not in seen or file_record(root/row['name'])!=row:raise ValueError('Previous split part mismatch')
    return record


def _extract(archive_path,root,target):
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
                shutil.copyfileobj(incoming,outgoing,1024*1024)
            if mode&0o777:out.chmod(mode&0o777)
    return root/name


def fast_package(target,base,base_commit,output):
    from bootstrap_runtime import fingerprint
    from build_app import _project_version
    if builder.target_name()!=target:raise ValueError('Prior package must be assembled on matching OS')
    identity=builder.release_identity()
    changes=code_changes(ROOT,base_commit,identity['commit'])
    receipt=_verified_base(base,target,base_commit)
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    outputs=[]
    try:
        with tempfile.TemporaryDirectory(prefix='smartai-reuse-',dir=output.parent) as temp:
            work=Path(temp)
            for kind,label in [('portable','portable'),('setup','Setup')]:
                name=f'SmartAI-{target}-{label}.zip'
                folder=work/('relocated '+kind);folder.mkdir()
                app=_extract(Path(base)/name,folder,target)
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
                archive=output/name
                if target.startswith('macOS'):builder.archive_macos_app(app,archive,setup_home=setup_home)
                else:builder.archive_tree(app,archive)
                outputs+=builder.split_large(archive)
                if kind=='portable' and not archive.exists():
                    if target.startswith('Windows'):outputs.append(write_windows_downloader(archive.with_name(name+'.parts.json'),output,repository=identity['repository'],tag=identity['tag']))
                    elif target.startswith('Linux'):outputs.append(write_linux_downloader(archive.with_name(name+'.parts.json'),output,repository=identity['repository'],tag=identity['tag']))
                shutil.rmtree(folder)
            receipt.pop('inventories',None);receipt.pop('incremental',None)
            receipt.update(commit=identity['commit'],files=[file_record(path) for path in outputs],reused_base_commit=base_commit)
            (output/f'SmartAI-{target}.receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    except Exception:
        shutil.rmtree(output,ignore_errors=True)
        raise
    print('REUSED_PACKAGE_VERIFIED',target,base_commit,identity['commit'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target',required=True);parser.add_argument('--base',required=True,type=Path)
    parser.add_argument('--base-commit',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();fast_package(args.target,args.base,args.base_commit,args.output)
