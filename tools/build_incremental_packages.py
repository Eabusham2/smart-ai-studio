"""Emit optional verified deltas alongside unchanged full package downloads.

Reads split ZIPs directly, so no additional multi-GB reconstructed archive is
required on CI. Old inventories only come from a verified stable release.
"""
from __future__ import annotations
import argparse
from bisect import bisect_right
from contextlib import contextmanager
import gzip
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tempfile
import zipfile

from tools.verify_release_packages import file_record

_spec=importlib.util.spec_from_file_location('_package_delta',Path(__file__).resolve().parents[1]/'core/package_delta.py')
delta=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(delta)
MAX_DELTA=256*1024**2
ROOT_NAMES={'Windows-x86_64':'SmartAI-Windows','Linux-x86_64':'SmartAI-Linux','macOS-arm64':'SmartAI.app'}


class Parts(io.RawIOBase):
    def __init__(self,paths):
        self.paths=paths;self.starts=[0]
        for path in paths:self.starts.append(self.starts[-1]+path.stat().st_size)
        self.position=0
        self.handle=None;self.index=None
    def seekable(self):return True
    def readable(self):return True
    def tell(self):return self.position
    def seek(self,offset,whence=0):
        position=offset if whence==0 else self.position+offset if whence==1 else self.starts[-1]+offset
        if position<0:raise ValueError('Negative split archive position')
        self.position=position;return position
    def readinto(self,buffer):
        written=0
        while written<len(buffer) and self.position<self.starts[-1]:
            index=bisect_right(self.starts,self.position)-1
            if self.index!=index:
                if self.handle:self.handle.close()
                self.handle=self.paths[index].open('rb');self.index=index
            self.handle.seek(self.position-self.starts[index])
            count=min(len(buffer)-written,self.starts[index+1]-self.position)
            got=self.handle.readinto(memoryview(buffer)[written:written+count])
            if not got:raise OSError('Truncated split archive')
            self.position+=got;written+=got
        return written
    def close(self):
        if self.handle:self.handle.close()
        super().close()


@contextmanager
def archive_reader(path):
    path=Path(path)
    if path.is_file():
        with zipfile.ZipFile(path) as archive:yield archive
        return
    manifest=json.loads(path.with_name(path.name+'.parts.json').read_text())
    if manifest.get('archive')!=path.name or not manifest.get('parts'):raise ValueError('Invalid split manifest')
    paths=[]
    for i,row in enumerate(manifest['parts']):
        name=path.name+f'.part{i:03d}'
        if row.get('name')!=name:raise ValueError('Invalid split part name')
        part=path.with_name(name)
        if not part.is_file() or part.stat().st_size!=row['size']:raise ValueError('Invalid split part size')
        paths.append(part)
    with io.BufferedReader(Parts(paths)) as stream,zipfile.ZipFile(stream) as archive:yield archive


def archive_inventory(path,target,kind,commit):
    files={};prefix=ROOT_NAMES[target]+'/'
    with archive_reader(path) as archive:
        if len(archive.infolist())>delta.MAX_FILES:raise delta.DeltaError('Too many package entries')
        for info in archive.infolist():
            if info.is_dir():continue
            name=info.orig_filename
            if not name.startswith(prefix):raise delta.DeltaError('Unexpected package root')
            name=name[len(prefix):]
            delta._path(name,target)
            mode=info.external_attr>>16
            if name in files or stat.S_IFMT(mode) not in (0,stat.S_IFREG):raise delta.DeltaError('Unsafe package entry')
            h=hashlib.sha256()
            with archive.open(info) as stream:
                for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
            files[name]=dict(size=info.file_size,sha256=h.hexdigest(),mode=mode&0o777 or 0o644)
    manifest=dict(schema=1,target=target,kind=kind,commit=commit,files=files)
    delta._validate(manifest,target,kind,commit)
    return manifest


def prepared_inventory_cache(directory, root, target, commit):
    """Accept only same-job inventory produced from the actual ZIP writer.

    The receipt binds the internal cache digest; the cache binds exact package
    file records (including archive digests). The
    central directory must still match every recorded CRC, size and mode, and
    the final release verifier independently hashes the actual archives/parts.
    A missing, stale or malformed cache always falls back to decompress+hash.
    """
    if directory is None:return {}
    try:
        path=Path(directory)/f'{target}.json.gz'
        if path.is_symlink() or not path.is_file():return {}
        receipt=Path(root)/f'SmartAI-{target}.receipt.json'
        record=json.loads(receipt.read_text(encoding='utf-8'))
        if (record.get('target')!=target or record.get('commit')!=commit
                or record.get('inventory_cache_sha256')!=file_record(path)['sha256']):
            raise ValueError('Prepared inventory cache was not bound to the build receipt')
        with gzip.open(path,'rb') as source:
            raw=source.read(3*delta.MAX_MANIFEST+1)
        if len(raw)>3*delta.MAX_MANIFEST:raise ValueError('Prepared inventory cache exceeds bound')
        cache=json.loads(raw)
        records_raw=json.dumps(record['files'],sort_keys=True,separators=(',',':')).encode()
        if (cache.get('schema')!=1 or cache.get('target')!=target or cache.get('commit')!=commit
                or cache.get('package_records_sha256')!=hashlib.sha256(records_raw).hexdigest()):
            raise ValueError('Prepared inventory has wrong package identity')
        inventories=cache['inventories']
        if set(inventories)!={'portable','setup'}:raise ValueError('Prepared inventory missing package kind')
        result={}
        for kind,label in [('portable','portable'),('setup','Setup')]:
            item=inventories[kind];manifest=item['manifest'];crcs=item['crcs']
            delta._validate(manifest,target,kind,commit)
            files=manifest['files']
            if not isinstance(crcs,dict) or set(crcs)!=set(files):raise ValueError('Prepared inventory missing CRCs')
            prefix=ROOT_NAMES[target]+'/'
            members=set()
            with archive_reader(Path(root)/f'SmartAI-{target}-{label}.zip') as archive:
                if len(archive.infolist())>delta.MAX_FILES:raise ValueError('Too many ZIP entries')
                for info in archive.infolist():
                    if info.is_dir():continue
                    name=info.orig_filename
                    if not name.startswith(prefix):raise ValueError('Wrong package root')
                    name=name[len(prefix):];delta._path(name,target)
                    mode=info.external_attr>>16
                    row=files.get(name)
                    if (name in members or stat.S_IFMT(mode) not in (0,stat.S_IFREG) or not row
                            or info.file_size!=row['size'] or (mode&0o777 or 0o644)!=row['mode']
                            or type(crcs.get(name)) is not int or info.CRC!=crcs[name]):
                        raise ValueError('Prepared inventory does not match packaged central directory')
                    members.add(name)
            if members!=set(files):raise ValueError('Prepared inventory members differ from archive')
            result[kind]=manifest
        print(f'INVENTORY_CACHE_VERIFIED {target}: {sum(len(m["files"]) for m in result.values())} members; no second decompression',flush=True)
        return result
    except (OSError,ValueError,TypeError,RuntimeError,KeyError,AttributeError,zipfile.BadZipFile) as error:
        print('::notice::Prepared inventory unavailable; scanning archives:',error,flush=True)
        return {}


def _read_inventory(root,target,kind,commit):
    receipt=json.loads((root/f'SmartAI-{target}.receipt.json').read_text())
    if receipt.get('target')!=target or receipt.get('commit')!=commit:raise ValueError('Wrong base receipt')
    name=f'SmartAI-{target}-{kind}.inventory.json.gz'
    if {'package_kind':kind,'name':name} not in receipt.get('inventories',[]):raise ValueError('No matching base inventory')
    rows=[row for row in receipt['files'] if row['name']==name]
    path=root/name
    if len(rows)!=1 or file_record(path)!=rows[0]:raise ValueError('Base inventory digest mismatch')
    with gzip.open(path,'rb') as stream:
        raw=stream.read(delta.MAX_MANIFEST+1)
    if len(raw)>delta.MAX_MANIFEST:raise ValueError('Inventory exceeds bound')
    manifest=json.loads(raw)
    delta._validate(manifest,target,kind,commit)
    return manifest


def _write_delta(base,current,archive_path,path):
    changed=sorted(name for name,row in current['files'].items() if base['files'].get(name)!=row)
    if sum(current['files'][name]['size'] for name in changed)>MAX_DELTA:return False
    raw=json.dumps(dict(schema=1,base_commit=base['commit'],target=current,changed=changed),separators=(',',':')).encode()
    if len(raw)>delta.MAX_MANIFEST:return False
    prefix=ROOT_NAMES[current['target']]+'/'
    try:
        with archive_reader(archive_path) as source,zipfile.ZipFile(path,'x',zipfile.ZIP_DEFLATED,compresslevel=4) as out:
            out.writestr('manifest.json',raw)
            for name in changed:
                with source.open(prefix+name) as incoming,out.open('files/'+name,'w',force_zip64=True) as outgoing:
                    shutil.copyfileobj(incoming,outgoing,1024*1024)
        if path.stat().st_size>=MAX_DELTA:
            path.unlink();return False
    except Exception:
        path.unlink(missing_ok=True);raise
    return True


def emit_incremental_assets(root,target,commit,*,base_dir=None,base_commit=None,inventory_cache=None):
    root=Path(root);receipt_path=root/f'SmartAI-{target}.receipt.json'
    receipt=json.loads(receipt_path.read_text())
    if receipt.get('target')!=target or receipt.get('commit')!=commit:raise ValueError('Wrong target receipt')
    if receipt.get('inventories') or receipt.get('incremental'):raise ValueError('Incremental assets already emitted')
    receipt['inventories']=[];receipt['incremental']=[]
    cached=prepared_inventory_cache(inventory_cache,root,target,commit)
    receipt.pop('inventory_cache_sha256',None)
    for kind,label in [('portable','portable'),('setup','Setup')]:
        src=root/f'SmartAI-{target}-{label}.zip'
        manifest=cached.get(kind)
        if manifest is None:manifest=archive_inventory(src,target,kind,commit)
        name=f'SmartAI-{target}-{kind}.inventory.json.gz'
        path=root/name
        raw=json.dumps(manifest,separators=(',',':')).encode()
        if len(raw)>delta.MAX_MANIFEST:raise ValueError('Inventory exceeds size bound')
        with gzip.open(path,'xb',compresslevel=4) as stream:stream.write(raw)
        receipt['inventories'].append(dict(package_kind=kind,name=name));receipt['files'].append(file_record(path))
        if base_dir and base_commit and base_commit!=commit:
            try:base=_read_inventory(Path(base_dir),target,kind,base_commit)
            except (OSError,ValueError,RuntimeError,KeyError):continue
            name=f'SmartAI-{target}-{kind}-from-{base_commit}.delta.zip'
            path=root/name
            if _write_delta(base,manifest,src,path):
                receipt['incremental'].append(dict(base_commit=base_commit,package_kind=kind,name=name))
                receipt['files'].append(file_record(path))
    receipt_path.write_text(json.dumps(receipt,indent=2)+'\n')


def fetch_base(target,commit,directory):
    """Only use digest-verified assets at an ancestor stable version tag."""
    repo=os.environ.get('GITHUB_REPOSITORY','')
    def api(path):
        return json.loads(subprocess.check_output(['gh','api',path],text=True,timeout=60))
    if repo.lower()!='eabusham2/smart-ai-studio':return None
    try:
        release=api(f'repos/{repo}/releases/latest')
        tag=release['tag_name']
        if release.get('draft') or release.get('prerelease') or not re.fullmatch(r'v[0-9][A-Za-z0-9_.-]*',tag):return None
        ref=api(f'repos/{repo}/git/ref/tags/{tag}')['object']
        if ref['type']!='commit' or not re.fullmatch(r'[a-f0-9]{40}',ref['sha']):return None
        base=ref['sha']
        if base==commit or api(f'repos/{repo}/compare/{base}...{commit}')['status']!='ahead':return None
        wanted=[f'SmartAI-{target}.receipt.json',*(f'SmartAI-{target}-{kind}.inventory.json.gz' for kind in ('portable','setup'))]
        assets={}
        for name in wanted:
            matches=[a for a in release['assets'] if a['name']==name]
            if len(matches)!=1:return None
            asset=matches[0]
            if not 0<asset['size']<=delta.MAX_MANIFEST or not re.fullmatch(r'sha256:[a-f0-9]{64}',asset.get('digest') or ''):return None
            assets[name]=asset
        # One GitHub CLI invocation for all three exact named metadata files,
        # rather than separately resolving the same release for each download.
        command=['gh','release','download',tag,'--repo',repo]
        for name in wanted:command+=['--pattern',name]
        subprocess.run(command+['--dir',str(directory)],check=True,timeout=120)
        for name,asset in assets.items():
            record=file_record(Path(directory)/name)
            if record['size']!=asset['size'] or 'sha256:'+record['sha256']!=asset['digest']:return None
        return base
    except (OSError,ValueError,KeyError,TypeError,subprocess.SubprocessError):return None


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root');parser.add_argument('--target',required=True);parser.add_argument('--commit',required=True)
    parser.add_argument('--optional',action='store_true')
    parser.add_argument('--inventory-cache',type=Path)
    args=parser.parse_args()
    with tempfile.TemporaryDirectory() as base_dir:
        base=fetch_base(args.target,args.commit,base_dir)
        root=Path(args.root)
        receipt=root/f'SmartAI-{args.target}.receipt.json'
        before=receipt.read_bytes()
        existing={path.name for path in root.iterdir()}
        try:
            emit_incremental_assets(root,args.target,args.commit,base_dir=base_dir,base_commit=base,inventory_cache=args.inventory_cache)
        except (OSError,ValueError,RuntimeError,KeyError,zipfile.BadZipFile) as error:
            if not args.optional:raise
            original=json.loads(before)
            if 'inventory_cache_sha256' in original:
                original.pop('inventory_cache_sha256')
                receipt.write_text(json.dumps(original,indent=2)+'\n')
            else:receipt.write_bytes(before)
            for path in root.iterdir():
                if path.name not in existing and path.name.startswith(f'SmartAI-{args.target}-') and (path.name.endswith('.inventory.json.gz') or path.name.endswith('.delta.zip')):
                    path.unlink()
            print('::notice::Incremental assets unavailable; verified full installers retained:',error)
