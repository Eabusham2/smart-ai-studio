"""Verified incremental packages. Reconstruct a full staged tree, never patch a live app."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import zipfile

MAX_FILES = 250_000
MAX_BYTES = 48 * 1024**3
MAX_MANIFEST = 64 * 1024**2
_SHA = re.compile(r'^[a-f0-9]{40}$')
_DIGEST = re.compile(r'^[a-f0-9]{64}$')
_TARGETS = {'Windows-x86_64', 'Linux-x86_64', 'macOS-arm64'}
_USER = {'data', 'SmartAI_Data', 'models', 'preloaded_models', 'cache', 'caches', '.cache',
         '.env', 'logs', 'outputs', 'exports', 'artifacts', 'workspaces', 'custom_models.json',
         'memory.db', '.git', '.venv', 'venv', 'generated_media'}


class DeltaError(RuntimeError):
    """Invalid or incompatible delta; use a verified full package instead."""


def _path(name, target):
    if not isinstance(name, str) or not name or any(c in name for c in ('\\', ':', '\x00', '\r', '\n')):
        raise DeltaError('Invalid package path')
    p = PurePosixPath(name)
    if p.is_absolute() or p.as_posix() != name or not p.parts or '..' in p.parts or '.' in p.parts:
        raise DeltaError('Invalid package path')
    for part in p.parts:
        if part.endswith(('.', ' ')) or (target.startswith('Windows') and
                re.match(r'^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\.|$)', part, re.I)):
            raise DeltaError('Invalid package path')
    code = ('Contents','Resources','app') if target.startswith('macOS') else (
        'SmartAI.AppDir','usr','bin') if target.startswith('Linux') else ()
    compare = p.parts if target.startswith('Linux') else tuple(part.casefold() for part in p.parts)
    code = code if target.startswith('Linux') else tuple(part.casefold() for part in code)
    reserved = _USER if target.startswith('Linux') else {name.casefold() for name in _USER}
    if compare[0] in reserved or (compare[:len(code)] == code and len(compare)>len(code) and compare[len(code)] in reserved):
        raise DeltaError('User content cannot be part of an update')
    return p


def _regular(root, name, target):
    path=root
    for part in _path(name,target).parts:
        path=path/part
        if path.is_symlink():
            raise DeltaError('Package contains a symbolic link')
    if not path.is_file():
        raise DeltaError('Missing package file '+name)
    return path


def _hash(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def _validate(manifest,target,kind,commit):
    if (target not in _TARGETS or kind not in ('portable','setup') or not isinstance(commit,str) or not _SHA.fullmatch(commit)
            or not isinstance(manifest,dict) or manifest.get('schema')!=1 or manifest.get('target')!=target
            or manifest.get('kind')!=kind or manifest.get('commit')!=commit):
        raise DeltaError('Incompatible package identity')
    rows=manifest.get('files')
    if not isinstance(rows,dict) or not 0<len(rows)<=MAX_FILES:
        raise DeltaError('Invalid package file count')
    seen=set()
    total=0
    for name,row in rows.items():
        _path(name,target)
        canonical=name if target.startswith('Linux') else name.casefold()
        if canonical in seen:
            raise DeltaError('Duplicate package path')
        seen.add(canonical)
        if (not isinstance(row,dict) or set(row)!={'size','sha256','mode'} or type(row['size']) is not int
                or not 0<=row['size']<=MAX_BYTES or type(row['mode']) is not int or not 0<=row['mode']<=0o777
                or not isinstance(row['sha256'],str) or not _DIGEST.fullmatch(row['sha256'])):
            raise DeltaError('Invalid package file metadata')
        total+=row['size']
        if total>MAX_BYTES:
            raise DeltaError('Package exceeds size limit')
    return rows


def inventory(root,target,kind,commit):
    root=Path(root)
    if root.is_symlink() or not root.is_dir():
        raise DeltaError('Invalid package root')
    files={}
    for path in sorted(root.rglob('*')):
        if path.is_symlink():
            raise DeltaError('Package contains a symbolic link')
        if path.is_file():
            name=path.relative_to(root).as_posix()
            _path(name,target)
            files[name]={'size':path.stat().st_size,'mode':stat.S_IMODE(path.stat().st_mode),'sha256':_hash(path)}
    result={'schema':1,'target':target,'kind':kind,'commit':commit,'files':files}
    _validate(result,target,kind,commit)
    return result


def create_delta(base,target,root,archive):
    platform,kind=target['target'],target['kind']
    old=_validate(base,platform,kind,base['commit'])
    new=_validate(target,platform,kind,target['commit'])
    if base['commit']==target['commit']:
        raise DeltaError('Delta must advance to another build')
    changed=sorted(name for name,row in new.items() if old.get(name)!=row)
    manifest={'schema':1,'base_commit':base['commit'],'target':target,'changed':changed}
    raw=json.dumps(manifest,separators=(',',':')).encode()
    if len(raw)>MAX_MANIFEST:
        raise DeltaError('Manifest exceeds size limit')
    archive=Path(archive)
    if archive.exists():
        raise DeltaError('Delta destination exists')
    try:
        with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
            z.writestr('manifest.json',raw)
            for name in changed:
                path=_regular(Path(root),name,platform)
                if path.stat().st_size!=new[name]['size'] or _hash(path)!=new[name]['sha256']:
                    raise DeltaError('Target changed during packaging')
                z.write(path,'files/'+name)
    except Exception:
        archive.unlink(missing_ok=True)
        raise


def reconstruct(archive,old_root,staged_root,target,kind,base_commit,new_commit):
    old_root,staged_root=Path(old_root),Path(staged_root)
    if old_root.is_symlink() or staged_root.exists() or staged_root.is_symlink() or staged_root.resolve().is_relative_to(old_root.resolve()):
        raise DeltaError('Invalid staging directory')
    created=False
    try:
        with zipfile.ZipFile(archive) as z:
            infos=z.infolist()
            by_name={i.filename:i for i in infos}
            meta=by_name.get('manifest.json')
            if len(infos)!=len(by_name) or len(infos)>MAX_FILES+1 or not meta or not 0<meta.file_size<=MAX_MANIFEST:
                raise DeltaError('Invalid delta manifest')
            manifest=json.loads(z.read(meta))
            if not isinstance(manifest,dict) or manifest.get('schema')!=1 or manifest.get('base_commit')!=base_commit:
                raise DeltaError('Delta base differs from installed build')
            files=_validate(manifest.get('target'),target,kind,new_commit)
            changed=manifest.get('changed')
            if not isinstance(changed,list) or any(not isinstance(n,str) or n not in files for n in changed) or len(changed)!=len(set(changed)):
                raise DeltaError('Invalid delta file list')
            changed=set(changed)
            if set(by_name)!={'manifest.json',*('files/'+n for n in changed)}:
                raise DeltaError('Unexpected or missing delta files')
            if shutil.disk_usage(staged_root.parent).free < sum(row['size'] for row in files.values())+128*1024**2:
                raise DeltaError('Insufficient disk space to stage complete update')
            staged_root.mkdir();created=True
            for name,row in files.items():
                dest=staged_root.joinpath(*_path(name,target).parts)
                dest.parent.mkdir(parents=True,exist_ok=True)
                if name in changed:
                    info=by_name['files/'+name]
                    if info.file_size!=row['size'] or stat.S_IFMT(info.external_attr>>16) not in (0,stat.S_IFREG):
                        raise DeltaError('Invalid delta member')
                    stream=z.open(info)
                else:
                    path=_regular(old_root,name,target)
                    if path.stat().st_size!=row['size']:
                        raise DeltaError('Installed file size differs')
                    stream=path.open('rb')
                digest=hashlib.sha256()
                size=0
                with stream,dest.open('xb') as output:
                    for block in iter(lambda:stream.read(1024*1024),b''):
                        size+=len(block)
                        if size>row['size']:
                            raise DeltaError('Package file exceeded verified size')
                        digest.update(block);output.write(block)
                if size!=row['size'] or digest.hexdigest()!=row['sha256']:
                    raise DeltaError('Package file failed SHA-256 verification: '+name)
                dest.chmod(row['mode'])
    except (OSError,ValueError,KeyError,TypeError,zipfile.BadZipFile,RuntimeError) as exc:
        if created:
            shutil.rmtree(staged_root,ignore_errors=True)
        if isinstance(exc,DeltaError):raise
        raise DeltaError('Unable to reconstruct verified package') from exc
    return staged_root
