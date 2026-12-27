"""Generate version-pinned helpers from hash-verified split package parts."""
import argparse
import json
from pathlib import Path
import re

from tools.portable_download import write_linux_downloader, write_windows_downloader
from tools.verify_release_packages import TARGETS,file_record,verify


def prepare(root,commit,tag,repository):
    root=Path(root)
    if not re.fullmatch(r'v[0-9][A-Za-z0-9_.+-]*',tag):
        raise ValueError('A fixed release tag is required')
    for target in TARGETS:
        path=root/f'SmartAI-{target}.receipt.json'
        receipt=json.loads(path.read_text())
        if receipt.get('target')!=target or receipt.get('commit')!=commit or receipt.get('schema')!=1:raise ValueError('Wrong package identity')
        rows={}
        for row in receipt['files']:
            name=row['name']
            if not re.fullmatch(r'[A-Za-z0-9_.-]+',name) or name in ('.','..') or name in rows:raise ValueError('Unsafe package row')
            f=root/name
            if not f.is_file() or f.is_symlink() or file_record(f)!=row:raise ValueError('Original package hash mismatch: '+name)
            rows[name]=row
        if target.startswith('macOS'):continue
        for label in ('portable','Setup'):
            archive=f'SmartAI-{target}-{label}.zip'
            metadata=archive+'.parts.json'
            if metadata not in rows:continue
            manifest=json.loads((root/metadata).read_text())
            if manifest.get('archive')!=archive or not manifest.get('parts'):raise ValueError('Malformed split package')
            for i,part in enumerate(manifest['parts']):
                if part['name']!=archive+f'.part{i:03d}' or rows.get(part['name'])!=part:raise ValueError('Original split part not in receipt')
            make=write_linux_downloader if target.startswith('Linux') else write_windows_downloader
            helper=make(root/metadata,root,repository=repository,tag=tag)
            rows[helper.name]=file_record(helper)
        receipt['files']=list(rows.values())
        path.write_text(json.dumps(receipt,indent=2)+'\n')
    return verify(root,commit,require_cuda=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root');parser.add_argument('--commit',required=True);parser.add_argument('--tag',required=True);parser.add_argument('--repository',required=True)
    args=parser.parse_args();prepare(args.root,args.commit,args.tag,args.repository)
