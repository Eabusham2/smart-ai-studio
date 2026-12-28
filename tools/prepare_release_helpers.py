"""Generate version-pinned helpers from hash-verified split package parts."""
import argparse
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from tools.portable_download import write_linux_downloader, write_windows_downloader
from tools.verify_release_packages import TARGETS, _verify, file_record


def prepare(root,commit,tag,repository,*,targets=TARGETS):
    root=Path(root)
    if not re.fullmatch(r'v[0-9][A-Za-z0-9_.+-]*',tag):
        raise ValueError('A fixed release tag is required')

    def rewrite_helpers(root,target,path,receipt,split_helpers):
        rows={row['name']:row for row in receipt['files']}
        make=write_linux_downloader if target.startswith('Linux') else write_windows_downloader
        # Verify every original asset before replacing its helper. Stage new
        # helpers and their receipt before swapping them into the release set.
        with TemporaryDirectory(dir=root.resolve().parent) as directory:
            staging=Path(directory)
            updates=[]
            for metadata,expected_helper in split_helpers:
                helper=make(root/metadata,staging,repository=repository,tag=tag)
                if helper.name!=expected_helper:
                    raise RuntimeError('Unexpected generated downloader name: '+helper.name)
                row=file_record(helper)
                rows[helper.name]=row
                updates.append(row)
            receipt['files']=list(rows.values())
            staged_receipt=staging/path.name
            staged_receipt.write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
            updates.append(file_record(staged_receipt))
            for row in updates:
                (staging/row['name']).replace(root/row['name'])
            return updates

    return _verify(root,commit,require_cuda=True,targets=targets,
                   rewrite_helpers=rewrite_helpers)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root');parser.add_argument('--commit',required=True);parser.add_argument('--tag',required=True);parser.add_argument('--repository',required=True)
    parser.add_argument('--target',action='append',choices=TARGETS)
    parser.add_argument('--manifest')
    args=parser.parse_args()
    assets=prepare(args.root,args.commit,args.tag,args.repository,targets=args.target or TARGETS)
    if args.manifest:
        Path(args.manifest).write_text(json.dumps({'schema':1,'commit':args.commit,'assets':assets},indent=2)+'\n',encoding='utf-8')
