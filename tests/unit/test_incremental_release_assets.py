import json
import zipfile
from pathlib import Path
import pytest
from tools.build_incremental_packages import archive_reader, archive_inventory, emit_incremental_assets
from tools.verify_release_packages import file_record
from core.package_delta import reconstruct

TARGET='Windows-x86_64'
OLD='a'*40
NEW='b'*40

def package(root,commit,content):
    root.mkdir()
    files=[]
    for kind in ('portable','Setup'):
        name=f'SmartAI-{TARGET}-{kind}.zip'
        with zipfile.ZipFile(root/name,'w') as z:
            z.writestr('SmartAI-Windows/app.py',content)
            z.writestr('SmartAI-Windows/runtime/base.dll',b'X'*10240)
        files.append(file_record(root/name))
    receipt=dict(schema=1,target=TARGET,commit=commit,files=files)
    (root/f'SmartAI-{TARGET}.receipt.json').write_text(json.dumps(receipt))
    return receipt

def test_inventory_and_incremental_assets_keep_original_downloads(tmp_path):
    base=tmp_path/'base';new=tmp_path/'new'
    package(base,OLD,b'old')
    emit_incremental_assets(base,TARGET,OLD)
    package(new,NEW,b'new')
    emit_incremental_assets(new,TARGET,NEW,base_dir=base,base_commit=OLD)
    record=json.loads((new/f'SmartAI-{TARGET}.receipt.json').read_text())
    assert len(record['inventories'])==2
    assert len(record['incremental'])==2
    assert all((new/f'SmartAI-{TARGET}-{kind}.zip').is_file() for kind in ('portable','Setup'))
    patch=next(row for row in record['incremental'] if row['package_kind']=='portable')
    with zipfile.ZipFile(new/patch['name']) as z:
        assert set(z.namelist())=={'manifest.json','files/app.py'}
    with zipfile.ZipFile(base/f'SmartAI-{TARGET}-portable.zip') as z:
        z.extractall(tmp_path/'installed')
    reconstruct(new/patch['name'],tmp_path/'installed/SmartAI-Windows',tmp_path/'staged',TARGET,'portable',OLD,NEW)
    assert (tmp_path/'staged/app.py').read_bytes()==b'new'

def test_split_archive_inventory_without_rejoining_on_disk(tmp_path):
    from tools.build_release_package import split_large
    package(tmp_path/'new',NEW,b'new')
    root=tmp_path/'new'
    archive=root/f'SmartAI-{TARGET}-portable.zip'
    expected=archive_inventory(archive,TARGET,'portable',NEW)
    split_large(archive,limit=1000)
    assert not archive.exists()
    assert archive_inventory(archive,TARGET,'portable',NEW)==expected

def test_invalid_base_inventory_cannot_emit_delta(tmp_path):
    base=tmp_path/'base';new=tmp_path/'new'
    package(base,OLD,b'old');emit_incremental_assets(base,TARGET,OLD)
    inventory=next(base.glob('*.inventory.json.gz'))
    inventory.write_bytes(b'corrupt')
    package(new,NEW,b'new')
    emit_incremental_assets(new,TARGET,NEW,base_dir=base,base_commit=OLD)
    result=json.loads((new/f'SmartAI-{TARGET}.receipt.json').read_text())
    assert len(result['incremental'])==1
