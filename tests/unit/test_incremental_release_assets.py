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


def _prepared_fast_fixture(tmp_path):
    import hashlib
    from tools.fast_package import _extract,_archive_reusing_members,_split_archive_once,write_inventory_cache
    from tools.build_release_package import archive_tree
    root=tmp_path/'release';root.mkdir();previous=tmp_path/'previous';previous.mkdir()
    source=tmp_path/'original'/'SmartAI-Windows';source.mkdir(parents=True)
    (source/'app.py').write_bytes(b'old app')
    (source/'runtime.bin').write_bytes(bytes(range(256))*4096)
    (source/'removed.py').write_bytes(b'old feature')
    outputs=[];inventories={};actual={}
    for kind,label in [('portable','portable'),('setup','Setup')]:
        name=f'SmartAI-{TARGET}-{label}.zip'
        archive_tree(source,previous/name)
        digests={};app=_extract(previous/name,tmp_path/label,TARGET,digests=digests)
        (app/'app.py').write_bytes(b'new app')
        (app/'extra.py').write_bytes(b'extra')
        (app/'removed.py').unlink()
        inventories[kind]=_archive_reusing_members(app,root/name,previous/name,digests,TARGET)
        actual[kind]=archive_inventory(root/name,TARGET,kind,NEW)
        if kind=='portable':outputs+=_split_archive_once(root/name,limit=1000)
        else:outputs.append(root/name)
    receipt=root/f'SmartAI-{TARGET}.receipt.json'
    receipt.write_text(json.dumps(dict(schema=1,target=TARGET,commit=NEW,files=[file_record(p) for p in outputs])))
    cache=tmp_path/'cache';write_inventory_cache(cache,receipt,TARGET,NEW,inventories)
    return root,cache,receipt,actual


def test_same_job_inventory_cache_matches_archive_without_reinflation(tmp_path,monkeypatch):
    import gzip
    from tools import build_incremental_packages as incremental
    root,cache,receipt,expected=_prepared_fast_fixture(tmp_path)
    assert incremental.prepared_inventory_cache(cache,root,TARGET,NEW)==expected
    monkeypatch.setattr(incremental,'archive_inventory',lambda *a,**k:pytest.fail('Verified same-job archive must not be inflated again'))
    incremental.emit_incremental_assets(root,TARGET,NEW,inventory_cache=cache)
    record=json.loads(receipt.read_text())
    assert 'inventory_cache_sha256' not in record
    for item in record['inventories']:
        with gzip.open(root/item['name'],'rb') as source:assert json.load(source)==expected[item['package_kind']]


@pytest.mark.parametrize('fault',['cache_tamper','receipt_change','crc_mismatch'])
def test_invalid_cache_falls_back_to_real_archive_scan(tmp_path,monkeypatch,fault):
    import gzip
    from tools import build_incremental_packages as incremental
    root,cache,receipt,expected=_prepared_fast_fixture(tmp_path)
    cache_path=cache/f'{TARGET}.json.gz'
    if fault=='receipt_change':
        record=json.loads(receipt.read_text());record['files'][0]['sha256']='d'*64;receipt.write_text(json.dumps(record))
    else:
        with gzip.open(cache_path,'rb') as source:payload=json.load(source)
        key=next(iter(payload['inventories']['portable']['crcs']))
        payload['inventories']['portable']['crcs'][key]^=1
        with gzip.open(cache_path,'wb') as out:out.write(json.dumps(payload).encode())
        if fault=='crc_mismatch':
            record=json.loads(receipt.read_text());record['inventory_cache_sha256']=file_record(cache_path)['sha256'];receipt.write_text(json.dumps(record))
    # Even if a locally modified cache is rebound, CRC mismatch falls back.
    assert incremental.prepared_inventory_cache(cache,root,TARGET,NEW)=={}
    original=incremental.archive_inventory;calls=[]
    def observed(*args,**kwargs):calls.append(args[2]);return original(*args,**kwargs)
    monkeypatch.setattr(incremental,'archive_inventory',observed)
    incremental.emit_incremental_assets(root,TARGET,NEW,inventory_cache=cache)
    assert calls==['portable','setup']
    assert 'inventory_cache_sha256' not in json.loads(receipt.read_text())


def test_previous_inventory_metadata_downloads_in_one_checked_batch(tmp_path,monkeypatch):
    import subprocess
    from tools import build_incremental_packages as incremental
    base=tmp_path/'base';package(base,OLD,b'old');emit_incremental_assets(base,TARGET,OLD)
    wanted=[f'SmartAI-{TARGET}.receipt.json',*(f'SmartAI-{TARGET}-{kind}.inventory.json.gz' for kind in ('portable','setup'))]
    assets=[{**file_record(base/name),'digest':'sha256:'+file_record(base/name)['sha256']} for name in wanted]
    monkeypatch.setenv('GITHUB_REPOSITORY','Eabusham2/smart-ai-studio')
    def api(command,**kwargs):
        path=command[-1]
        if path.endswith('releases/latest'):return json.dumps({'tag_name':'v1','draft':False,'prerelease':False,'assets':assets})
        if path.endswith('git/ref/tags/v1'):return json.dumps({'object':{'type':'commit','sha':OLD}})
        if '/compare/' in path:return json.dumps({'status':'ahead'})
        raise AssertionError(command)
    downloads=[]
    def download(command,**kwargs):
        import shutil
        downloads.append(command)
        directory=Path(command[command.index('--dir')+1]);patterns=[command[i+1] for i,x in enumerate(command) if x=='--pattern']
        assert patterns==wanted
        for name in patterns:shutil.copy2(base/name,directory/name)
    monkeypatch.setattr(subprocess,'check_output',api);monkeypatch.setattr(subprocess,'run',download)
    dest=tmp_path/'download';dest.mkdir()
    assert incremental.fetch_base(TARGET,NEW,dest)==OLD and len(downloads)==1
    assets[-1]['digest']='sha256:'+'0'*64
    assert incremental.fetch_base(TARGET,NEW,dest) is None
