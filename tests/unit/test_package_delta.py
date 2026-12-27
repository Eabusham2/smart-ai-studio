import hashlib
from pathlib import Path
from zipfile import ZipFile
import pytest
from core.package_delta import inventory, create_delta, reconstruct, DeltaError

BASE='a'*40
NEXT='b'*40

def trees(tmp_path):
    old=tmp_path/'old';new=tmp_path/'new'
    for root in (old,new):
        (root/'runtime').mkdir(parents=True)
        (root/'runtime'/'base.bin').write_bytes(b'unchanged runtime'*400)
    (old/'app.py').write_text('old')
    (old/'removed.py').write_text('remove managed source')
    (old/'data').mkdir();(old/'data'/'personal.db').write_text('personal')
    (new/'app.py').write_text('new')
    # Base manifest must never include user files; record before adding them.
    return old,new

def fixture(tmp_path):
    old,new=trees(tmp_path)
    (old/'data'/'personal.db').unlink();(old/'data').rmdir()
    base=inventory(old,'Windows-x86_64','portable',BASE)
    (old/'data').mkdir();(old/'data'/'personal.db').write_text('personal')
    target=inventory(new,'Windows-x86_64','portable',NEXT)
    patch=tmp_path/'delta.zip'
    create_delta(base,target,new,patch)
    return old,new,base,target,patch

def test_delta_contains_changed_files_only_and_reconstructs_target(tmp_path):
    old,new,base,target,patch=fixture(tmp_path)
    with ZipFile(patch) as z:
        assert set(z.namelist())=={'manifest.json','files/app.py'}
    staged=tmp_path/'staged'
    reconstruct(patch,old,staged,'Windows-x86_64','portable',BASE,NEXT)
    assert inventory(staged,'Windows-x86_64','portable',NEXT)==target
    assert (old/'data'/'personal.db').read_text()=='personal'
    assert not (staged/'removed.py').exists()
    assert not (staged/'data').exists()

@pytest.mark.parametrize('fault',['tampered_base','tampered_payload','wrong_base','wrong_target','extra_entry','unsafe_entry'])
def test_delta_rejects_invalid_input_without_touching_install(tmp_path,fault):
    old,new,base,target,patch=fixture(tmp_path)
    if fault=='tampered_base':
        (old/'runtime'/'base.bin').write_bytes(b'bad native binary')
    if fault in ('tampered_payload','extra_entry','unsafe_entry'):
        with ZipFile(patch) as z:
            entries={k:z.read(k) for k in z.namelist()}
        if fault=='tampered_payload': entries['files/app.py']=b'bad'
        elif fault=='extra_entry': entries['files/runtime/base.bin']=b'bad'
        else: entries['../escape']=b'bad'
        with ZipFile(patch,'w') as z:
            for k,v in entries.items(): z.writestr(k,v)
    staged=tmp_path/'staged'
    with pytest.raises(DeltaError):
        reconstruct(patch,old,staged,'Windows-x86_64','portable','c'*40 if fault=='wrong_base' else BASE,'d'*40 if fault=='wrong_target' else NEXT)
    assert (old/'app.py').read_text()=='old'
    assert (old/'data'/'personal.db').read_text()=='personal'
    assert not staged.exists()

def test_delta_rejects_symlinked_unchanged_file(tmp_path):
    old,new,base,target,patch=fixture(tmp_path)
    outside=tmp_path/'outside';outside.write_bytes((old/'runtime'/'base.bin').read_bytes())
    (old/'runtime'/'base.bin').unlink();(old/'runtime'/'base.bin').symlink_to(outside)
    with pytest.raises(DeltaError):
        reconstruct(patch,old,tmp_path/'staged','Windows-x86_64','portable',BASE,NEXT)
