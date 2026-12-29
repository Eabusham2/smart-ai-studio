from pathlib import Path
import subprocess
import pytest
from tools.fast_package import code_changes, overlay_code

def git(root,*args):
    return subprocess.check_output(['git','-C',str(root),*args],text=True).strip()

def repo(tmp_path):
    root=tmp_path/'repo';root.mkdir()
    git(root,'init','-q');git(root,'config','user.email','fixture@example.invalid');git(root,'config','user.name','Fixture')
    (root/'core').mkdir();(root/'core/example.py').write_text('old')
    (root/'core/removed.py').write_text('remove')
    (root/'requirements.txt').write_text('numpy==1')
    (root/'pyproject.toml').write_text('[project]\nversion = "1.2.3"\n')
    git(root,'add','.');git(root,'commit','-qm','base')
    return root,git(root,'rev-parse','HEAD')

def test_code_only_overlay_uses_current_tracked_source(tmp_path):
    root,base=repo(tmp_path)
    (root/'core/example.py').write_text('new')
    (root/'core/removed.py').unlink();(root/'core/new.py').write_text('added')
    (root/'pyproject.toml').write_text('[project]\nversion = "1.2.4"\n')
    git(root,'add','-A');git(root,'commit','-qm','UI change')
    changes=code_changes(root,base,git(root,'rev-parse','HEAD'))
    installed=tmp_path/'staged';(installed/'core').mkdir(parents=True)
    (installed/'core/removed.py').write_text('remove')
    (installed/'runtime').mkdir();(installed/'runtime/native.dll').write_bytes(b'unchanged binary')
    overlay_code(root,installed,changes)
    assert (installed/'core/example.py').read_text()=='new'
    assert (installed/'core/new.py').read_text()=='added'
    assert not (installed/'core/removed.py').exists()
    assert (installed/'runtime/native.dll').read_bytes()==b'unchanged binary'

@pytest.mark.parametrize('changed',['requirements.txt','core/gguf_image_runtime.py','bootstrap_runtime.py','tools/build_release_package.py','pyproject.toml'])
def test_non_code_only_input_rejects_reused_package(tmp_path,changed):
    root,base=repo(tmp_path)
    path=root/changed;path.parent.mkdir(exist_ok=True,parents=True);path.write_text('changed compiler or dependency input')
    git(root,'add','-A');git(root,'commit','-qm','runtime change')
    with pytest.raises(ValueError,match='full build'):
        code_changes(root,base,git(root,'rev-parse','HEAD'))

@pytest.mark.parametrize('fault',[None,'runtime_change','other_repo','failed_package','expired','missing','diverged','python_preview','changed_pin','changed_recipe'])
def test_package_reuse_gate_fails_closed(tmp_path,fault):
    import json,shutil,textwrap
    node=shutil.which('node')
    if not node:pytest.skip('Node required for gate')
    source=(Path(__file__).resolve().parents[2]/'.github/workflows/ci-build-release.yml').read_text()
    step=source.split('      - name: Detect reusable complete code-only package bases\n',1)[1].split('      - name: Detect reusable ordinary CUDA artifacts',1)[0]
    script=textwrap.dedent(step.split('script: |\n',1)[1])
    harness=r"""
const p=JSON.parse(require('fs').readFileSync(0,'utf8')),old='a'.repeat(40),head='b'.repeat(40),results={};
const core={setOutput:(k,v)=>results[k]=v,notice:()=>{}};
const context={repo:{owner:'owner',repo:'repo'},ref:'refs/heads/master',eventName:'push',sha:head,workflow:'CI',runId:42};
const jobsMethod=()=>{}, artifactsMethod=()=>{};
const targets=['Linux-x86_64','Windows-x86_64','macOS-arm64'];
const changed=(p.fault==='python_preview'||p.fault==='changed_pin')?'core/gguf_image_runtime.py':p.fault==='changed_recipe'?'.github/workflows/ci-build-release.yml':p.fault==='runtime_change'?'requirements.txt':'core/example.py';
const github={paginate:async(m)=>m===jobsMethod?targets.map((t,i)=>({name:`Portable and Setup (${t}, no models)`,conclusion:p.fault==='failed_package'&&i===0?'failure':'success'})):
targets.filter((t,i)=>!(p.fault==='missing'&&i===0)).map((t,i)=>({name:'SmartAI-ready-'+t,expired:p.fault==='expired'&&i===0,size_in_bytes:100,expires_at:'2999-01-01T00:00:00Z'})),
rest:{repos:{compareCommits:async()=>({data:{status:p.fault==='diverged'?'diverged':'ahead',files:[{status:'modified',filename:changed}]}}),
getContent:async({path,ref})=>({data:{type:'file',encoding:'base64',sha:'c'.repeat(40),content:Buffer.from(path.endsWith('.yml')&&ref===old?p.workflow.replaceAll('python tools/build_release_package.py --target','python tools/different.py --target'):path.endsWith('.yml')?p.workflow:ref===old&&p.fault==='changed_pin'?p.media.replace('400a53052b71177602590abfb33f8a39829d7d0a','12491bd9f1fc15281791723bdff13baab7fd6819'):p.media).toString('base64')}})},
actions:{listWorkflowRunsForRepo:async()=>({data:{workflow_runs:[{id:41,name:'CI',path:'.github/workflows/ci-build-release.yml',head_sha:old,head_branch:'main',head_repository:{full_name:p.fault==='other_repo'?'fork/repo':'owner/repo'}}]}}),listJobsForWorkflowRun:jobsMethod,listWorkflowRunArtifacts:artifactsMethod}}};
(async()=>{await (new Function('github','context','core','require',`return (async()=>{${p.script}})()`))(github,context,core,require);console.log(JSON.stringify(results));})().catch(e=>{console.error(e);process.exit(1)});
"""
    path=tmp_path/'gate.js';path.write_text(harness)
    result=subprocess.run([node,str(path)],input=json.dumps(dict(script=script,fault=fault,workflow=source,media=(Path(__file__).resolve().parents[2]/'core/gguf_image_runtime.py').read_text())),capture_output=True,text=True,check=True)
    assert json.loads(result.stdout)['package_base_run_id']==('41' if fault in (None,'python_preview') else '')

def test_media_ast_fingerprint_retains_old_empty_field_semantics():
    import ast
    from tools.ci_reuse_contract import _stable_ast_dump
    node = ast.parse("def f(x):\n    pass\n")
    expected = ("Module(body=[FunctionDef(name='f', args=arguments(posonlyargs=[], "
                "args=[arg(arg='x')], kwonlyargs=[], kw_defaults=[], defaults=[]), "
                "body=[Pass()], decorator_list=[])], type_ignores=[])")
    assert _stable_ast_dump(node) == expected
    if hasattr(node.body[0], 'type_params'):
        node.body[0].type_params = [ast.Name(id='T', ctx=ast.Load())]
        assert _stable_ast_dump(node) != expected


def test_media_fingerprint_covers_native_pins_and_probe_but_not_app_generation():
    from tools.ci_reuse_contract import media_fingerprint
    source = (Path(__file__).resolve().parents[2] / 'core/gguf_image_runtime.py').read_text()
    assert media_fingerprint(source) == media_fingerprint(source.replace(
        'Generate and decode real pixels, then atomically publish the result.',
        'Updated application generation implementation.'))
    # Compiler pins and probe code are not excluded.
    assert media_fingerprint(source) != media_fingerprint(source.replace(
        '400a53052b71177602590abfb33f8a39829d7d0a', '12491bd9f1fc15281791723bdff13baab7fd6819'))
    assert media_fingerprint(source) != media_fingerprint(source.replace(
        'The native media executable reports a different publisher revision.',
        'Different probe message.'))
    with pytest.raises(ValueError, match='active by default'):
        media_fingerprint(source.replace('preview_poll=None', 'preview_poll=True'))
    with pytest.raises(ValueError, match='affects compiler probe'):
        media_fingerprint(source.replace('preview_poll()', 'preview_poll(1)'))


def test_package_recipe_fingerprint_is_independent_of_preflight_but_not_build():
    from tools.ci_reuse_contract import package_recipe_fingerprint
    source = (Path(__file__).resolve().parents[2] / '.github/workflows/ci-build-release.yml').read_text()
    assert package_recipe_fingerprint(source) == package_recipe_fingerprint(
        source.replace('Detect reusable ordinary CUDA artifacts', 'New scheduling label'))
    assert package_recipe_fingerprint(source) != package_recipe_fingerprint(
        source.replace('python tools/build_release_package.py --target', 'python tools/changed_builder.py --target'))
    with pytest.raises(ValueError,match='Global build environment'):
        package_recipe_fingerprint(source.replace('jobs:\n','env:\n  CHANGED: 1\njobs:\n',1))


def test_only_deliberately_retired_unbundled_root_scripts_are_ignored(tmp_path):
    root, _ = repo(tmp_path)
    (root/"run_master.py").write_text("legacy")
    git(root,"add","-A");git(root,"commit","-qm","old standalone")
    base=git(root,"rev-parse","HEAD")
    (root/"run_master.py").unlink()
    git(root,"add","-A");git(root,"commit","-qm","retire standalone")
    assert code_changes(root,base,git(root,"rev-parse","HEAD")) == []
    base=git(root,"rev-parse","HEAD")
    (root/"run_master.py").write_text("new code")
    git(root,"add","-A");git(root,"commit","-qm","reintroduced root")
    with pytest.raises(ValueError,match="full build"):
        code_changes(root,base,git(root,"rev-parse","HEAD"))


def test_only_deleted_retired_feature_audit_is_not_packaged(tmp_path):
    root, _ = repo(tmp_path)
    p=root/'.github/workflows/feature-audit.yml';p.parent.mkdir(parents=True,exist_ok=True);p.write_text('old audit')
    git(root,'add','-A');git(root,'commit','-qm','legacy audit')
    base=git(root,'rev-parse','HEAD')
    p.unlink();git(root,'add','-A');git(root,'commit','-qm','retire audit')
    head=git(root,'rev-parse','HEAD')
    assert code_changes(root,base,head)==[]
    p.write_text('different workflow');git(root,'add','-A');git(root,'commit','-qm','other workflow')
    with pytest.raises(ValueError,match='full build'):
        code_changes(root,head,git(root,'rev-parse','HEAD'))


def test_xe_only_compiler_input_equivalence_does_not_ignore_unknown_changes():
    from tools.ci_reuse_contract import unaffected_builder_fingerprint, unaffected_media_fingerprint, media_fingerprint
    root = Path(__file__).resolve().parents[2]
    builder = (root/"tools/build_gguf_media_runtime.py").read_text()
    media = (root/"core/gguf_image_runtime.py").read_text()
    assert unaffected_builder_fingerprint(builder) == "28957bd4e20549c0178303721a236d6f6b81ac2c8121108b58d7cebb2e6e7110"
    assert unaffected_media_fingerprint(media) == "30aa06c633c5537140423cb34bd6a6fd9682853b8a7fd5faae65d5d2ca5a1623"
    assert unaffected_builder_fingerprint(builder.replace("-DSD_WEBP=OFF", "-DSD_WEBP=ON")) != unaffected_builder_fingerprint(builder)
    assert unaffected_media_fingerprint(media.replace("400a53052b71177602590abfb33f8a39829d7d0a",
                                                       "0000000000000000000000000000000000000000")) != unaffected_media_fingerprint(media)
    # Full package contract is still strict; never use the exception to reuse
    # the previous Vulkan binaries.
    assert media_fingerprint(media) != unaffected_media_fingerprint(media)


@pytest.mark.parametrize('split,force_zip64',[(False,False),(True,False),(False,True)])
def test_reuse_zip_members_preserves_actual_tree_and_compressed_bytes(tmp_path,monkeypatch,capsys,split,force_zip64):
    import struct,zipfile
    from tools import build_release_package as builder
    from tools.fast_package import _extract,_archive_reusing_members
    from tools.build_incremental_packages import archive_reader
    target='Linux-x86_64'
    if force_zip64:monkeypatch.setattr(zipfile,'ZIP64_LIMIT',2048)
    root=tmp_path/'original'/'SmartAI-Linux';root.mkdir(parents=True)
    (root/'unchanged.bin').write_bytes(bytes(range(256))*100)
    (root/'unchanged.bin').chmod(0o755)
    (root/'change.py').write_text('old!')
    (root/'removed.py').write_text('remove')
    (root/'é.py').write_text('unicode')
    base=tmp_path/'base.zip';builder.archive_tree(root,base)
    if split:builder.split_large(base,limit=200)
    def compressed(archive,name):
        info=archive.getinfo(name);archive.fp.seek(info.header_offset)
        header=archive.fp.read(30);sizes=struct.unpack('<4s5H3I2H',header)[-2:]
        archive.fp.seek(sum(sizes),1);return archive.fp.read(info.compress_size)
    digests={}
    staged=_extract(base,tmp_path/'staged',target,digests=digests)
    (staged/'change.py').write_text('new!')  # same byte length as old, still changed
    (staged/'removed.py').unlink()
    (staged/'added.py').write_text('added')
    (staged/'unchanged.bin').chmod(0o700)  # compressed data can be reused; mode must be current
    out=tmp_path/'out.zip'
    _archive_reusing_members(staged,out,base,digests,target)
    assert 'ZIP_MEMBER_REUSE Linux-x86_64: 2 unchanged, 2 new/changed' in capsys.readouterr().out
    with archive_reader(base) as old,zipfile.ZipFile(out) as new:
        assert new.testzip() is None
        assert set(new.namelist())=={'SmartAI-Linux/'+p.name for p in staged.iterdir()}
        for p in staged.iterdir():assert new.read('SmartAI-Linux/'+p.name)==p.read_bytes()
        name='SmartAI-Linux/unchanged.bin'
        assert compressed(old,name)==compressed(new,name)
        assert new.getinfo(name).external_attr>>16 & 0o777 == 0o700
        assert new.read('SmartAI-Linux/é.py')==b'unicode'


@pytest.mark.parametrize('length',[8,9,16,17,128])
def test_single_pass_split_matches_canonical_parts_and_manifest(tmp_path,length):
    from tools import build_release_package as builder
    from tools.fast_package import _split_archive_once
    a=tmp_path/'normal';a.mkdir();b=tmp_path/'fast';b.mkdir()
    data=bytes(range(length));(a/'test.zip').write_bytes(data);(b/'test.zip').write_bytes(data)
    old=builder.split_large(a/'test.zip',limit=8)
    new=_split_archive_once(b/'test.zip',limit=8)
    assert [p.name for p in old]==[p.name for p in new]
    assert [p.read_bytes() for p in old]==[p.read_bytes() for p in new]
