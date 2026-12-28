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

@pytest.mark.parametrize('fault',[None,'runtime_change','other_repo','failed_package','expired','missing','diverged'])
def test_package_reuse_gate_fails_closed(tmp_path,fault):
    import json,shutil,textwrap
    node=shutil.which('node')
    if not node:pytest.skip('Node required for gate')
    source=(Path(__file__).resolve().parents[2]/'.github/workflows/ci-build-release.yml').read_text()
    step=source.split('      - name: Detect reusable complete code-only package bases\n',1)[1].split('      - name: Detect reusable ordinary CUDA artifacts',1)[0]
    script=textwrap.dedent(step.split('script: |\n',1)[1])
    harness=r"""
const p=JSON.parse(process.argv[2]),old='a'.repeat(40),head='b'.repeat(40),results={};
const core={setOutput:(k,v)=>results[k]=v,notice:()=>{}};
const context={repo:{owner:'owner',repo:'repo'},ref:'refs/heads/main',eventName:'push',sha:head,workflow:'CI',runId:42};
const jobsMethod=()=>{}, artifactsMethod=()=>{};
const targets=['Linux-x86_64','Windows-x86_64','macOS-arm64'];
const github={paginate:async(m)=>m===jobsMethod?targets.map((t,i)=>({name:`Portable and Setup (${t}, no models)`,conclusion:p.fault==='failed_package'&&i===0?'failure':'success'})):
targets.filter((t,i)=>!(p.fault==='missing'&&i===0)).map((t,i)=>({name:'SmartAI-ready-'+t,expired:p.fault==='expired'&&i===0,size_in_bytes:100,expires_at:'2999-01-01T00:00:00Z'})),
rest:{repos:{compareCommits:async()=>({data:{status:p.fault==='diverged'?'diverged':'ahead',files:[{status:'modified',filename:p.fault==='runtime_change'?'requirements.txt':'core/example.py'}]}})},
actions:{listWorkflowRunsForRepo:async()=>({data:{workflow_runs:[{id:41,name:'CI',path:'.github/workflows/ci-build-release.yml',head_sha:old,head_branch:'main',head_repository:{full_name:p.fault==='other_repo'?'fork/repo':'owner/repo'}}]}}),listJobsForWorkflowRun:jobsMethod,listWorkflowRunArtifacts:artifactsMethod}}};
(async()=>{await (new Function('github','context','core',`return (async()=>{${p.script}})()`))(github,context,core);console.log(JSON.stringify(results));})().catch(e=>{console.error(e);process.exit(1)});
"""
    path=tmp_path/'gate.js';path.write_text(harness)
    result=subprocess.run([node,str(path),json.dumps(dict(script=script,fault=fault))],capture_output=True,text=True,check=True)
    assert json.loads(result.stdout)['package_base_run_id']==('41' if fault is None else '')
