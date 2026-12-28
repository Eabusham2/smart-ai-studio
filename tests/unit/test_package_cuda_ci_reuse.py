"""Run the ordinary CUDA provenance gate against synthetic GitHub responses."""
from pathlib import Path
import json
import shutil
import subprocess
import textwrap
import pytest

WORKFLOW = Path(__file__).resolve().parents[2] / '.github/workflows/ci-build-release.yml'

@pytest.mark.parametrize('fault', [None, 'changed_input', 'changed_job', 'failed_job', 'missing', 'expired', 'duplicate', 'fork', 'diverged'])
def test_cuda_reuse_requires_verified_inputs_and_all_artifacts(tmp_path, fault):
    node = shutil.which('node')
    if not node:
        pytest.skip('Node required for workflow gate')
    source = WORKFLOW.read_text()
    assert '      - name: Detect reusable ordinary CUDA artifacts\n' in source
    step = source.split('      - name: Detect reusable ordinary CUDA artifacts\n', 1)[1].split('      - name: Detect reusable recurrent compile artifacts', 1)[0]
    script = textwrap.dedent(step.split('script: |\n', 1)[1])
    names = [f'SmartAI-package-cuda-{target}-{component}' for target in ['Windows-x86_64','Linux-x86_64'] for component in ['media','wheels']]
    jobs = [f'Compile Package CUDA ({target}, {component}, no models)' for target in ['Windows-x86_64','Linux-x86_64'] for component in ['media','wheels']]
    harness = r"""
const p=JSON.parse(process.argv[2]), old='b'.repeat(40), head='a'.repeat(40), outputs={};
const core={setOutput:(k,v)=>outputs[k]=v,notice:()=>{}};
const context={repo:{owner:'owner',repo:'repo'},eventName:'push',ref:'refs/heads/master',sha:head,runId:42,workflow:'CI'};
const jobsMethod=()=>{}, artifactsMethod=()=>{};
const github={paginate:async(method)=>method===jobsMethod?p.jobs.map((name,i)=>({name,conclusion:p.fault==='failed_job'&&i===0?'failure':'success'})):
 p.names.filter((name,i)=>!(p.fault==='missing'&&i===0)).concat(p.fault==='duplicate'?[p.names[0]]:[]).map((name,i)=>({name,expired:p.fault==='expired'&&i===0,expires_at:'2999-01-01T00:00:00Z',size_in_bytes:100})),
 rest:{repos:{getContent:async({path,ref})=>({data:{type:'file',encoding:'base64',sha:ref===old&&p.fault==='changed_input'&&path==='packaging/python-runtimes.json'?'d'.repeat(40):'c'.repeat(40),content:Buffer.from(ref===old&&p.fault==='changed_job'?p.source.replace('--cuda-wheelhouses-only','--different-build'):p.source).toString('base64')}}),compareCommits:async()=>({data:{status:p.fault==='diverged'?'diverged':'ahead'}})},
 actions:{listWorkflowRunsForRepo:async()=>({data:{workflow_runs:[{id:41,name:'CI',path:'.github/workflows/ci-build-release.yml',head_sha:old,head_branch:'main',head_repository:{full_name:p.fault==='fork'?'fork/repo':'owner/repo'}}]}}),listJobsForWorkflowRun:jobsMethod,listWorkflowRunArtifacts:artifactsMethod}}};
(async()=>{await (new Function('github','context','core',`return (async()=>{${p.script}})()`))(github,context,core);console.log(JSON.stringify(outputs));})().catch(e=>{console.error(e);process.exit(1)});
"""
    path=tmp_path/'gate.js';path.write_text(harness)
    result=subprocess.run([node,str(path),json.dumps(dict(source=source,script=script,names=names,jobs=jobs,fault=fault))],capture_output=True,text=True,check=True)
    assert json.loads(result.stdout)['cuda_reuse_run_id'] == ('41' if fault is None else '')
