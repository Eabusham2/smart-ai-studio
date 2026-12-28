"""Execute the actual recurrent CI provenance gate with synthetic GitHub metadata."""
from pathlib import Path
import base64
import json
import shutil
import subprocess
import textwrap
import pytest

WORKFLOW = Path(__file__).resolve().parents[2] / '.github/workflows/ci-build-release.yml'

@pytest.mark.parametrize('fault', [None, 'changed_packager_only', 'changed_tools', 'changed_media', 'changed_job', 'missing_artifact', 'failed_job', 'expired_artifact', 'different_repo', 'diverged'])
def test_recurrent_artifacts_are_reused_only_with_exact_provenance(tmp_path, fault):
    node = shutil.which('node')
    if not node:
        pytest.skip('Node is required to execute GitHub Actions provenance logic')
    source = WORKFLOW.read_text()
    step = source.split('      - name: Detect reusable recurrent compile artifacts\n', 1)[1].split('\n  test:', 1)[0]
    script = textwrap.dedent(step.split('script: |\n', 1)[1])
    targets = ['Linux-x86_64', 'Windows-x86_64', 'macOS-arm64']
    names = [f'SmartAI-depth-{target}-{kind}' for target in targets for kind in ['gguf','prism','bitnet','strata']]
    names += [f'SmartAI-recurrent-media-{target}' for target in targets]
    names += [f'SmartAI-recurrent-media-{kind}-{target}' for target in targets[:2] for kind in ['gpu','cuda']]
    jobs = [f'Compile Pro Worker ({target}, {kind}, no models)' for target in targets for kind in ['gguf','prism','bitnet','strata']]
    jobs += [f'Compile Pro Media Worker ({target}, no models)' for target in targets]
    data = {'fault': fault, 'source': source, 'jobs': jobs, 'names': names, 'media': (WORKFLOW.parents[2] / 'core/gguf_image_runtime.py').read_text()}
    harness = r'''
const p=JSON.parse(process.argv[2]); const outputs={}; const old='b'.repeat(40),head='a'.repeat(40);
const core={setOutput:(k,v)=>outputs[k]=v,notice:()=>{}};
const context={repo:{owner:'owner',repo:'repo'},eventName:'push',ref:'refs/heads/master',sha:head,runId:42,workflow:'CI'};
const jobsMethod=()=>{},artifactsMethod=()=>{};
const github={paginate:async(method)=>method===jobsMethod ? p.jobs.map((name,i)=>({name,conclusion:p.fault==='failed_job'&&i===0?'failure':'success'})) : p.names.filter((name,i)=>!(p.fault==='missing_artifact'&&i===0)).map((name,i)=>({name,expired:p.fault==='expired_artifact'&&i===0,expires_at:'2999-01-01T00:00:00Z',size_in_bytes:100})),rest:{repos:{getContent:async({path,ref})=>({data:{type:'file',encoding:'base64',sha:'c'.repeat(40),content:Buffer.from(ref===old&&p.fault==='changed_job'?p.source.replace('--output "recurrent-release','--output "different-release'):p.source).toString('base64')}}),getCommit:async({ref})=>({data:{commit:{tree:{sha:ref===old?'oldroot':'newroot'}}}}),compareCommits:async()=>({data:{status:p.fault==='diverged'?'diverged':'ahead'}})},git:{getBlob:async({file_sha})=>({data:{sha:file_sha,encoding:'base64',content:Buffer.from(file_sha==='d'.repeat(40)?p.media.replace('400a53052b71177602590abfb33f8a39829d7d0a','12491bd9f1fc15281791723bdff13baab7fd6819'):p.media).toString('base64')}}),getTree:async({tree_sha})=>({data:{tree:tree_sha.endsWith('root')?[{path:'tools',type:'tree',sha:tree_sha==='oldroot'?'d'.repeat(40):'e'.repeat(40)},{path:'core',type:'tree',sha:tree_sha==='oldroot'?'oldcore':'newcore'}]:/^[de]{40}$/.test(tree_sha)?[{path:'build_release_package.py',type:'blob',mode:'100644',sha:tree_sha[0]==='d'&&p.fault==='changed_packager_only'?'1'.repeat(40):'2'.repeat(40)},{path:'native_depth',type:'tree',mode:'040000',sha:tree_sha[0]==='d'&&p.fault==='changed_tools'?'3'.repeat(40):'4'.repeat(40)}]:[{path:'gguf_image_runtime.py',type:'blob',sha:tree_sha==='oldcore'&&p.fault==='changed_media'?'d'.repeat(40):'f'.repeat(40)}]}})},actions:{listWorkflowRunsForRepo:async()=>({data:{workflow_runs:[{id:41,name:'CI',path:'.github/workflows/ci-build-release.yml',head_sha:old,head_branch:'main',head_repository:{full_name:p.fault==='different_repo'?'fork/repo':'owner/repo'}}]}}),listJobsForWorkflowRun:jobsMethod,listWorkflowRunArtifacts:artifactsMethod}}};
(async()=>{await (new Function('github','context','core','require',`return (async()=>{${p.script}})()`))(github,context,core,require);console.log(JSON.stringify(outputs));})().catch(e=>{console.error(e);process.exit(1)});
'''
    data['script'] = script
    path = tmp_path / 'gate.js'; path.write_text(harness)
    result = subprocess.run([node, str(path), json.dumps(data)], capture_output=True, text=True, check=True)
    assert json.loads(result.stdout)['recurrent_reuse_run_id'] == ('41' if fault in (None, 'changed_packager_only') else '')
