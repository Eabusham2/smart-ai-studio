"""Execute the independent Pro worker CI provenance gate using synthetic GitHub metadata."""
from pathlib import Path
import json
import shutil
import subprocess
import textwrap
import pytest

WORKFLOW = Path(__file__).resolve().parents[2] / '.github/workflows/ci-build-release.yml'

@pytest.mark.parametrize('fault,expected', [
    (None, ('41','41')), ('split_runs', ('40','41')),
    ('changed_packager_only', ('41','41')), ('changed_text', ('','')),
    ('changed_media', ('41','')), ('changed_job', ('','41')),
    ('missing_artifact', ('','41')), ('failed_job', ('','41')),
    ('expired_artifact', ('','41')), ('different_repo', ('','')), ('diverged', ('','')),
])
def test_recurrent_artifacts_are_reused_only_with_exact_provenance(tmp_path,fault,expected):
    node=shutil.which('node')
    if not node: pytest.skip('Node is required to execute GitHub Actions provenance logic')
    source=WORKFLOW.read_text()
    step=source.split('      - name: Detect reusable recurrent compile artifacts\n',1)[1].split('\n  test:',1)[0]
    script=textwrap.dedent(step.split('script: |\n',1)[1])
    targets=['Linux-x86_64','Windows-x86_64','macOS-arm64']; kinds=['gguf','prism','bitnet','strata']
    text_names=[f'SmartAI-depth-{t}-{k}' for t in targets for k in kinds]
    media_names=[f'SmartAI-recurrent-media-{t}' for t in targets]+[f'SmartAI-recurrent-media-{k}-{t}' for t in targets[:2] for k in ['gpu','cuda']]
    text_jobs=[f'Compile Pro Worker ({t}, {k}, no models)' for t in targets for k in kinds]
    media_jobs=[f'Compile Pro Media Worker ({t}, no models)' for t in targets]
    data={'fault':fault,'source':source,'script':script,'text_names':text_names,'media_names':media_names,'text_jobs':text_jobs,'media_jobs':media_jobs}
    harness=r'''
const p=JSON.parse(require('fs').readFileSync(process.argv[2],'utf8')),outputs={},head='a'.repeat(40),old='b'.repeat(40),earlier='c'.repeat(40);
const core={setOutput:(k,v)=>outputs[k]=v,notice:()=>{}};
const context={repo:{owner:'owner',repo:'repo'},eventName:'push',ref:'refs/heads/master',sha:head,runId:42,workflow:'CI'};
const jobsMethod=()=>{},artifactsMethod=()=>{};
const sha=(i)=>i.toString(16).padStart(40,'0'); const blob=(path,i)=>({path,type:'blob',mode:'100644',sha:sha(i)});const tree=(path,id)=>({path,type:'tree',mode:'040000',sha:id});
const names=['build_worker.py','patch_runtime.py','recurrent-depth.h','patch_vision.py','vision-depth.h','bitnet-tile.h','patch_strata.py','build_media_worker.py','patch_media_runtime.py','media-depth.hpp'];
const fake={rest:{repos:{getContent:async({ref})=>({data:{type:'file',encoding:'base64',content:Buffer.from(ref!==head&&p.fault==='changed_job'?p.source.replace('--output "recurrent-release','--output "different-release'):p.source).toString('base64')}}),getCommit:async({ref})=>({data:{commit:{tree:{sha:ref}}}}),compareCommits:async()=>({data:{status:p.fault==='diverged'?'diverged':'ahead'}})},git:{getTree:async({tree_sha:s})=>({data:{tree:[head,old,earlier].includes(s)?[tree('tools',s+'tools'),tree('core',s+'core')]:s.endsWith('tools')?[tree('native_depth',s+'depth'),blob('build_gguf_media_runtime.py',1),blob('provision_spirv_headers.py',2),blob('build_release_package.py',s.startsWith('b')&&p.fault==='changed_packager_only'?3:4)]:s.endsWith('depth')?names.map((n,i)=>blob(n,i===0&&s.startsWith('b')&&p.fault==='changed_text'?50:i===8&&((s.startsWith('b')&&p.fault==='changed_media')||(s.startsWith('c')&&p.fault==='split_runs'))?51:i+10)):[blob('gguf_image_runtime.py',5)]}}),getBlob:async({file_sha})=>({data:{sha:file_sha,encoding:'base64',content:Buffer.from(file_sha).toString('base64')}})},actions:{listWorkflowRunsForRepo:async()=>({data:{workflow_runs:[{id:41,name:'CI',path:'.github/workflows/ci-build-release.yml',head_sha:old,head_branch:'main',head_repository:{full_name:p.fault==='different_repo'?'fork/repo':'owner/repo'}},...(p.fault==='split_runs'?[{id:40,name:'CI',path:'.github/workflows/ci-build-release.yml',head_sha:earlier,head_branch:'master',head_repository:{full_name:'owner/repo'}}]:[])]}}),listJobsForWorkflowRun:jobsMethod,listWorkflowRunArtifacts:artifactsMethod}},paginate:async(method,{run_id})=>{
 if(method===jobsMethod)return [...p.text_jobs,...p.media_jobs].map((name,i)=>({name,conclusion:(run_id===41&&(p.fault==='failed_job'||p.fault==='split_runs')&&i===0)?'failure':'success'}));
 return [...p.text_names,...p.media_names].filter((n,i)=>!(run_id===41&&p.fault==='missing_artifact'&&i===0)).map((name,i)=>({name,expired:run_id===41&&p.fault==='expired_artifact'&&i===0,size_in_bytes:100,expires_at:'2999-01-01T00:00:00Z'}));
}};
const req=(name)=>name==='child_process'?{execFileSync:(cmd,args,opts)=>require('crypto').createHash('sha256').update(opts.input).digest('hex')}:require(name);
(async()=>{await (new Function('github','context','core','require',`return (async()=>{${p.script}})()`))(fake,context,core,req);console.log(JSON.stringify(outputs));})().catch(e=>{console.error(e);process.exit(1)});
'''
    path=tmp_path/'gate.js'; path.write_text(harness); payload=tmp_path/'payload.json'; payload.write_text(json.dumps(data))
    result=subprocess.run([node,str(path),str(payload)],capture_output=True,text=True,check=True)
    outputs=json.loads(result.stdout)
    assert (outputs['recurrent_text_reuse_run_id'],outputs['recurrent_reuse_run_id'])==expected
