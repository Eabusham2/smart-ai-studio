"""Verify direct platform uploads against an isolated fake private GitHub draft."""
import json
from pathlib import Path
import shutil
import subprocess
import threading

import pytest
import yaml

from tests.unit.test_release_hash_optimization import COMMIT, TAG, REPO, fixture
from tools import direct_release_upload as direct
from tools.build_macos_full_installer import build as build_mac_installer
from tools.prepare_release_helpers import prepare
from tools.verify_release_packages import TARGETS, verify, file_record

WORKFLOW = Path(__file__).resolve().parents[2] / '.github/workflows/ci-build-release.yml'


@pytest.fixture
def remote(monkeypatch):
    assets = {}
    calls = []
    lock = threading.Lock()
    state = {'draft': True, 'commit': COMMIT, 'head': COMMIT, 'fail': None}
    def gh_json(*args):
        path=args[-1]
        if path.endswith('heads/master'):
            return {'object': {'sha': state['head']}}
        if path.endswith('/releases/123'):
            return {'id':123,'tag_name':TAG,'target_commitish':state['commit'],'draft':state['draft']}
        if path.endswith('/assets?per_page=100'):
            with lock:return [list(assets.values())]
        raise AssertionError(args)
    real_run=subprocess.run
    def run(cmd, *args, **kwargs):
        if cmd[:3] == ['gh','release','upload']:
            path=Path(cmd[-2]);name=path.name
            with lock:
                calls.append(name)
                if name==state['fail'] and calls.count(name)==1:
                    raise subprocess.CalledProcessError(1,cmd)
                row=file_record(path)
                assets[name]={**row,'state':'uploaded','digest':'sha256:'+row['sha256']}
            return subprocess.CompletedProcess(cmd,0)
        return real_run(cmd,*args,**kwargs)
    monkeypatch.setattr(direct,'gh_json',gh_json)
    monkeypatch.setattr(direct.subprocess,'run',run)
    return assets,calls,state


def test_direct_three_platforms_match_central_canonical_release(tmp_path,remote):
    assets,calls,state=remote
    central=tmp_path/'central';central.mkdir()
    merged=tmp_path/'metadata';merged.mkdir()
    for target in TARGETS:
        root=tmp_path/target
        receipt=fixture(root,target,split=not target.startswith('macOS'),helper=True)
        for path in root.iterdir():shutil.copy2(path,central/path.name)
        metadata=tmp_path/(target+'-metadata')
        if target.startswith('Linux'):state['fail']='SmartAI-Linux-x86_64-portable.zip.part000'
        direct.stage(root,metadata,target=target,repo=REPO,release_id=123,tag=TAG,commit=COMMIT)
        for path in metadata.iterdir():
            assert not (merged/path.name).exists()
            shutil.copy2(path,merged/path.name)
    dist=tmp_path/'dist';manifest=tmp_path/'release-assets.json'
    direct.assemble(merged,dist,manifest,repo=REPO,release_id=123,tag=TAG,commit=COMMIT)
    expected=prepare(central,COMMIT,TAG,REPO)
    build_mac_installer(central/'SmartAI-macOS-arm64.receipt.json',central,repo=REPO,tag=TAG,commit=COMMIT)
    canonical=verify(central,COMMIT,include_installer=True,require_cuda=True)
    assert json.loads(manifest.read_text())['assets']==canonical
    assert set(assets)=={row['name'] for row in canonical}
    assert calls.count(state['fail'])==2
    assert (dist/'Download-SmartAI-Linux-Setup.sh').is_file()
    assert (dist/'Install-SmartAI-macOS-Full.zip').is_file()
    assert not list(dist.glob('*.part???'))
    # The exact same final list cannot be produced after a missing/bad remote asset.
    name=canonical[0]['name'];assets[name]['digest']='sha256:'+'0'*64
    with pytest.raises(RuntimeError,match='missing or mismatched'):
        direct.assemble(merged,tmp_path/'bad-dist',tmp_path/'bad-manifest',repo=REPO,release_id=123,tag=TAG,commit=COMMIT)
    assert not (tmp_path/'bad-dist').exists()


@pytest.mark.parametrize('wrong',['draft','head','commit'])
def test_direct_upload_refuses_public_stale_or_wrong_identity(tmp_path,remote,wrong):
    assets,calls,state=remote
    state[wrong]=False if wrong=='draft' else 'b'*40
    root=tmp_path/'linux';fixture(root,TARGETS[0])
    with pytest.raises(RuntimeError,match='master|private draft'):
        direct.stage(root,tmp_path/'metadata',target=TARGETS[0],repo=REPO,release_id=123,tag=TAG,commit=COMMIT)
    assert not calls and not assets


def test_direct_final_fallback_and_sdk_setup_are_fail_closed():
    workflow=yaml.safe_load(WORKFLOW.read_text())
    jobs=workflow['jobs'];package=jobs['package']['steps'];release=jobs['build-and-release']['steps']
    position=lambda steps,name:next(i for i,step in enumerate(steps) if step.get('name')==name)
    fast=position(package,'Reuse verified runtime and smoke-test changed application')
    for name in ('Install Windows GPU package build tools','Provision Vulkan SDK for native GPU packages','Provision CUDA 12.8 compiler and redistributables','Fetch matching ordinary CUDA image runtime'):
        index=position(package,name);assert fast<index
        assert "steps.fast_package.outcome != 'success'" in package[index]['if']
    direct_step=package[position(package,'Upload this verified platform directly to the private release draft')]
    assert "github.ref == 'refs/heads/master'" in direct_step['if'] and direct_step['continue-on-error']
    assert package[position(package,'Preserve direct release verification metadata')]['if']=="steps.direct_upload.outcome == 'success'"
    fallback=release[position(release,'Download native-OS portable and setup packages')]
    assert "steps.direct_manifest.outcome != 'success'" in fallback['if']
    assert position(release,'Validate all directly uploaded platform assets') < position(release,'Verify Release Assets and Update Rolling Tag')
    assert jobs['build-and-release']['needs']==['preflight','test','mlx-learning','native-build','reuse-native','recurrent-build','recurrent-media-build','package']


@pytest.mark.parametrize('mode',['new','matching','published','stale','wrong_head'])
def test_reserve_draft_only_for_exact_current_commit(tmp_path,mode):
    import textwrap
    node=shutil.which('node')
    if not node:pytest.skip('Node required for executing workflow script')
    step=next(step for step in yaml.safe_load(WORKFLOW.read_text())['jobs']['preflight']['steps'] if step.get('id')=='direct_draft')
    script=step['with']['script']
    harness=r'''
const [script,mode]=JSON.parse(require('fs').readFileSync(process.argv[2],'utf8'));
const sha='a'.repeat(40),other='b'.repeat(40),tag='v2.3.16',outputs={},created=[];
const core={setOutput:(k,v)=>outputs[k]=v,notice:()=>{}};
const context={repo:{owner:'owner',repo:'repo'},sha};
const initial=mode==='new'?[]:[{id:123,tag_name:tag,draft:mode!=='published',target_commitish:mode==='stale'?other:sha}];
const list=()=>{};
const github={paginate:async()=>initial,rest:{git:{getRef:async()=>({data:{object:{sha:mode==='wrong_head'?other:sha}}})},repos:{getContent:async()=>({data:{type:'file',encoding:'base64',content:Buffer.from('version = "2.3.16"\n').toString('base64')}}), listReleases:list,createRelease:async(args)=>{created.push(args);return {data:{id:123,tag_name:tag,draft:true,target_commitish:sha}};}}}};
(async()=>{await new Function('github','context','core',`return (async()=>{${script}})()`)(github,context,core);console.log(JSON.stringify({outputs,created}));})().catch(e=>{console.error(e);process.exit(1)});
'''
    path=tmp_path/'gate.js';path.write_text(harness)
    payload=tmp_path/'payload.json';payload.write_text(json.dumps([textwrap.dedent(script),mode]))
    result=json.loads(subprocess.check_output([node,str(path),str(payload)],text=True))
    assert result['outputs']['release_id']==('123' if mode in ('new','matching') else '')
    if mode=='new':
        assert result['created'][0]['draft'] is True and result['created'][0]['target_commitish']==COMMIT
    else:assert not result['created']
