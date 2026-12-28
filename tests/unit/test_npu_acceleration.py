import json
from pathlib import Path

import pytest

from core.npu_acceleration import inspect_npu_artifact, npu_execution_plan, describe_npu_selection
from core.gui_session_preferences import load_session_preferences, save_session_preferences


def _files(root, names):
    for name in names:
        (root / name).write_bytes(b'weights-or-graph')


def test_openvino_export_uses_exact_local_artifacts(tmp_path):
    _files(tmp_path, ['openvino_model.xml', 'openvino_model.bin',
                     'openvino_tokenizer.xml', 'openvino_tokenizer.bin',
                     'openvino_detokenizer.xml', 'openvino_detokenizer.bin'])
    (tmp_path / 'config.json').write_text(json.dumps({'max_position_embeddings': 4096}))
    info = inspect_npu_artifact(tmp_path)
    assert info['controller_runtime'] == 'npu_text'
    assert info['npu_format'] == 'openvino_ir'
    assert info['model_path'] == str(tmp_path)
    assert info['max_context'] == 4096
    assert info['input_modalities'] == ['text']
    plan = npu_execution_plan(info, True, available={'intel': True})
    assert plan['device'] == 'NPU' and plan['vendor'] == 'intel'
    assert npu_execution_plan(info, False, available={})['device'] == 'CPU'


def test_openvino_incomplete_export_is_not_registered(tmp_path):
    _files(tmp_path, ['openvino_model.xml'])
    with pytest.raises(ValueError, match='Missing'):
        inspect_npu_artifact(tmp_path)


def _oga(root, provider, options, **extra):
    _files(root, ['model.onnx', 'tokenizer.json'])
    (root / 'tokenizer_config.json').write_text(json.dumps({'chat_template':'{{ messages }}'}))
    data = {'model': {'context_length': 4096, 'decoder': {'filename': 'model.onnx',
              'session_options': {'providers': [provider], 'provider_options': [{provider: options}],
                                  'disable_cpu_ep_fallback': True}}}, 'search': {}}
    data['model']['decoder']['session_options'].update(extra)
    (root / 'genai_config.json').write_text(json.dumps(data))
    return data


@pytest.mark.parametrize('provider,options,vendor', [('VitisAI',{},'amd'), ('QNN',{'backend_path':'QnnHtp.dll'},'qualcomm')])
def test_oga_requires_explicit_npu_provider_and_no_fallback(tmp_path,provider,options,vendor):
    _oga(tmp_path,provider,options)
    info=inspect_npu_artifact(tmp_path)
    assert info['npu_vendor']==vendor
    assert npu_execution_plan(info,True,available={vendor:True})['device']=='NPU'
    with pytest.raises(RuntimeError,match='unavailable'):
        npu_execution_plan(info,True,available={})


def test_oga_rejects_qnn_cpu_or_cpu_fallback(tmp_path):
    _oga(tmp_path,'QNN',{'backend_path':'QnnCpu.dll'})
    with pytest.raises(ValueError,match='HTP'):
        inspect_npu_artifact(tmp_path)
    _oga(tmp_path,'VitisAI',{},disable_cpu_ep_fallback=False)
    with pytest.raises(ValueError,match='fallback'):
        inspect_npu_artifact(tmp_path)


def test_oga_rejects_executable_libraries_or_path_escape(tmp_path):
    _oga(tmp_path,'VitisAI',{},custom_ops_library='thirdparty.dll')
    with pytest.raises(ValueError,match='custom'):
        inspect_npu_artifact(tmp_path)
    data=_oga(tmp_path,'VitisAI',{})
    data['model']['decoder']['filename']='../outside.onnx'
    (tmp_path/'genai_config.json').write_text(json.dumps(data))
    with pytest.raises(ValueError,match='outside'):
        inspect_npu_artifact(tmp_path)


def test_bonsai_mtp_is_never_relabelled_as_npu(tmp_path):
    (tmp_path/'bonsai-mtp.gguf').write_bytes(b'GGUF')
    assert inspect_npu_artifact(tmp_path) is None
    status=describe_npu_selection({'bonsai25_mtp':True,'backend_family':'gguf'}, True)
    assert status['active'] is False and 'MTP' in status['message']
    assert describe_npu_selection({'backend_family':'gguf'}, False)['active'] is False


def test_preference_off_by_default_and_preserves_existing_settings(tmp_path):
    path=tmp_path/'prefs.json'
    path.write_text(json.dumps({'desktop_session':{'pro_branches':False},'speed_tuning':{'enabled':True}}))
    assert load_session_preferences(path,{'model_1':{}})['npu_acceleration'] is False
    save_session_preferences(path,npu_acceleration=True)
    assert load_session_preferences(path,{'model_1':{}})['npu_acceleration'] is True
    assert json.loads(path.read_text())['speed_tuning']=={'enabled':True}
    assert json.loads(path.read_text())['desktop_session']['pro_branches'] is False


def test_local_import_recognizes_npu_export(tmp_path):
    from core.model_admission import admit_local_model
    _files(tmp_path, ['openvino_model.xml','openvino_model.bin','openvino_tokenizer.xml','openvino_tokenizer.bin','openvino_detokenizer.xml','openvino_detokenizer.bin'])
    ok,msg,info=admit_local_model(str(tmp_path))
    assert ok, msg
    assert info['controller_runtime']=='npu_text'


def test_generation_worker_uses_native_device_and_never_invents_mtp(tmp_path):
    from core.npu_worker import create_runner
    class Tokenizer:
        def apply_chat_template(self, messages, add_generation_prompt):
            assert add_generation_prompt
            return messages[-1]['content']
        def encode(self, text, add_special_tokens=False):
            return type('Encoded', (), {'input_ids': type('Ids',(),{'size': 2})()})()
    class Perf:
        def get_num_generated_tokens(self): return 4
        def get_num_input_tokens(self): return 2
        def get_throughput(self): return type('Rate',(),{'mean':12.0})()
    class Pipeline:
        def __init__(self, path, device, **kwargs):
            assert path == str(tmp_path) and device == 'NPU'
            assert kwargs['MAX_PROMPT_LEN'] == 1024 and kwargs['GENERATE_HINT'] == 'BEST_PERF'
        def get_tokenizer(self): return Tokenizer()
        def generate(self, inputs, **kwargs):
            assert kwargs['max_new_tokens']==4 and kwargs['do_sample'] is True
            kwargs['streamer']('hi')
            return type('Result',(),{'perf_metrics':Perf()})()
    class Genai: LLMPipeline=Pipeline
    runner=create_runner(str(tmp_path), {'format':'openvino_ir','vendor':'intel','device':'NPU','requested':True}, 1024,
                         genai=Genai())
    history=[{'role':'user','content':'hello'}]
    events=[]
    result=runner.generate(history,4,1.0,.95,events.append)
    assert events==[{'kind':'text','text':'hi'}]
    assert result['tokens']==4 and result['decode_tps']==12.0
    assert result['npu_executed'] is True and result['mtp_executed'] is False


def test_imported_entry_and_native_prompt_keep_graph_identity(tmp_path):
    from core.engines.npu_engine import NPUTextBackend, NPUChatPrompt
    from core.model_import_entry import make_imported_model_entry
    _files(tmp_path, ['openvino_model.xml','openvino_model.bin','openvino_tokenizer.xml','openvino_tokenizer.bin','openvino_detokenizer.xml','openvino_detokenizer.bin'])
    info = inspect_npu_artifact(tmp_path)
    entry = make_imported_model_entry(info, local_path=str(tmp_path), runtime_preference='native')
    assert entry['controller_runtime'] == 'npu_text' and entry['model_path'] == str(tmp_path)
    assert entry['inference_only']
    backend = NPUTextBackend(str(tmp_path), entry)
    assert not backend.enabled and not backend.is_loaded
    messages = [{'role':'system','content':'Use a short answer.'}, {'role':'user','content':'Hello'}]
    prompt = backend.wrap_prompt(backend.format_messages(messages), 12)
    assert isinstance(prompt, NPUChatPrompt) and prompt.messages == messages
    assert prompt._smartai_api_max_tokens == 12


def test_engine_stream_receives_exact_worker_counts(tmp_path, monkeypatch):
    from core.engines.npu_engine import NPUTextBackend
    _files(tmp_path, ['openvino_model.xml','openvino_model.bin','openvino_tokenizer.xml','openvino_tokenizer.bin','openvino_detokenizer.xml','openvino_detokenizer.bin'])
    backend = NPUTextBackend(str(tmp_path))
    events = iter([{'kind':'text','text':'Hello'}, {'kind':'done','tokens':3,'prompt_tokens':7,'decode_tps':5.0,'npu_executed':True,'mtp_executed':False}])
    requests=[]
    monkeypatch.setattr(backend,'_send',requests.append)
    monkeypatch.setattr(backend,'_read',lambda *a,**k: next(events))
    assert ''.join(backend.stream_generate_tokens('hello',10,1.0,.95))=='Hello'
    assert requests[0]['messages']==[{'role':'user','content':'hello'}]
    assert backend.last_generation_tokens==3 and backend.last_prompt_token_count==7
    assert backend.last_tok_per_sec==5.0
    assert backend.last_generation['npu_executed'] and not backend.last_generation['mtp_executed']


def test_probe_script_does_not_import_studio_package_initializer(tmp_path):
    import shutil, subprocess, sys
    core = tmp_path / 'core'
    core.mkdir()
    (core / '__init__.py').write_text('raise RuntimeError("Probe must not import Studio core initializer")')
    for name in ('npu_worker.py', 'npu_acceleration.py'):
        shutil.copy(Path('core') / name, core / name)
    proc = subprocess.run([sys.executable, str(core / 'npu_worker.py'), '--probe'],
                          capture_output=True, text=True, timeout=20, check=True)
    events = [json.loads(line.removeprefix('SMARTAI_NPU:')) for line in proc.stdout.splitlines()
              if line.startswith('SMARTAI_NPU:')]
    assert events[-1]['kind'] == 'probe'
    assert set(events[-1]['providers']) == {'intel','amd','qualcomm'}


def _local_ir(root):
    root.mkdir()
    _files(root, ['openvino_model.xml','openvino_model.bin',
                  'openvino_tokenizer.xml','openvino_tokenizer.bin',
                  'openvino_detokenizer.xml','openvino_detokenizer.bin'])
    (root/'config.json').write_text('{"max_position_embeddings":4096}')


def _intel_plan():
    return {'format':'openvino_ir','vendor':'intel','device':'NPU','requested':True,
            'cache_identity':{'runtime':'2026.5.1-build','device':'NPU.0',
                              'name':'Intel AI Boost','architecture':'4000',
                              'driver':'32.0.100.4512','compiler':'8.4'}}


class _CacheGenAI:
    __version__ = '2026.5.1.0'
    calls = []
    reject_cache = False

    @classmethod
    def LLMPipeline(cls, root, device, **props):
        cls.calls.append((root,device,props))
        if cls.reject_cache and 'CACHE_DIR' in props:
            raise RuntimeError('cached blob cannot import')
        return cls()

    def get_tokenizer(self):
        return object()


def test_openvino_weightless_cache_only_on_explicit_npu_and_outside_model(tmp_path, monkeypatch):
    from core import npu_acceleration
    from core.npu_worker import OpenVINORunner
    model = tmp_path/'model'
    _local_ir(model)
    cache = tmp_path/'app-cache'
    monkeypatch.setattr(npu_acceleration,'_openvino_cache_root',lambda:cache)
    _CacheGenAI.calls = []
    _CacheGenAI.reject_cache = False
    OpenVINORunner(str(model),_intel_plan(),1024,_CacheGenAI)
    props = _CacheGenAI.calls[-1][2]
    assert props['CACHE_MODE']=='OPTIMIZE_SIZE'
    folder = Path(props['CACHE_DIR'])
    assert folder.parent==cache and folder.is_dir()
    assert not folder.is_relative_to(model)
    assert props['MAX_PROMPT_LEN']==1024 and props['GENERATE_HINT']=='BEST_PERF'
    OpenVINORunner(str(model),_intel_plan(),1024,_CacheGenAI)
    assert _CacheGenAI.calls[-1][2]['CACHE_DIR']==str(folder)
    OpenVINORunner(str(model),{**_intel_plan(),'device':'CPU','requested':False},1024,_CacheGenAI)
    assert 'CACHE_DIR' not in _CacheGenAI.calls[-1][2]


def test_openvino_cache_identity_changes_with_model_runtime_device_context_and_settings(tmp_path, monkeypatch):
    import os
    from core import npu_acceleration as npu
    model = tmp_path/'model'
    _local_ir(model)
    cache = tmp_path/'cache'
    monkeypatch.setattr(npu,'_openvino_cache_root',lambda:cache)
    plan = _intel_plan()
    props = {'MAX_PROMPT_LEN':1024,'GENERATE_HINT':'BEST_PERF'}
    def path(p=plan,s=props,version='2026.5.1.0'):
        return npu.openvino_cache_directory(model,p,s,version)
    initial = path()
    assert initial and path()==initial
    assert path(s={**props,'MAX_PROMPT_LEN':2048})!=initial
    assert path(s={**props,'GENERATE_HINT':'FAST_COMPILE'})!=initial
    assert path(version='2027.0.0.0')!=initial
    for key in ('device','runtime','driver','compiler','architecture','name'):
        assert path(p={**plan,'cache_identity':{**plan['cache_identity'],key:'changed'}})!=initial
    assert path(p={**plan,'cache_identity':{}}) is None
    weight = model/'openvino_model.bin'
    original = weight.stat()
    os.utime(weight,ns=(original.st_atime_ns,original.st_mtime_ns+1_000_000_000))
    changed_mtime = path()
    assert changed_mtime!=initial
    weight.write_bytes(b'different-size')
    assert path()!=changed_mtime
    before = path()
    (model/'generation_config.json').write_text('{"max_length":99}')
    assert path()!=before


def test_openvino_cache_failure_retries_same_explicit_npu_without_cache(tmp_path, monkeypatch):
    from core import npu_acceleration
    from core.npu_worker import OpenVINORunner
    model = tmp_path/'model'
    _local_ir(model)
    monkeypatch.setattr(npu_acceleration,'_openvino_cache_root',lambda:tmp_path/'cache')
    _CacheGenAI.calls=[]
    _CacheGenAI.reject_cache=True
    try:
        runner = OpenVINORunner(str(model),_intel_plan(),1024,_CacheGenAI)
        assert runner.active
        assert len(_CacheGenAI.calls)==2
        first,second=_CacheGenAI.calls
        assert first[:2]==second[:2]==(str(model),'NPU')
        assert {k:v for k,v in first[2].items() if k not in {'CACHE_DIR','CACHE_MODE'}}==second[2]
    finally:
        _CacheGenAI.reject_cache=False


def test_openvino_cache_location_refuses_model_subdir_and_symlink_escape(tmp_path,monkeypatch):
    from core import npu_acceleration as npu
    model=tmp_path/'model'
    _local_ir(model)
    monkeypatch.setattr(npu,'_openvino_cache_root',lambda:model/'cache')
    assert npu.openvino_cache_directory(model,_intel_plan(),{},'2026.5.1.0') is None
    assert not (model/'cache').exists()
    cache=tmp_path/'cache'
    monkeypatch.setattr(npu,'_openvino_cache_root',lambda:cache)
    folder=npu.openvino_cache_directory(model,_intel_plan(),{},'2026.5.1.0')
    folder.rmdir()
    outside=tmp_path/'outside'
    outside.mkdir()
    try:
        folder.symlink_to(outside,target_is_directory=True)
    except OSError:
        pytest.skip('Symlink privilege unavailable')
    assert npu.openvino_cache_directory(model,_intel_plan(),{},'2026.5.1.0') is None
    assert not list(outside.iterdir())


def test_intel_probe_fingerprints_driver_runtime_and_compiler(monkeypatch):
    from core import npu_acceleration as npu
    class Core:
        available_devices = ['NPU.0']
        def get_property(self, device, key):
            assert device=='NPU.0'
            return {'FULL_DEVICE_NAME':'Intel AI Boost','DEVICE_ARCHITECTURE':'4000',
                    'NPU_DRIVER_VERSION':'4512','NPU_COMPILER_VERSION':'8.4'}[key]
    class OV:
        @staticmethod
        def get_version(): return '2026.5.1-build'
    OV.Core=Core
    class ORT:
        @staticmethod
        def get_available_providers(): return []
    def load(name):
        if name in {'openvino','onnxruntime'}:
            return {'openvino':OV,'onnxruntime':ORT}[name]
        raise ImportError(name)
    monkeypatch.setattr(npu.importlib,'import_module',load)
    probe=npu.probe_npu_backends()
    cache=probe['intel']['cache_identity']
    assert cache=={'runtime':'2026.5.1-build','device':'NPU.0','name':'Intel AI Boost',
                   'architecture':'4000','driver':'4512','compiler':'8.4'}
    plan=npu.npu_execution_plan({'npu_format':'openvino_ir','npu_vendor':'intel'},True,available=probe)
    assert plan['cache_identity']==cache
    Core.available_devices=['NPU.0','NPU.1']
    assert 'cache_identity' not in npu.probe_npu_backends()['intel']


def test_modern_qnn_accepts_actual_session_key_and_rejects_gpu_filter(tmp_path):
    data=_oga(tmp_path,'QNN',{'backend_type':'htp'},disable_cpu_ep_fallback=None)
    session=data['model']['decoder']['session_options']
    session.pop('disable_cpu_ep_fallback')
    session['session.disable_cpu_ep_fallback']='1'
    path=tmp_path/'genai_config.json'
    path.write_text(json.dumps(data))
    assert inspect_npu_artifact(tmp_path)['npu_provider']=='qnn'
    session['provider_options'][0]['QNN']['device_filtering_options']={'hardware_device_type':'GPU'}
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='HTP'):
        inspect_npu_artifact(tmp_path)
    session['provider_options'][0]['QNN']['device_filtering_options']={'hardware_device_type':'NPU'}
    session['provider_options'][0]['QNN'].pop('backend_type')
    path.write_text(json.dumps(data))
    assert inspect_npu_artifact(tmp_path)['npu_vendor']=='qualcomm'
    session['session.disable_cpu_ep_fallback']='0'
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='fallback'):
        inspect_npu_artifact(tmp_path)


def test_official_ryzenai_npu_only_requires_matching_external_weights_and_overlay(tmp_path):
    data=_oga(tmp_path,'RyzenAI',{'external_data_file':'model.pb.bin','hybrid_opt_token_backend':'npu'})
    _files(tmp_path,['model.pb.bin'])
    session=data['model']['decoder']['session_options']
    session.pop('disable_cpu_ep_fallback')
    session.pop('providers')
    path=tmp_path/'genai_config.json'
    path.write_text(json.dumps(data))
    info=inspect_npu_artifact(tmp_path)
    assert info['npu_vendor']=='amd' and info['npu_provider']=='ryzenai'
    assert 'model.pb.bin' in info['weight_files']
    assert npu_execution_plan(info,True,available={'amd':True})['npu_provider']=='ryzenai'
    session['provider_options'][0]['RyzenAI'].pop('hybrid_opt_token_backend')
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='NPU-only'):
        inspect_npu_artifact(tmp_path)
    session['provider_options'][0]['RyzenAI']['hybrid_opt_token_backend']='npu'
    session['provider_options'][0]['RyzenAI']['external_data_file']='../escape.bin'
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='outside'):
        inspect_npu_artifact(tmp_path)


def test_qnn_registered_plugin_is_strict_to_installed_package_and_npu_device(tmp_path,monkeypatch):
    from core import npu_acceleration as npu
    from core.npu_worker import ORTGenAIRunner
    import types
    dll=tmp_path/'onnxruntime_providers_qnn.dll'
    dll.write_bytes(b'dummy')
    fake_qnn=types.SimpleNamespace(get_ep_name=lambda:'QNNExecutionProvider',get_library_path=lambda:str(dll))
    def loader(name):
        if name=='onnxruntime_qnn':
            return fake_qnn
        raise ImportError(name)
    monkeypatch.setattr(npu.importlib,'import_module',loader)
    _oga(tmp_path,'QNN',{'backend_path':'QnnHtp.dll'})
    class Config:
        def __init__(self,path): self.path=path
        def overlay(self,x): pass
        def clear_providers(self): pass
    class OG:
        calls=[]
        device='QnnHtp'
        @classmethod
        def register_execution_provider_library(cls,name,path): cls.calls.append((name,path))
        @classmethod
        def Model(cls,cfg): return types.SimpleNamespace(device_type=cls.device)
        @staticmethod
        def Tokenizer(x): return object()
    OG.Config=Config
    plan={'device':'NPU','vendor':'qualcomm','npu_provider':'qnn','requested':True}
    assert ORTGenAIRunner(str(tmp_path),plan,1024,OG).active
    assert OG.calls==[('QNNExecutionProvider',str(dll))]
    for device in ('QnnGpu','QNN','CPU','DML','unrecognized'):
        OG.device=device
        with pytest.raises(RuntimeError,match='NPU device'):
            ORTGenAIRunner(str(tmp_path),plan,1024,OG)


def test_ryzenai_worker_requires_actual_strict_fallback_config_and_device(tmp_path):
    from core.npu_worker import ORTGenAIRunner
    import types
    data=_oga(tmp_path,'RyzenAI',{'hybrid_opt_token_backend':'npu','external_data_file':'model.pb.bin'})
    _files(tmp_path,['model.pb.bin'])
    options=data['model']['decoder']['session_options']
    options.pop('disable_cpu_ep_fallback')
    (tmp_path/'genai_config.json').write_text(json.dumps(data))
    class Config:
        overlays=[]
        def __init__(self,path): pass
        def overlay(self,options): self.overlays.append(json.loads(options))
        def clear_providers(self): pass
    class OG:
        device='RyzenAI'
        @classmethod
        def Model(cls,cfg): return types.SimpleNamespace(device_type=cls.device)
        @staticmethod
        def Tokenizer(x): return object()
    OG.Config=Config
    plan={'device':'NPU','vendor':'amd','npu_provider':'ryzenai','requested':True}
    assert ORTGenAIRunner(str(tmp_path),plan,1024,OG).active
    assert Config.overlays[-1]['model']['decoder']['session_options']=={'session.disable_cpu_ep_fallback':'1'}
    OG.device='DML'
    with pytest.raises(RuntimeError,match='NPU device'):
        ORTGenAIRunner(str(tmp_path),plan,1024,OG)
    with pytest.raises(RuntimeError,match='CPU baseline'):
        ORTGenAIRunner(str(tmp_path),{**plan,'device':'CPU','requested':False},1024,OG)


def test_probe_modern_provider_installation_is_candidate_not_execution(tmp_path,monkeypatch):
    from core import npu_acceleration as npu
    import types
    dll=tmp_path/'onnxruntime_providers_qnn.dll'
    dll.write_bytes(b'dummy')
    qnn=types.SimpleNamespace(get_ep_name=lambda:'QNNExecutionProvider',get_library_path=lambda:str(dll))
    og=types.SimpleNamespace(register_execution_provider_library=lambda *args: pytest.fail('probe must not register'))
    def load(name):
        modules={'onnxruntime_qnn':qnn,'onnxruntime_genai':og}
        if name not in modules:
            raise ImportError(name)
        return modules[name]
    monkeypatch.setattr(npu.importlib,'import_module',load)
    monkeypatch.setattr(npu.importlib.metadata,'version',lambda name:'1.9.0')
    found=npu.probe_npu_backends()
    assert found['amd']['available'] and found['amd']['provider']=='RyzenAI' and not found['amd']['verified']
    assert found['qualcomm']['available'] and not found['qualcomm']['verified']
    qnn.get_ep_name=lambda:'QNNGPUExecutionProvider'
    assert not npu.probe_npu_backends()['qualcomm']['available']

def _lfm_export(root):
    from core.npu_acceleration import _OPENVINO_VLM_FILES, _LFM3_CONFIG_FILES
    _files(root, _OPENVINO_VLM_FILES + _LFM3_CONFIG_FILES)
    (root/'config.json').write_text(json.dumps({'model_type':'lfm3_vl',
        'architectures':['Lfm3VlForConditionalGeneration'],
        'vision_config': {}, 'text_config': {'max_position_embeddings':128000}}))
    (root/'preprocessor_config.json').write_text(json.dumps({'patch_size':16,'merge_size':2,
        'size':{'shortest_edge':65536,'longest_edge':16777216}}))


def test_vlm_admission_and_explicit_npu_cpu(tmp_path):
    from core.model_admission import admit_local_model
    _lfm_export(tmp_path)
    ok,msg,info=admit_local_model(str(tmp_path))
    assert ok, msg
    assert info['input_modalities']==['text','image']
    assert info['npu_format']=='openvino_vlm'
    assert info['default_context']==2048
    assert npu_execution_plan(info,False,available={})['device']=='CPU'
    assert npu_execution_plan(info,True,available={'intel':True})['device']=='NPU'
    (tmp_path/'openvino_vision_embeddings_model.bin').unlink()
    assert not admit_local_model(str(tmp_path))[0]


def test_vlm_archive_prompts_preserve_actual_image_and_reject_injection(tmp_path):
    from core.engines.npu_engine import NPUTextBackend
    from core.full_context_hardening import structured_server_prompt
    _lfm_export(tmp_path)
    backend=NPUTextBackend(tmp_path)
    image=str(tmp_path/'old.png')
    history=[{'role':'user','content':'Look at this'},
             {'role':'user','content':'Attached image: old.png','media_context_only':True,
              'media':{'kind':'image','path':image}},
             {'role':'assistant','content':'Red'},
             {'role':'user','content':'What color was it?'}]
    prompt=structured_server_prompt(backend,'What color was it?',history)
    assert prompt.messages[1]['image_path']==image
    assert prompt.messages[-1]['content']=='What color was it?'
    assert backend.supports_media_input('image') and not backend.supports_media_input('audio')
    with pytest.raises(ValueError,match='authorization'):
        backend.format_messages([{'role':'user','content':'read','image_path':image}])
    history[1]['media']['kind']='video'
    with pytest.raises(ValueError,match='audio/video'):
        structured_server_prompt(backend,'What color was it?',history)


def test_vlm_worker_actual_tensor_history_context_and_device_config(tmp_path,monkeypatch):
    import numpy as np
    from PIL import Image
    import core.npu_worker as worker
    _lfm_export(tmp_path)
    image=tmp_path/'sample.png'
    Image.new('RGB',(256,256),(255,0,0)).save(image)
    launches=[]; generated=[]
    class Tokenizer:
        def apply_chat_template(self,history,add_generation_prompt):
            assert add_generation_prompt
            return str(history)
        def encode(self,text,add_special_tokens=False):
            return type('Encoded',(),{'input_ids':type('Ids',(),{'size':text.count('<|image|>')+12})()})()
    class Perf:
        def get_num_generated_tokens(self): return 3
        def get_num_input_tokens(self): return 76
        def get_throughput(self): return type('Rate',(),{'mean':39.6})()
    class Pipeline:
        def __init__(self,root,device,**kwargs): launches.append((device,kwargs))
        def get_tokenizer(self):return Tokenizer()
        def finish_chat(self): pass
        def generate(self,history,images,streamer=None,**kwargs):
            generated.append((list(history),images,kwargs))
            if streamer:
                streamer('red')
            return type('Result',(),{'perf_metrics':Perf()})()
    class GenAI:
        __version__='2026.5.1.0'
        ChatHistory=list
        VLMPipeline=Pipeline
    monkeypatch.setattr(worker,'openvino_cache_directory',lambda *args: tmp_path/'cache')
    runner=worker.OpenVINOVLMRunner(str(tmp_path),{'device':'NPU'},2048,GenAI,tensor_factory=lambda a:a)
    props=launches[-1][1]['config']['DEVICE_PROPERTIES']['NPU']
    assert props['CACHE_MODE']=='OPTIMIZE_SIZE' and props['GENERATE_HINT']=='BEST_PERF'
    history=[{'role':'user','content':'What is this?','image_path':str(image)},
             {'role':'assistant','content':'A red square'},
             {'role':'user','content':'What color was it again?'}]
    assert runner.count(history)==76
    tokens=[]
    result=runner.generate(history,64,.7,.9,tokens.append)
    assert result['npu_executed'] and result['npu_scope']=='language_model'
    assert not result['mtp_executed']
    prefix,images,registration=generated[-2]
    assert prefix==[{'role':'user','content':'<ov_genai_image_0>What is this?'}]
    assert registration=={'max_new_tokens':1,'do_sample':False}
    assert images[0].shape==(1,256,256,3) and np.all(images[0][0,0,0]==[255,0,0])
    rows,images,kwargs=generated[-1]
    assert rows[0]['content']=='<ov_genai_image_0>What is this?' and rows[-1]==history[-1]
    assert rows[1]==history[1] and not images
    assert kwargs['max_new_tokens']==64
    with pytest.raises(ValueError,match='remaining'):
        runner.generate(history,2048,.7,.9,tokens.append)
    image.unlink()
    with pytest.raises(ValueError,match='missing'):
        runner.count(history)
    cpu=worker.OpenVINOVLMRunner(str(tmp_path),{'device':'CPU'},2048,GenAI,tensor_factory=lambda a:a)
    assert launches[-1]==('CPU',{})
    assert not cpu.generate([{'role':'user','content':'hello'}],64,.7,.9,tokens.append)['npu_executed']


def test_current_generated_image_is_authorized_for_vlm_continuation(tmp_path):
    from types import SimpleNamespace
    from core.media_orchestrator import MediaController
    image=tmp_path/'generated.png'
    image.write_bytes(b'example')
    fake=SimpleNamespace(app=SimpleNamespace(engine=SimpleNamespace(controller_backend=
                          SimpleNamespace(model_info={'npu_format':'openvino_vlm'}))))
    fake._uses_direct_image_history=lambda:MediaController._uses_direct_image_history(fake)
    fake._archived_media=lambda:[{'kind':'image','path':str(image),'artifact_id':'actual'}]
    history=[]
    MediaController.append_direct_generated_images(fake,history,{'status':'success','kind':'image','path':str(image)})
    assert len(history)==1 and history[0]['media']['artifact_id']=='actual'
    MediaController.append_direct_generated_images(fake,history,{'status':'success','kind':'image','path':str(image)})
    MediaController.append_direct_generated_images(fake,history,{'status':'success','kind':'image','path':str(tmp_path/'unauthorized.png')})
    assert len(history)==1


@pytest.mark.parametrize('fmt',['openvino_ir','openvino_vlm'])
def test_npu_off_prefers_detected_gpu_and_on_stays_npu(fmt):
    info={'npu_format':fmt,'npu_vendor':'intel'}
    available={'openvino_gpu':'GPU.0','intel':True}
    assert npu_execution_plan(info,False,available=available)['device']=='GPU.0'
    assert npu_execution_plan(info,True,available=available)['device']=='NPU'
    assert npu_execution_plan(info,False,available={'openvino_gpu':'AUTO'})['device']=='CPU'
    assert npu_execution_plan(info,False,available={})['device']=='CPU'
    assert npu_execution_plan({'npu_format':'ort_genai','npu_vendor':'amd'},False,available=available)['device']=='CPU'


def test_gpu_detection_only_enumerated_intel_device(monkeypatch):
    import core.npu_acceleration as npu
    class Core:
        available_devices=['CPU','GPU.0','GPU.1','NPU']
        def get_property(self,device,key):
            assert key=='FULL_DEVICE_NAME'
            return {'GPU.0':'Intel(R) Iris(R) Xe','GPU.1':'Intel(R) Arc(TM)'}[device]
    monkeypatch.setattr(npu.importlib,'import_module',lambda name:type('OV',(),{'Core':Core}))
    assert npu.probe_openvino_gpu()=='GPU.1'
    Core.available_devices=['GPU.0']
    assert npu.probe_openvino_gpu()=='GPU'
    Core.available_devices=['CPU','NPU']
    assert npu.probe_openvino_gpu() is None


@pytest.mark.parametrize('fmt',['openvino_ir','openvino_vlm'])
def test_gpu_load_retry_uses_same_export_and_reports_fallback(fmt,monkeypatch,tmp_path):
    import core.npu_worker as worker
    calls=[]
    def fake(root,plan,context,**kw):
        calls.append((root,plan['device'],context))
        if plan['device'] != 'CPU':
            raise RuntimeError('Graph not supported by GPU')
        return object()
    monkeypatch.setattr(worker,'create_runner',fake)
    plan={'format':fmt,'vendor':'intel','device':'GPU','requested':False}
    runner,actual=worker.load_runner(str(tmp_path),plan,2048)
    assert runner is not None
    assert calls==[(str(tmp_path),'GPU',2048),(str(tmp_path),'CPU',2048)]
    assert actual['device']=='CPU' and actual['fallback_from']=='GPU'
    assert 'Graph not supported' in actual['fallback_reason']
    assert plan['device']=='GPU'
    calls.clear()
    with pytest.raises(RuntimeError):
        worker.load_runner(str(tmp_path),{**plan,'device':'NPU','requested':True},2048)
    assert calls==[(str(tmp_path),'NPU',2048)]


def test_gpu_generation_telemetry_never_labels_npu_or_cpu(tmp_path,monkeypatch):
    from core.engines.npu_engine import NPUTextBackend
    backend=NPUTextBackend(str(tmp_path))
    backend.plan={'device':'GPU','requested':False}
    events=iter([{'kind':'text','text':'Hello'}, {'kind':'done','tokens':3,'prompt_tokens':7,
        'decode_tps':130.8,'npu_executed':False,'mtp_executed':False,'gpu_executed':True,
        'execution_device':'GPU'}])
    monkeypatch.setattr(backend,'_send',lambda req:None)
    monkeypatch.setattr(backend,'_read',lambda *a,**k:next(events))
    assert ''.join(backend.stream_generate_tokens('hello',10))=='Hello'
    assert 'GPU generation verified' in backend.memory_placement['message']
    assert 'CPU generation' not in backend.memory_placement['message']


def test_vlm_npu_gpu_role_model_properties_and_same_language_fallback(tmp_path,monkeypatch):
    import core.npu_worker as worker
    _lfm_export(tmp_path)
    launched=[]
    class Pipeline:
        fail_gpu=False
        def __init__(self,path,device,**kwargs):
            launched.append((path,device,kwargs))
            assert device=='NPU' and kwargs['config']['DEVICE_PROPERTIES']['NPU']['GENERATE_HINT']=='BEST_PERF'
            if self.fail_gpu and kwargs['config'].get('MODEL_PROPERTIES'):
                raise RuntimeError('GPU encoder compile not supported')
        def get_tokenizer(self):return object()
    class GenAI:
        __version__='2026.5.1.0'
        VLMPipeline=Pipeline
    monkeypatch.setattr(worker,'openvino_cache_directory',lambda *args:tmp_path/'cache')
    info={'npu_format':'openvino_vlm','npu_vendor':'intel'}
    plan=npu_execution_plan(info,True,available={'openvino_gpu':'GPU.1','intel':True})
    assert plan['device']=='NPU' and plan['vision_gpu']=='GPU.1'
    runner=worker.OpenVINOVLMRunner(str(tmp_path),plan,2048,GenAI,tensor_factory=lambda a:a)
    cfg=launched[-1][2]['config']
    assert cfg['MODEL_PROPERTIES']['vision_embeddings']=={'MULTI_DEVICE_PRIORITIES':'GPU.1',
        'ENABLE_STARTUP_FALLBACK':False,'ENABLE_RUNTIME_FALLBACK':False}
    assert cfg['DEVICE_PROPERTIES']['NPU']['CACHE_MODE']=='OPTIMIZE_SIZE'
    assert runner.gpu_role_devices['vision_embeddings']=='GPU.1'
    Pipeline.fail_gpu=True
    runner=worker.OpenVINOVLMRunner(str(tmp_path),plan,2048,GenAI,tensor_factory=lambda a:a)
    assert 'MODEL_PROPERTIES' not in launched[-1][2]['config']
    assert runner.gpu_role_devices=={} and 'compile not supported' in runner.gpu_role_fallback
    assert all(path==str(tmp_path) and device=='NPU' for path,device,_ in launched)
    assert 'vision_gpu' not in npu_execution_plan(info,False,available={'openvino_gpu':'GPU.1'})
    assert 'vision_gpu' not in npu_execution_plan({'npu_format':'openvino_ir','npu_vendor':'intel'},
        True,available={'openvino_gpu':'GPU.1','intel':True})
