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
