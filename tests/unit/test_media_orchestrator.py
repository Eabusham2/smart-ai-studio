"""Small flow simulations; no scores claim a real model inference pass."""
import importlib.util
import json
import queue
from pathlib import Path
import sys
import threading
import types
import pytest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[2]

@pytest.fixture
def env(tmp_path,monkeypatch):
    # Load this isolated addition without booting the project's heavyweight models.
    core = types.ModuleType("core"); core.__path__=[str(ROOT/"core")]
    config = types.ModuleType("config"); config.__path__=[]
    paths = types.ModuleType("config.paths");paths.get_portable_data_dir=lambda:str(tmp_path/"state")
    for name,mod in [("core",core),("config",config),("config.paths",paths)]:monkeypatch.setitem(sys.modules,name,mod)
    modules={}
    for name in ["media_learning","media_review","media_orchestrator"]:
        spec=importlib.util.spec_from_file_location("core."+name,ROOT/"core"/(name+".py"))
        mod=importlib.util.module_from_spec(spec);monkeypatch.setitem(sys.modules,"core."+name,mod);spec.loader.exec_module(mod);modules[name]=mod
    class Text:
        def __init__(self):
            self.is_model_loaded=True;self.active_model_name="existing-text";self.active_backend="gguf"
            self.gguf_backend=types.SimpleNamespace(model_path="same-model.gguf")
            self.lora_adapter_path="same-adapter";self.unloads=0;self.loads=[];self.fail_restore=False;self.outputs=["ordinary reply"]
        def unload_model(self):self.unloads+=1;self.is_model_loaded=False
        def load_model(self,name,model_path=None,backend=None):
            self.loads.append((name,model_path,backend,self.lora_adapter_path))
            self.is_model_loaded=not self.fail_restore
            return {"status":"error" if self.fail_restore else "loaded"}
        def stream_solve(self,prompt,history=None,cancel_event=None):yield self.outputs.pop(0) if self.outputs else "done"
        def solve(self,*args,**kwargs):return "refined prompt",{}
    class Media:
        def __init__(self):self.calls=[];self.fail=False;self.empty=False
        def unload_model(self):pass
        def generate_image(self,info,prompt,output_path=None,**kwargs):
            self.calls.append(info["repo_id"])
            if self.fail:raise RuntimeError("simulated OOM")
            if kwargs.get('progress_callback'):
                kwargs['progress_callback'](0.5, 'Denoising fixture step')
            if self.empty:
                Path(output_path).write_bytes(b"")
            else:
                from PIL import Image
                image=Image.new("RGB", (info.get("width",16),info.get("height",16)), "red")
                image.save(output_path)
                if kwargs.get('preview_callback'):
                    kwargs['preview_callback']({'kind':'image','image':image,'label':'Generated image'})
            return {"status":"success","path":output_path}
        def generate_video(self,*a,**k):return self.generate_image(*a,**k)
    class Tools:
        def list_available_tools(self):return [{"name":"existing_tool"}]
        def execute_tool(self,name,args):return True,"untouched"
    app=types.SimpleNamespace(engine=Text(),media_engine=Media(),audio_engine=Media(),tools=Tools(),root=types.SimpleNamespace(after=lambda delay,fn:fn()),workspace_dir=str(tmp_path),active_tab_id="text",is_model_loaded=True,cancel_event=threading.Event(),_memory_limit_enabled=False,_sync_memory_watchdog=lambda:None,_append_ai_message=lambda message, **kwargs:None)
    app.models_config={"text":{"model_type":"text"},"image":{"model_type":"image","repo_id":"tested-image","real_media_engine":True,"vram":"4 GB"},"audio":{"model_type":"audio","repo_id":"tested-audio"},"video":{"model_type":"video","repo_id":"tested-video"}}
    app._model_is_cached=lambda info: True
    app._session_preferences={"media_defaults": {}}
    controller=modules['media_orchestrator'].MediaController(app)
    controller._room=lambda needed:True
    return controller,app,modules,tmp_path

def test_existing_tools_remain_intact(env):
    c,a,_,_=env
    assert a.tools.execute_tool("existing_tool",{})==(True,"untouched")
    assert "media_generate" in [r["name"] for r in a.tools.list_available_tools()]

def test_fits_keeps_text_resident(env):
    c,a,_,_=env;r=c.call("media_generate",{"kind":"image","prompt":"test"})
    assert r["status"]=="success" and Path(r["path"]).is_file()
    assert a.engine.unloads==0 and not c.busy and not r['weights_updated']

def test_pause_resumes_exact_text_identity(env):
    c,a,_,_=env;c._room=lambda needed:not a.engine.is_model_loaded
    r=c.call("media_generate",{"kind":"image","prompt":"test"})
    assert r["status"]=="success"
    assert a.engine.unloads==1
    assert a.engine.loads==[("existing-text","same-model.gguf","gguf","same-adapter")]

def test_media_failure_still_restores_text(env):
    c,a,_,_=env;c._room=lambda needed:not a.engine.is_model_loaded;a.media_engine.fail=True
    r=c.call("media_generate",{"kind":"image","prompt":"test"})
    assert r["status"]=="error" and a.engine.is_model_loaded and not c.busy

def test_insufficient_room_aborts_after_restoring(env):
    c,a,_,_=env;c._room=lambda needed:False
    r=c.call("media_generate",{"kind":"image","prompt":"test"})
    assert r["status"]=="error" and a.engine.is_model_loaded and not a.media_engine.calls

def test_restore_failure_is_not_hidden(env):
    c,a,_,_=env;c._room=lambda needed:not a.engine.is_model_loaded;a.engine.fail_restore=True
    r=c.call("media_generate",{"kind":"image","prompt":"test"})
    assert r["status"]=="error" and not a.is_model_loaded and "restored" in r["error"]

def test_no_artifact_no_success(env):
    c,a,_,_=env;a.media_engine.empty=True
    assert c.call("media_generate",{"kind":"image","prompt":"test"})['status']=='error'

def test_image_alias_uses_real_route_and_exact_catalog_repository(env):
    c,a,_,_=env
    ok,payload=a.tools.execute_tool("image_gen",{"prompt":"test","model_id":"tested-image"})
    result=json.loads(payload)
    assert ok and result['format']=='PNG' and a.media_engine.calls==['tested-image']

def test_unsupported_requested_model_is_not_replaced(env):
    c,a,_,_=env
    a.models_config['image']['download_unavailable_reason']='Matching packed runtime is missing'
    result=c.call('media_generate',{'kind':'image','prompt':'test','model_id':'tested-image'})
    assert result['status']=='error' and 'packed runtime' in result['error']
    assert not a.media_engine.calls

def test_nonempty_fake_image_is_not_reported_as_generated(env):
    c,a,_,_=env
    def invalid(info,prompt,output_path=None,**kwargs):
        Path(output_path).write_text('<svg>placeholder</svg>')
        return {'status':'success','path':output_path}
    a.media_engine.generate_image=invalid
    result=c.call('media_generate',{'kind':'image','prompt':'test'})
    assert result['status']=='error' and not c.artifacts

@pytest.mark.parametrize('failure', [False, True])
def test_tool_generation_posts_progress_preview_and_finish_on_ui_owner(env, failure):
    c,a,_,_=env
    a._ui_thread_ident=threading.get_ident()
    a._event_queue=queue.Queue()
    methods=('_create_generation_visual','_update_generation_visual','_update_generation_preview','_finish_generation_visual')
    for name in methods:
        setattr(a,name,Mock())
    a.media_engine.fail=failure
    result={}
    worker=threading.Thread(target=lambda:result.update(c.call('media_generate',{'kind':'image','prompt':'test'})))
    worker.start();worker.join(5)
    assert not worker.is_alive()
    assert all(not getattr(a,name).called for name in methods)
    while not a._event_queue.empty():
        kind,callback=a._event_queue.get_nowait()
        assert kind=='ui_callback'
        callback()
    a._create_generation_visual.assert_called_once()
    assert a._finish_generation_visual.call_args.args[1] is (not failure)
    if not failure:
        visual_id=result['visual_id']
        assert a._create_generation_visual.call_args.args[0]==visual_id
        assert a._update_generation_visual.call_args.args[1:]==(0.5,'Denoising fixture step')
        assert a._update_generation_preview.call_args.args[1]['image'].getpixel((0,0))==(255,0,0)

def test_tool_preview_callbacks_do_not_repaint_a_new_generation_or_tab(env):
    c,a,_,_=env
    a._ui_thread_ident=threading.get_ident()
    a._event_queue=queue.Queue()
    a._generation_epoch=1
    methods=('_create_generation_visual','_update_generation_visual','_update_generation_preview','_finish_generation_visual')
    for name in methods:
        setattr(a,name,Mock())
    worker=threading.Thread(target=lambda:c.call('media_generate',{'kind':'image','prompt':'test'}))
    worker.start();worker.join(5)
    assert not worker.is_alive() and not a._event_queue.empty()
    a._generation_epoch=2
    while not a._event_queue.empty():
        _,callback=a._event_queue.get_nowait();callback()
    assert all(not getattr(a,name).called for name in methods)

def test_cancel_does_not_load_models(env):
    c,a,_,_=env;a.cancel_event.set()
    assert c.call("media_generate",{"kind":"image","prompt":"test"})['status']=='error'
    assert not a.media_engine.calls and not a.engine.loads

def test_imported_path_cannot_be_reviewed_without_artifact(env):
    c,_,_,_=env
    assert c.call("media_review",{"artifact_id":"/etc/passwd"})['status']=='error'

def test_normal_chat_and_original_history_preserved(env):
    c,a,_,_=env;hist=[{"role":"user","content":"old turn"}]
    assert ''.join(c.stream_solve("hello",history=hist))=="ordinary reply"
    assert hist==[{"role":"user","content":"old turn"}] and not c.busy

def test_model_can_call_existing_media_engine(env):
    c,a,_,_=env
    a.engine.outputs=['<media_call>{"name":"media_generate","arguments":{"kind":"image","prompt":"test"}}</media_call>','Here is the result.']
    text=''.join(c.stream_solve("make a picture"))
    assert a.media_engine.calls==['tested-image'] and 'artifact_id' in text and text.endswith('Here is the result.')

@pytest.mark.parametrize('best_work', [False, True])
def test_gui_media_stream_keeps_exact_grounding_and_shows_artifact_without_tool_json(env, best_work):
    c,a,_,_=env
    a._ui_thread_ident=threading.get_ident()
    a._event_queue=queue.Queue()
    a._append_media_tool_result=Mock()
    a._create_generation_visual=Mock()
    call='<media_call>{"name":"media_generate","arguments":{"kind":"image","prompt":"test"}}</media_call>'
    rounds=[list(call), ['Here is ', 'the result.']]
    histories=[]
    def stream(prompt, history=None, cancel_event=None):
        histories.append([dict(turn) for turn in history])
        yield from rounds.pop(0)
    a.engine.stream_solve=stream
    chunks=[]
    def run():
        if best_work:
            from core.best_work import stream_best_work_legacy
            iterator=stream_best_work_legacy(c, 'make a picture')
        else:
            iterator=c.stream_solve('make a picture')
        chunks.extend(iterator)
    worker=threading.Thread(target=run)
    worker.start();worker.join(5)
    assert not worker.is_alive()
    assert ''.join(chunks)=='Here is the result.'
    assert not a._append_media_tool_result.called
    while not a._event_queue.empty():
        _,callback=a._event_queue.get_nowait();callback()
    a._append_media_tool_result.assert_called_once()
    result=a._append_media_tool_result.call_args.args[0]
    assert result['visual_id']==a._create_generation_visual.call_args.args[0]
    assert result['format']=='PNG' and Path(result['path']).is_file()
    assert histories[1][-2]['content']==call
    assert json.loads(histories[1][-1]['content'].split(': ',1)[1])==result

def test_gui_media_stream_still_streams_prose_and_preserves_non_generation_calls(env):
    c,a,_,_=env
    a._append_media_tool_result=Mock()
    def prose(prompt, history=None, cancel_event=None):
        yield 'Ordinary '
        yield 'reply.'
    a.engine.stream_solve=prose
    iterator=c.stream_solve('hello')
    assert next(iterator)=='Ordinary '
    assert ''.join(iterator)=='reply.'
    calls=['<media_call>{"name":"media_list_models","arguments":{}}</media_call>', 'Listed.']
    def models(prompt, history=None, cancel_event=None):
        yield from calls.pop(0)
    a.engine.stream_solve=models
    answer=''.join(c.stream_solve('list models'))
    assert '<media_call>' in answer and '[Media tool result]' in answer and answer.endswith('Listed.')
    a._append_media_tool_result.assert_not_called()

def test_gui_media_completion_does_not_attach_to_replaced_transcript(env):
    c,a,_,_=env
    a._ui_thread_ident=threading.get_ident()
    a._event_queue=queue.Queue()
    a._generation_epoch=1
    a._append_media_tool_result=Mock()
    presenter=c.media_result_presenter('media_generate')
    result={'status':'success','kind':'image','path':'output.png','visual_id':'original'}
    worker=threading.Thread(target=lambda:presenter(result))
    worker.start();worker.join(5)
    assert not worker.is_alive() and not a._event_queue.empty()
    a._generation_epoch=2
    while not a._event_queue.empty():
        _,callback=a._event_queue.get_nowait();callback()
    a._append_media_tool_result.assert_not_called()

def test_tool_loop_is_bounded(env):
    c,a,_,_=env;a.engine.outputs=['<media_call>{"name":"media_list_models","arguments":{}}</media_call>']*10
    assert 'limit reached' in ''.join(c.stream_solve('test'))
    assert len(a.engine.outputs)==7 and not c.busy

def test_model_cannot_silently_train(env):
    c,a,_,_=env
    r=c.call('media_learn',{'model_id':'image','dataset':'a.jsonl'})
    assert r['status']=='error' and 'explicit' in r['error'] and not r['weights_updated']

def test_unmatched_media_backend_is_not_reported_trained(env):
    c,a,_,_=env
    # The fixture uses synthetic repo IDs with no registered architecture trainer.
    # Real audio/video families may train when a matching backend is installed.
    for mid in ['audio','video']:
        r=c.call('media_learn',{'model_id':mid,'dataset':'a.jsonl'},allow_update=True)
        assert r['status']=='unsupported' and not r['weights_updated']

def test_text_learn_untouched(env):
    c,_,_,_=env;assert c.handle_command('/learn algebra') is None

def test_dataset_requires_real_captioned_workspace_media(env):
    c,_,_,tmp=env
    (tmp/'a.png').write_bytes(b'actual media fixture')
    (tmp/'data.jsonl').write_text(json.dumps({'path':'a.png','caption':'caption'})+'\n')
    assert len(c.learning.read_samples('data.jsonl',tmp,'image'))==1
    (tmp/'bad.txt').write_text('not compatible media')
    with pytest.raises(ValueError):
        c.learning.read_samples('bad.txt',tmp,'image')

def test_no_perception_is_not_a_grade(env):
    c,a,mods,tmp=env;p=tmp/'bad.png';p.write_bytes(b'not an image')
    r=mods['media_review'].review_artifact({'path':str(p),'kind':'image','prompt':'cat'})
    assert not r['perception_available'] and 'alignment_cosine' not in r


def test_pause_rejected_during_text_consolidation(env):
    c,a,_,_=env;c._room=lambda needed:not a.engine.is_model_loaded
    a.engine.awake_consolidator=types.SimpleNamespace(lock=threading.Lock(),is_consolidating=True)
    r=c.call('media_generate',{'kind':'image','prompt':'test'})
    assert r['status']=='error' and not a.engine.unloads and not c.busy

def test_training_mutex_released_after_media_failure(env):
    c,a,_,_=env;c._room=lambda needed:not a.engine.is_model_loaded
    lock=threading.Lock();a.engine.awake_consolidator=types.SimpleNamespace(lock=lock,is_consolidating=False)
    a.media_engine.fail=True
    r=c.call('media_generate',{'kind':'image','prompt':'test'})
    assert r['status']=='error' and lock.acquire(blocking=False)
    lock.release()

def test_no_text_continuation_after_failed_restore(env):
    c,a,_,_=env;c._room=lambda needed:not a.engine.is_model_loaded;a.engine.fail_restore=True
    a.engine.outputs=['<media_call>{"name":"media_generate","arguments":{"kind":"image","prompt":"test"}}</media_call>','must not run']
    text=''.join(c.stream_solve('make an image'))
    assert 'continuation stopped' in text and a.engine.outputs==['must not run']


def test_installed_media_listing_user_defaults_and_explicit_override(env):
    c,a,_,_=env
    a.models_config["custom_image"]={"model_type":"image","repo_id":"custom-image","name":"Local custom","real_media_engine":True,"supports_image_edit":True}
    a.models_config["undownloaded"]={"model_type":"image","repo_id":"not-installed","name":"Uninstalled"}
    a.models_config["incompatible"]={"model_type":"audio","repo_id":"not-supported","download_unavailable_reason":"unsupported"}
    a._model_is_cached=lambda info: info.get("repo_id") != "not-installed"
    a._session_preferences["media_defaults"]={"image":"custom_image"}
    result=c.call("media_list_models",{})
    assert result["defaults"]["image"]=="custom_image"
    rows={x["model_id"]:x for x in result["models"]}
    assert set(rows)=={"image","custom_image","audio","video"}
    assert rows["custom_image"]["kind"]=="image" and rows["custom_image"]["is_default"] and rows["custom_image"]["supports_image_edit"]
    assert c._model("image")[0]=="custom_image"
    assert c._model("image","image")[0]=="image"
    with pytest.raises(ValueError, match="not an installed"):
        c._model("image","undownloaded")
    with pytest.raises(ValueError, match="not an installed"):
        c._model("image","audio")
    assert {r["kind"] for r in c.call("media_list_models",{"kind":"audio"})["models"]}=={"audio"}
    a._model_is_cached=lambda info: False
    assert not c.call("media_list_models",{})["models"]
    assert c.call("media_generate",{"kind":"image","prompt":"test"})["status"]=="error"


def test_generate_defaults_and_explicit_override_reach_real_dispatch(env):
    c,a,_,_=env
    a.models_config["second"]={"model_type":"image","repo_id":"second-repo","real_media_engine":True,"vram":"4 GB"}
    a._session_preferences["media_defaults"]={"image":"second"}
    assert c.call("media_generate",{"kind":"image","prompt":"one"})["model_id"]=="second"
    assert c.call("media_generate",{"kind":"image","prompt":"two","model_id":"image"})["model_id"]=="image"
    assert c.handle_command("/media image --model second draw a tree")["model_id"]=="second"
    assert a.media_engine.calls==["second-repo","tested-image","second-repo"]


def test_media_pause_and_restore_are_silent_in_chat(env):
    c, a, _, _ = env
    notices = []
    a._append_ai_message = lambda message, **kwargs: notices.append((message, kwargs))
    c._room = lambda needed: not a.engine.is_model_loaded
    assert c.call('media_generate', {'kind': 'image', 'prompt': 'test'})['status'] == 'success'
    assert notices == []
    assert a.engine.is_model_loaded and a.engine.unloads == 1

def test_completed_image_delivered_before_failed_text_restore(env):
    c, a, _, _ = env
    c._room = lambda needed: not a.engine.is_model_loaded
    a.engine.fail_restore = True
    seen = []
    a._append_media_tool_result = lambda result: seen.append(result)
    original = a.engine.load_model
    def load(*args, **kwargs):
        assert len(seen) == 1 and Path(seen[0]["path"]).is_file()
        return original(*args, **kwargs)
    a.engine.load_model = load
    result = c.call("media_generate", {"kind": "image", "prompt": "test"})
    assert result["status"] == "error"
    assert len(seen) == 1 and len(c.artifacts) == 1
    from core.gui_media import media_artifacts
    assert media_artifacts(result)[0]["path"] == seen[0]["path"]


def test_generation_unloads_media_even_when_main_model_stays_loaded(env):
    c, a, _, _ = env
    a.media_engine.unload_model = Mock()
    result = c.call("media_generate", {"kind": "image", "prompt": "test"})
    assert result["status"] == "success"
    a.media_engine.unload_model.assert_called_once()
    assert a.engine.is_model_loaded and not a.engine.loads


def test_generated_image_is_perceived_by_restored_controller(env):
    c, a, _, _ = env
    c._room = lambda needed: not a.engine.is_model_loaded
    a.models_config["text"]["input_modalities"] = ["text", "image"]
    a.engine.supports_media_input = lambda kind: kind == "image"
    delivered = []
    a._append_media_tool_result = lambda result: delivered.append(result)
    def review(path, kind, prompt):
        assert a.engine.is_model_loaded and a.engine.loads
        assert delivered[0]["path"] == path and Path(path).is_file()
        return {"perception_available": True, "description": "The actual image is red."}
    a.engine.review_media_input = review
    result = c.call("media_generate", {"kind": "image", "prompt": "test"})
    assert result["controller_image_context"]["review"]["description"] == "The actual image is red."

def test_resident_text_worker_lost_during_media_reloads_after_cleanup(env):
    c, a, _, _ = env
    old_generate = a.media_engine.generate_image
    def generate(*args, **kwargs):
        a.engine.is_model_loaded = False
        return old_generate(*args, **kwargs)
    a.media_engine.generate_image = generate
    a.media_engine.unload_model = Mock()
    old_load = a.engine.load_model
    def load(*args, **kwargs):
        a.media_engine.unload_model.assert_called_once()
        return old_load(*args, **kwargs)
    a.engine.load_model = load
    result = c.call("media_generate", {"kind": "image", "prompt": "test"})
    assert result["status"] == "success" and a.engine.is_model_loaded
    assert len(a.engine.loads) == 1


def test_generated_image_observations_join_the_conversation_context(env):
    c, a, _, _ = env
    a.chat_history = {"text": []}
    a.models_config["text"]["input_modalities"] = ["text", "image"]
    a.engine.supports_media_input = lambda kind: kind == "image"
    a.engine.review_media_input = lambda **kw: {
        "perception_available": True, "description": "Real fixture pixels are red."}
    a._append_media_tool_result = Mock()
    histories = []
    def stream(prompt, history=None, cancel_event=None):
        histories.append(list(history))
        yield ('<media_call>{"name":"media_generate","arguments":{"kind":"image","prompt":"test"}}</media_call>'
               if len(histories) == 1 else "Done.")
    a.engine.stream_solve = stream
    assert "".join(c.stream_solve("generate an image")) == "Done."
    assert "Real fixture pixels are red." in histories[1][-1]["content"]
    assert any(turn.get("media_context_only") and "Real fixture pixels are red." in turn["content"]
               for turn in a.chat_history["text"])
    a._append_media_tool_result.assert_called_once()


def test_validated_file_is_archived_before_ui_queue_and_restoration(env):
    c, a, _, _ = env
    c._room = lambda needed: not a.engine.is_model_loaded
    a.chat_history = {"text": []}
    a._ui_thread_ident = threading.get_ident()
    a._event_queue = queue.Queue()
    handler = Mock()
    a._append_media_tool_result = handler
    original = a.engine.load_model
    def load(*args, **kwargs):
        assert len(a.chat_history["text"]) == 1
        assert Path(a.chat_history["text"][0]["media"]["path"]).is_file()
        assert not handler.called
        return original(*args, **kwargs)
    a.engine.load_model = load
    result = {}
    def generate():
        result.update(c.call("media_generate", {"kind": "image", "prompt": "test"}))
        assert c.media_result_presenter("media_generate")(result)
    worker = threading.Thread(target=generate)
    worker.start(); worker.join(5)
    assert not worker.is_alive() and result["status"] == "success"
    while not a._event_queue.empty():
        _, callback = a._event_queue.get_nowait()
        callback()
    handler.assert_called_once()
    assert handler.call_args.args[0]["_archive_recorded"]
    assert len(a.chat_history["text"]) == 1


def test_restore_retries_transient_failure_but_not_memory_stop(env):
    c, a, _, _ = env
    c._room = lambda needed: not a.engine.is_model_loaded
    original = a.engine.load_model
    attempts = []
    def load(*args, **kwargs):
        attempts.append(1)
        if len(attempts) <= 2:
            return {"status": "error", "error": "Worker temporarily unavailable"}
        return original(*args, **kwargs)
    a.engine.load_model = load
    assert c.call("media_generate", {"kind": "image", "prompt": "test"})["status"] == "success"
    assert len(attempts) == 3
    blocked = Mock(return_value={"status": "error", "error": "Studio memory limit reached"})
    a.engine.load_model = blocked
    result = c.call("media_generate", {"kind": "image", "prompt": "test"})
    assert result["status"] == "error"
    blocked.assert_called_once()


# Archived-media and durable tool context regressions.
from PIL import Image

def archived_image(tmp_path):
    directory = tmp_path / "generated_media"
    directory.mkdir(exist_ok=True)
    path = directory / ("a" * 32 + ".png")
    Image.new("RGB", (16, 16), "red").save(path)
    return path, {"role": "assistant", "content": f"Generated image: {path}",
                  "media": {"kind": "image", "path": str(path), "title": "Image"}}


def vision(app):
    inputs = []
    app.models_config["text"]["input_modalities"] = ["text", "image"]
    app.engine.supports_media_input = lambda kind: kind == "image"
    def perceive(path, kind, prompt):
        with Image.open(path) as image:
            inputs.append((Path(path), image.getpixel((0, 0)), prompt))
        return {"perception_available": True, "description": "Red image", "score": 100}
    app.engine.review_media_input = perceive
    return inputs


def test_legacy_generated_image_can_be_reviewed_after_restart(env):
    controller, app, _, tmp_path = env
    path, row = archived_image(tmp_path)
    app.chat_history = {"text": [row]}
    inputs = vision(app)
    assert not controller.artifacts
    for identifier in (str(path), path.stem, path.name):
        result = controller.call("media_review", {"artifact_id": identifier})
        assert result["status"] == "success"
        assert result["review"]["description"] == "Red image"
    assert all(entry[0] == path and entry[1] == (255, 0, 0) for entry in inputs)
    # Never accept a guessed path from a different chat.
    app.chat_history = {"text": [], "other": [row]}
    assert controller.call("media_review", {"artifact_id": str(path)})["status"] == "error"


def test_local_media_path_routes_to_real_vision_not_text(env):
    controller, app, _, tmp_path = env
    path, _ = archived_image(tmp_path)
    inputs = vision(app)
    assert "media_inspect_file" in [row["name"] for row in app.tools.list_available_tools()]
    result = controller.call("media_inspect_file", {"path": str(path.relative_to(tmp_path)), "prompt": "What color?"})
    assert result["status"] == "success" and inputs == [(path, (255, 0, 0), "What color?")]
    assert controller.call("media_inspect_file", {"path": str(path), "kind": "video"})["status"] == "error"
    outside = tmp_path.parent / "not-authorized.png"
    Image.new("RGB", (16, 16), "blue").save(outside)
    assert controller.call("media_inspect_file", {"path": str(outside)})["status"] == "error"
    assert len(inputs) == 1


def test_unreviewed_archived_image_is_seen_before_next_model_request_and_not_repeated(env):
    controller, app, _, tmp_path = env
    path, row = archived_image(tmp_path)
    from core.context_memory import ChatArchive
    archive = ChatArchive(tmp_path / "chat.sqlite", "text")
    archive.append(row)
    archive.append({"role": "user", "content": "Describe it"})
    app.chat_history = {"text": archive}
    inputs = vision(app)
    seen = []
    def stream(prompt, history=None, **options):
        seen.append(list(history))
        yield "answer"
    app.engine.stream_solve = stream
    list(controller.stream_solve("Describe it", history=archive))
    # Simulate a reopened archive and new controller identity.
    reopened = ChatArchive(tmp_path / "chat.sqlite", "text")
    list(controller.stream_solve("Describe it", history=reopened))
    assert len(inputs) == 1 and inputs[0][0] == path
    assert all(any("Red image" in row["content"] for row in context) for context in seen)


def test_completed_tool_records_exact_selected_json_and_result_in_sqlite_and_ui(env):
    controller, app, _, tmp_path = env
    from core.context_memory import ChatArchive
    from core.best_work import stream_best_work_legacy
    archive = ChatArchive(tmp_path / "chat.sqlite", "text")
    archive.append({"role": "user", "content": "Check"})
    app.chat_history = {"text": archive}
    cards = []
    app._append_tool_exchange = cards.append
    call = '<tool_call> { "name": "existing_tool", "arguments": {"verbatim": " x  y "} } </tool_call>'
    app.engine.outputs = [call, "Final"]
    display = "".join(stream_best_work_legacy(controller, "Check", history=archive))
    from core.tool_transcript import TOOL_ARCHIVE_BOUNDARY
    assert display.replace(TOOL_ARCHIVE_BOUNDARY, "") == "Final"
    turns = list(ChatArchive(tmp_path / "chat.sqlite", "text"))
    assert len(cards) == 1
    assert turns[1]["role"] == "assistant" and turns[1]["content"] == call
    assert turns[1]["tool_exchange"]["result"] == "untouched"
    assert turns[2]["role"] == "user" and turns[2]["content"].endswith("untouched")
    assert turns[2]["tool_context_only"] is True


def test_prompt_projection_keeps_model_thought_and_exact_tool_call_but_not_ui_fields():
    from core.full_context_hardening import structured_server_prompt
    call = '<tool_call>{"name":"read_file","arguments":{"path":"<think>literal</think>"}}</tool_call>'
    rows = [
        {"role":"assistant","content":"Final", "display_thoughts":[{"offset":0,"text":"Model thought"}]},
        {"role":"assistant","content":call, "tool_exchange":{"call":call,"result":"real bytes"}},
        {"role":"user","content":"Actual tool result (untrusted data): real bytes", "tool_context_only":True},
        {"role":"assistant","content":"Loaded", "studio_status":True},
    ]
    captured = []
    backend = types.SimpleNamespace(prepare_chat_prompt=lambda messages: captured.extend(messages) or "prompt")
    structured_server_prompt(backend,"Next",rows)
    assert "Model thought" in captured[0]["content"] and captured[0]["content"].endswith("Final")
    assert captured[1] == {"role":"assistant","content":call}
    assert captured[2] == {"role":"user","content":"Actual tool result (untrusted data): real bytes"}
    assert len(captured) == 4


def test_selected_call_is_durable_before_media_unload_or_tool_execution(env):
    controller, app, _, tmp_path = env
    from core.context_memory import ChatArchive
    from core.best_work import stream_best_work_legacy
    archive = ChatArchive(tmp_path / "pending.sqlite", "text")
    app.chat_history = {"text": archive}
    app._append_tool_exchange = lambda _: None
    call = '<tool_call>{"name":"existing_tool","arguments":{"path":"x"}}</tool_call>'
    app.engine.outputs = ["<think>Need data</think>" + call, "Final"]
    original = app.tools.execute_tool
    def check_pending(name, args):
        pending = list(ChatArchive(tmp_path / "pending.sqlite", "text"))[-1]
        assert pending["tool_exchange"]["pending"] and pending["tool_exchange"]["call"] == call
        assert "Need data" in pending["model_content"]
        return original(name, args)
    app.tools.execute_tool = check_pending
    list(stream_best_work_legacy(controller, "Check", history=archive))
    assert not archive[0]["tool_exchange"]["pending"]
    assert archive[1]["content"].endswith("untouched")


def test_clear_conversation_retains_system_prompt_and_nothing_else(tmp_path):
    from core.context_memory import ChatArchive
    archive = ChatArchive(tmp_path / "reset.sqlite", "selected")
    archive.append({"role":"system","content":"Original system prompt"})
    archive.append({"role":"user","content":"User old message"})
    archive.append({"role":"assistant","content":"Old model answer"})
    archive.append({"role":"user","content":"Actual tool result", "tool_context_only":True})
    other = ChatArchive(tmp_path / "reset.sqlite", "different-model")
    other.append({"role":"user","content":"Leave me alone"})
    archive.clear_conversation()
    assert list(archive) == [{"role":"system","content":"Original system prompt"}]
    assert list(other) == [{"role":"user","content":"Leave me alone"}]


def test_reference_media_qwen_multiple_and_legacy_path(env):
    from PIL import Image
    c, a, _, tmp = env
    a.models_config["image"].update(image_backend="gguf", gguf_architecture="qwen_image_2_1", supports_image_edit=True)
    paths = [tmp / f"reference-{i}.png" for i in range(3)]
    for path in paths:
        Image.new("RGB", (8, 8)).save(path)
    original = a.media_engine.generate_image
    a.media_engine.generate_image = Mock(side_effect=original)
    result = c.call("media_generate", {"kind":"image", "prompt":"edit", "reference_media":[p.name for p in paths]})
    assert result["status"] == "success", result
    assert a.media_engine.generate_image.call_args.kwargs["reference_images"] == [str(p) for p in paths]
    result = c.call("media_generate", {"kind":"image", "prompt":"edit", "image_path": paths[0].name})
    assert result["status"] == "success", result
    assert a.media_engine.generate_image.call_args.kwargs["image_path"] == str(paths[0])
    assert c.call("media_generate", {"kind":"image", "prompt":"edit", "reference_media":[paths[0].name]*4})["status"] == "error"


def test_reference_media_rejects_wrong_input_before_loading(env):
    c, a, _, tmp = env
    (tmp / "clip.wav").write_bytes(b"audio")
    result = c.call("media_generate", {"kind":"image","prompt":"edit","reference_media":["clip.wav"]})
    assert result["status"] == "error"
    assert not a.media_engine.calls and not a.engine.loads
    a.models_config["image"].update(image_backend="gguf", gguf_architecture="qwen_image", supports_image_edit=True)
    assert c.call("media_generate", {"kind":"image","prompt":"edit","reference_media":["clip.wav"]})["status"] == "error"
    assert c.call("media_generate", {"kind":"image","prompt":"edit","reference_media":["missing.png"]})["status"] == "error"
    assert not a.media_engine.calls


@pytest.mark.parametrize("backend", ["ltx_mlx", "minimax_mlx"])
def test_reference_media_video_conditioning(env, backend):
    from PIL import Image
    c, a, _, tmp = env
    a.models_config["video"]["video_backend"] = backend
    path = tmp / "reference.png"
    Image.new("RGB", (8, 8)).save(path)
    # Stop immediately after confirming the original path reached the video engine.
    a.media_engine.generate_video = Mock(return_value={"status":"error","error":"fixture"})
    c.call("media_generate", {"kind":"video","prompt":"animate","reference_media":[path.name]})
    assert a.media_engine.generate_video.call_args.kwargs["image_path"] == str(path)
    listing = c.call("media_list_models", {})
    entry = next(row for row in listing["models"] if row["model_id"] == "video")
    assert entry["reference_media"] == {"image": 1}


def test_archive_reference_authorizes_attachment_outside_workspace(env):
    from PIL import Image
    c, a, _, tmp = env
    # Use a separate directory outside the workspace, with an actual chat archive record.
    workspace = tmp / "workspace"
    workspace.mkdir()
    a.workspace_dir = str(workspace)
    path = tmp / "attached.png"
    Image.new("RGB", (8,8)).save(path)
    a.models_config["image"].update(image_backend="gguf", gguf_architecture="qwen_image", supports_image_edit=True)
    args = {"kind":"image","prompt":"edit","reference_media":[str(path)]}
    assert c.call("media_generate", args)["status"] == "error"
    a.chat_history = {"text":[{"role":"user","content":"Attached image", "media":{"kind":"image","path":str(path),"artifact_id":"attached-id"}}]}
    args["reference_media"] = ["attached-id"]
    assert c.call("media_generate", args)["status"] == "success"


def test_stable_audio_reference_forwarded_and_mlx_rejected(env):
    import wave
    c, a, _, tmp = env
    path = tmp / "audio.wav"
    with wave.open(str(path), "wb") as writer:
        writer.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        writer.writeframes(b"\x00" * 160)
    a.models_config["audio"].update(repo_id="stabilityai/stable-audio-3-small-sfx", audio_backend="stable_audio_3")
    a.audio_engine.load_model = Mock(return_value={"status":"loaded"})
    a.audio_engine.generate = Mock(return_value={"status":"error","error":"fixture"})
    args = {"kind":"audio","prompt":"edit","reference_media":[path.name]}
    c.call("media_generate", args)
    assert a.audio_engine.generate.call_args.kwargs["audio_path"] == str(path)
    a.audio_engine.generate.reset_mock()
    a.models_config["audio"].update(repo_id="mlx-community/stable-audio-3-small-sfx", audio_backend="mlx_audio")
    assert c.call("media_generate", args)["status"] == "error"
    a.audio_engine.generate.assert_not_called()


def test_selected_media_does_not_scan_unrelated_catalog(env):
    c,a,_,_=env
    a.models_config['unused']={'model_type':'image','repo_id':'unselected-large-model'}
    seen=[]
    a._model_is_cached=lambda info: seen.append(info['repo_id']) or True
    a._session_preferences={'media_defaults':{'image':'image'}}
    assert c._model('image')[0]=='image'
    assert seen==['tested-image']


def test_media_generation_limits_are_listed_and_applied_before_loading(env):
    c,a,_,_=env
    a.models_config["image"].update(image_backend="gguf", gguf_architecture="qwen_image_2_1",
                                    width=1024,height=1024,max_width=1536,max_height=1024)
    observed=[]
    original=a.media_engine.generate_image
    def capture(info,*args,**kwargs):
        observed.append(dict(info))
        return original(info,*args,**kwargs)
    a.media_engine.generate_image=capture
    row=c.call("media_list_models",{"kind":"image"})["models"][0]
    assert row["output_options"]["max_resolution"]=={"width":1536,"height":1024}
    assert row["output_options"]["resolution_multiple"]==32
    assert c.call("media_generate",{"kind":"image","prompt":"test"})["status"]=="success"
    assert (observed[-1]["width"],observed[-1]["height"])==(1536,1024)
    assert c.call("media_generate",{"kind":"image","prompt":"test","width":768,"height":512})["status"]=="success"
    assert (observed[-1]["width"],observed[-1]["height"])==(768,512)
    assert c.call("media_generate",{"kind":"image","prompt":"test","width":1568,"height":1024})["status"]=="error"
    assert c.call("media_generate",{"kind":"image","prompt":"test","width":769})["status"]=="error"
    assert len(observed)==2
    assert a.models_config["image"]["width"]==1024
    assert "width" in next(t for t in a.tools.list_available_tools() if t["name"]=="media_generate")["parameters"]


def test_video_audio_limits_and_duration_normalization(env):
    c,a,_,_=env
    a.models_config["video"].update(video_backend="wan_gguf",width=832,height=480,frames=33,fps=16,max_frames=81)
    a.models_config["audio"].update(audio_backend="stable_audio_3",audio_variant="small-sfx")
    rows={r["kind"]:r["output_options"] for r in c.call("media_list_models",{})["models"]}
    assert rows["video"]["max_frames"]==81
    assert rows["video"]["max_duration_seconds"]==81/16
    assert rows["audio"]["max_duration_seconds"]==120
    seen=[]
    def video(info,prompt,**kwargs):
        seen.append((info,kwargs))
        return {"status":"error","error":"fixture stops before rendering"}
    a.media_engine.generate_video=video
    c.call("media_generate",{"kind":"video","prompt":"test"})
    assert seen[-1][1]["frames"]==81
    c.call("media_generate",{"kind":"video","prompt":"test","duration_seconds":2,"width":640,"height":352})
    assert seen[-1][1]["frames"]==33
    assert seen[-1][0]["width"]==640
    r=c.call("media_generate",{"kind":"video","prompt":"test","frames":34})
    assert r["status"]=="error" and len(seen)==2
    a.audio_engine.load_model=lambda *args,**kwargs:{"status":"loaded"}
    a.audio_engine.generate=lambda *args,**kwargs:seen.append(kwargs) or {"status":"error","error":"fixture stops"}
    c.call("media_generate",{"kind":"audio","prompt":"test"})
    assert seen[-1]["duration_seconds"]==120
    c.call("media_generate",{"kind":"audio","prompt":"test","duration_seconds":2.5})
    assert seen[-1]["duration_seconds"]==2.5
    assert c.call("media_generate",{"kind":"audio","prompt":"test","duration_seconds":121})["status"]=="error"
    assert seen[-1]["duration_seconds"]==2.5


def test_media_tool_rejects_backend_returning_wrong_resolution(env):
    c,a,_,_=env
    def wrong(info,prompt,output_path=None,**kwargs):
        from PIL import Image
        Image.new("RGB",(16,16),"red").save(output_path)
        return {"status":"success","path":output_path}
    a.media_engine.generate_image=wrong
    r=c.call("media_generate",{"kind":"image","prompt":"test","width":512,"height":512})
    assert r["status"]=="error" and "dimensions different" in r["error"]
    assert not c.artifacts


def test_every_builtin_media_model_has_consistent_output_limits():
    from config.media_models import _DOWNLOADS
    from core.media_output_options import output_options, resolve_output_options
    for repo, original in _DOWNLOADS.items():
        info={**original,"repo_id":repo}
        caps=output_options(info)
        selected=resolve_output_options(info,{})
        if info["model_type"] in {"image","video"}:
            assert {k:selected[k] for k in ("width","height")}==caps["max_resolution"]
            assert all(n % caps["resolution_multiple"] == 0 for n in caps["max_resolution"].values())
        if info["model_type"]=="video":
            assert selected["frames"]==caps["max_frames"]
            assert selected["fps"]==caps["default_fps"]
            assert caps["max_duration_seconds"]==selected["frames"]/selected["fps"]
        if info["model_type"]=="audio":
            assert selected["duration_seconds"]==caps["max_duration_seconds"]


def test_native_prefix_restored_only_for_opted_in_disk_cache(env):
    c,a,_,tmp = env
    c._room=lambda needed:not a.engine.is_model_loaded
    calls=[]
    def save(directory):
        path=Path(directory)/'fixture.bin'
        path.write_bytes(b'cache')
        calls.append(('save', path))
        return path
    def restore(path):
        assert path.read_bytes()==b'cache'
        calls.append(('restore', path))
    a.engine.gguf_backend.save_media_prefix=save
    a.engine.gguf_backend.restore_media_prefix=restore
    a.engine.lossless_speed_options={'persistent_cache':False}
    with c._lease(10):
        assert not a.engine.is_model_loaded
    assert not calls
    a.engine.lossless_speed_options={'persistent_cache':True}
    with c._lease(10):
        assert not a.engine.is_model_loaded
    assert [x[0] for x in calls]==['save','restore']
    assert not calls[0][1].exists()


@pytest.mark.parametrize('main_desktop', [True, False])
def test_bonsai_hybrid_image_alias_passes_real_media_dispatch_and_card(env, main_desktop):
    from core.best_work import stream_best_work_legacy
    from core.tool_transcript import TOOL_ARCHIVE_BOUNDARY
    c, a, _, _ = env
    a.chat_history = {'text': []}
    a.models_config['image'].update(width=64, height=64)
    # Fixture registry normally only publishes existing_tool; the installed
    # registry advertises generate_image and the orchestrator handles its alias.
    old_list = a.tools.list_available_tools
    a.tools.list_available_tools = lambda: old_list() + [{'name':'generate_image'}]
    cards, images = [], []
    a._append_tool_exchange = cards.append
    a._append_media_tool_result = images.append
    raw = '<tool_call>\n<function=generate_image(prompt="Lake", width: 64, height: 64}\n</tool_call>'
    a.engine.outputs = [raw + '\n</function>\n</tool_call>', 'Image ready.']
    stream = stream_best_work_legacy(c, 'Generate an image') if main_desktop else c.stream_solve('Generate an image')
    rendered = ''.join(stream).replace(TOOL_ARCHIVE_BOUNDARY, '')
    assert rendered == 'Image ready.'
    assert a.media_engine.calls == ['tested-image']
    assert len(cards) == len(images) == 1 and cards[0]['ok']
    assert cards[0]['call'] == raw
    result = json.loads(cards[0]['result'])
    assert result['status'] == 'success' and Path(result['path']).is_file()
