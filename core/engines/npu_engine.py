"""Local, isolated NPU text export adapter. Never substitutes model weights."""
from __future__ import annotations

import json
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

from accelerator_runtime import gui_child_options
from core.generation_metrics import TokenMeter
from core.npu_acceleration import inspect_npu_artifact
from core.npu_worker import PREFIX


class NPUChatPrompt(str):
    _smartai_formatted_chat = True

    def __new__(cls, messages, *, allow_images=False):
        rows = list(messages)
        if any(not isinstance(row, dict) or not isinstance(row.get('content'), str) for row in rows):
            raise ValueError('NPU exports accept structured text messages, plus explicitly authorized local images when supported.')
        if any('image_path' in row and (not allow_images or not isinstance(row['image_path'], str)
                                        or not Path(row['image_path']).is_absolute())
               for row in rows):
            raise ValueError('Image paths require explicit local attachment authorization.')
        return super().__new__(cls, json.dumps(rows, ensure_ascii=False))

    @property
    def messages(self):
        return json.loads(str(self))


class NPUTextBackend:
    runtime = 'npu_text'
    publisher_chat_template = True
    can_train = supports_learning_modes = supports_entropy = False
    input_modalities = {'text'}
    learning_unavailable_reason = 'Vendor NPU exports are inference-only.'
    token_count_kind = 'exact_chat'
    entropy_kind = 'unavailable'

    def __init__(self, model_path, model_info=None):
        self.model_path = str(model_path)
        self.model_info = inspect_npu_artifact(model_path) or {}
        self.input_modalities = set(self.model_info.get('input_modalities', ['text']))
        self.enabled = False
        self.context_tokens = self.model_info.get('default_context', 1024)
        self.model = self.tokenizer = self.processor = None
        self.is_loaded = False
        self.last_error = ''
        self.last_generation = {}
        self.last_usage = {}
        self.memory_placement = {}
        self.plan = {}
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._process = None
        self._events = None

    def _reader(self, proc, events):
        try:
            for line in proc.stdout:
                if line.startswith(PREFIX):
                    events.put(json.loads(line[len(PREFIX):]))
        except (OSError, ValueError) as exc:
            events.put({'kind':'error','message':str(exc)})
        finally:
            events.put({'kind':'error','message':'Vendor inference worker exited.'})

    def _read(self, cancelled=None, deadline=None):
        import psutil
        while True:
            if self._stop.is_set() or (cancelled and cancelled()):
                raise RuntimeError('NPU request cancelled.')
            if psutil.virtual_memory().available < 3.5 * 1024**3:
                raise RuntimeError('NPU inference stopped at the 3.5 GiB system memory safety floor.')
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError('NPU runtime timed out.')
            try:
                event = self._events.get(timeout=.1)
            except queue.Empty:
                continue
            if event['kind'] == 'error':
                raise RuntimeError(event['message'])
            return event

    def load_model(self, progress=None, cancelled=None, context_tokens=None):
        with self._lock:
            self.unload_model()
            self._stop.clear()
            try:
                if not self.model_info:
                    raise ValueError('Not an admitted local NPU text export.')
                self.n_ctx = min(int(context_tokens or self.context_tokens), self.model_info['max_context'])
                args = [sys.executable, str(Path(__file__).resolve().parents[1] / 'npu_worker.py'), '--model', self.model_path,
                        '--context', str(self.n_ctx)]
                if self.enabled:
                    args.append('--enabled')
                if progress:
                    progress('Preparing selected vendor model on explicit NPU' if self.enabled else 'Preparing same export on compatible GPU or CPU')
                self._events = queue.Queue()
                self._process = subprocess.Popen(args, cwd=Path(__file__).resolve().parents[2],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                    encoding='utf-8', bufsize=1, **gui_child_options(redirect=False))
                threading.Thread(target=self._reader, args=(self._process,self._events), daemon=True).start()
                event = self._read(cancelled, time.monotonic()+600)
                if event['kind'] != 'ready':
                    raise RuntimeError('Unexpected vendor runtime handshake.')
                self.plan = event['plan']
                self.is_loaded = True
                self.model = self
                message = f"Selected export loaded on {self.plan['device']}; MTP unavailable. Generation not yet verified."
                if self.plan.get('fallback_from'):
                    message += f" {self.plan['fallback_from']} could not load this export; same-model CPU fallback."
                if self.plan.get('gpu_role_devices'):
                    message += f" Strict GPU roles loaded: {', '.join(self.plan['gpu_role_devices'])}."
                elif self.plan.get('gpu_role_fallback'):
                    message += " GPU encoder load failed; using the original NPU language route."
                self.memory_placement = {'message': message}
                return True
            except Exception as exc:
                self.last_error = str(exc)
                self.unload_model()
                return False

    def unload_model(self):
        self._stop.set()
        with self._lock:
            proc = self._process
            if proc and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
            self._process = None
            self.is_loaded = False
            self.model = None
            self._stop.clear()

    def owned_process_ids(self):
        return [self._process.pid] if self._process and self._process.poll() is None else []

    def cancel_current_request(self):
        self._stop.set()
        return True

    cancel_generation = cancel_current_request

    def _messages(self, prompt):
        if isinstance(prompt, NPUChatPrompt):
            rows = prompt.messages
            return NPUChatPrompt(rows, allow_images=self.supports_media_input('image')).messages
        if isinstance(prompt, (list, tuple)):
            return NPUChatPrompt(prompt).messages
        if isinstance(prompt, str) and not getattr(prompt, '_smartai_formatted_chat', False):
            return [{'role':'user','content':prompt}]
        raise ValueError('Unsupported NPU prompt format.')

    def prepare_chat_prompt(self, messages):
        return NPUChatPrompt(messages)

    def prepare_archive_prompt(self, messages):
        if not self.supports_media_input('image'):
            return self.prepare_chat_prompt(messages)
        return NPUChatPrompt(messages, allow_images=True)

    def format_messages(self, messages, *, tokenize=False, add_generation_prompt=True, tools=None, **kwargs):
        if tokenize or not add_generation_prompt or tools:
            raise ValueError('NPU export supports structured text chat generation only.')
        return self.prepare_chat_prompt(messages)

    def _send(self, request):
        if not self.is_loaded:
            raise RuntimeError('Load the selected vendor model first.')
        self._process.stdin.write(json.dumps(request, ensure_ascii=False)+'\n')
        self._process.stdin.flush()

    def wrap_prompt(self, prompt, max_tokens=None):
        wrapped = NPUChatPrompt(self._messages(prompt), allow_images=self.supports_media_input('image'))
        wrapped._smartai_api_max_tokens = max_tokens
        wrapped._smartai_api_request = True
        return wrapped

    def api_prompt_count(self, prompt, speedups=None):
        return self.count_tokens(prompt)

    def count_tokens(self, messages):
        with self._lock:
            self._send({'op':'count','messages':self._messages(messages)})
            try:
                return int(self._read(deadline=time.monotonic()+120)['tokens'])
            except Exception:
                self.unload_model()
                raise

    def stream_generate_tokens(self, prompt, max_tokens=0, temperature=.65, top_p=.92,
                               stop_at_tool_boundary=False, cancelled=None):
        with self._lock:
            self._stop.clear()
            api_limit = getattr(prompt, '_smartai_api_max_tokens', None)
            if type(api_limit) is int and api_limit > 0:
                max_tokens = min(max_tokens, api_limit) if max_tokens else api_limit
            meter = TokenMeter(self, source=self.runtime)
            done = False
            self.last_generation = {'status':'streaming'}
            try:
                self._send({'op':'generate','messages':self._messages(prompt),
                    'max_tokens':int(max_tokens),'temperature':float(temperature),'top_p':float(top_p),'stop_at_tool_boundary':bool(stop_at_tool_boundary)})
                while True:
                    event = self._read(cancelled, time.monotonic()+180)
                    if event['kind'] == 'done':
                        meter.observe(count=event['tokens'], prompt_tokens=event['prompt_tokens'],
                                      rate=event.get('decode_tps'))
                        self.last_generation = {'status':'completed', **event}
                        self.last_usage = {'prompt_tokens':event['prompt_tokens'], 'completion_tokens':event['tokens']}
                        message = ('NPU language generation verified; vision may run on CPU'
                                   if event.get('npu_scope') == 'language_model' and event['npu_executed']
                                   else 'NPU generation verified' if event['npu_executed']
                                   else f"GPU generation verified ({event.get('execution_device')}); NPU off"
                                   if event.get('gpu_executed')
                                   else 'CPU generation; NPU off')
                        if event.get('npu_scope') == 'language_model' and event['npu_executed']:
                            if event.get('gpu_vision_executed'):
                                message = f"NPU language generation and GPU vision verified ({event['gpu_role_devices']['vision_embeddings']})"
                            elif event.get('gpu_role_devices'):
                                message = 'NPU language generation verified; strict GPU vision loaded, no image used'
                        if event['tokens'] <= 0:
                            message = f"No generated tokens on {event.get('execution_device') or self.plan.get('device', 'unknown')}; generation not verified."
                        if self.plan.get('fallback_from'):
                            message += '; same-model GPU-to-CPU load fallback.'
                        self.memory_placement = {'message': message}
                        done = True
                        break
                    if event['kind'] == 'token':
                        meter.observe(delta=event['delta'])
                    if event.get('text'):
                        meter.observe(text=True)
                        yield event['text']
            finally:
                meter.finish()
                if not done:
                    self.unload_model()

    def generate_branches(self, prompt, branch_count=1, max_tokens=0, temperature=.65, top_p=.92,
                          progress_callback=None, stop_at_tool_boundary=False, cancelled=None, **kwargs):
        temperatures = temperature if isinstance(temperature, (list, tuple)) else [temperature]
        return [''.join(self.stream_generate_tokens(prompt, max_tokens, temperatures[i%len(temperatures)], top_p,
                      stop_at_tool_boundary, cancelled)) for i in range(branch_count)]

    def configure_auto_speed(self, enabled=True, **kwargs):
        return {'status':'unavailable', 'message':'This export does not expose Studio native MTP acceleration.'}

    def get_speculative_telemetry(self):
        return {'mode':'none','active':False,'reason':'The selected vendor graph has no verified MTP implementation.'}

    def training_ready(self):
        return False

    def supports_media_input(self, kind):
        return str(kind).lower() in self.input_modalities and str(kind).lower() == 'image'

    def review_media_input(self, path, kind, prompt=''):
        # Called only through the controller's authorized attachment/workspace/
        # archived-media path. Review itself is stateless and cannot replace chat.
        if not self.supports_media_input(kind):
            return {'perception_available': False, 'reason': 'This exact export does not support this media type.'}
        wrapped = self.prepare_archive_prompt([{'role': 'user',
                    'content': prompt or 'Describe the actual image accurately.',
                    'image_path': str(Path(path).resolve(strict=True))}])
        count = self.count_tokens(wrapped)
        limit = min(512, self.n_ctx-count)
        if limit <= 0:
            raise ValueError('Image exceeds the selected model context.')
        review = ''.join(self.stream_generate_tokens(wrapped, max_tokens=limit))
        return {'perception_available': bool(review.strip()), 'review': review,
                'input_tokens': self.last_usage.get('prompt_tokens'),
                'completion_tokens': self.last_usage.get('completion_tokens')}


    def calculate_token_entropy(self, prompt):
        raise RuntimeError('Vendor NPU export does not expose full-vocabulary entropy.')
