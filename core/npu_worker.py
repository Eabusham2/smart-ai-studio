"""Isolated vendor-model worker. JSON line IPC; no external network or weight downloads."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Direct worker invocation intentionally avoids the parent package initializer:
# that initializes unrelated MLX/Torch/runtime wrappers before a device probe.
# Give only this subprocess the local core package search path.
if __name__ == '__main__' and not __package__:
    import types
    package = types.ModuleType('core')
    package.__path__ = [str(Path(__file__).resolve().parent)]
    package.__package__ = 'core'
    sys.modules['core'] = package

from core.npu_acceleration import (inspect_npu_artifact, npu_execution_plan,
                                   probe_npu_backends, openvino_cache_directory, qnn_provider_plugin, probe_openvino_gpu)

PREFIX = 'SMARTAI_NPU:'


def emit(event):
    print(PREFIX + json.dumps(event, ensure_ascii=False, allow_nan=False), flush=True)


def _limit(context, prompt_tokens, requested):
    remaining = context - prompt_tokens
    if remaining <= 0:
        raise ValueError('Prompt exceeds the selected NPU context; no history was silently discarded.')
    if requested > remaining:
        raise ValueError('Requested generation exceeds the remaining selected context.')
    return requested if requested > 0 else remaining


def _scalar_count(ids):
    if hasattr(ids, 'size'):
        return int(ids.size)
    return len(ids)


class OpenVINORunner:
    def __init__(self, root, plan, context, genai):
        device = plan['device']
        self.device = device
        self.context = context
        self.active = device == 'NPU'
        # Retain the selected context. OPTIMIZE_SIZE caches the compiled
        # graph without duplicating model weights.
        props = {'MAX_PROMPT_LEN': context, 'MIN_RESPONSE_LEN': 128,
                 'PREFILL_HINT': 'DYNAMIC', 'GENERATE_HINT': 'BEST_PERF'} if self.active else {}
        cache = openvino_cache_directory(root, plan, props, getattr(genai, '__version__', None))
        if cache is not None:
            try:
                self.pipeline = genai.LLMPipeline(
                    root, device, **props, CACHE_DIR=str(cache), CACHE_MODE='OPTIMIZE_SIZE')
            except (RuntimeError, OSError, TypeError, ValueError):
                # Older runtimes, corrupted blobs or cache I/O must not stop
                # the same explicit NPU from running the selected model.
                self.pipeline = genai.LLMPipeline(root, device, **props)
        else:
            self.pipeline = genai.LLMPipeline(root, device, **props)
        self.tokenizer = self.pipeline.get_tokenizer()

    def prepare(self, messages):
        rendered = self.tokenizer.apply_chat_template(messages, True)
        return self.tokenizer.encode(rendered, add_special_tokens=False)

    def count(self, messages):
        return _scalar_count(self.prepare(messages).input_ids)

    def generate(self, messages, max_tokens, temperature, top_p, send, stop_at_tool_boundary=False):
        inputs = self.prepare(messages)
        count = _scalar_count(inputs.input_ids)
        limit = _limit(self.context, count, max_tokens)
        config = {'max_new_tokens': limit, 'do_sample': temperature > 0}
        if temperature > 0:
            config.update(temperature=float(temperature), top_p=float(top_p))
        stopper = None
        if stop_at_tool_boundary:
            from core.tool_boundary_stop import ToolBoundaryStopper
            stopper = ToolBoundaryStopper()
        def stream(text):
            if not text:
                return False
            prior = len(stopper.text) if stopper else 0
            stopped = bool(stopper and stopper.feed(text))
            piece = stopper.text[prior:] if stopper else str(text)
            if piece:
                send({'kind': 'text', 'text': piece})
            return stopped
        result = self.pipeline.generate(inputs, streamer=stream, **config)
        metrics = result.perf_metrics
        tokens = int(metrics.get_num_generated_tokens())
        return {'tokens': tokens, 'prompt_tokens': int(metrics.get_num_input_tokens()),
                'decode_tps': float(metrics.get_throughput().mean),
                'npu_executed': self.active and tokens > 0, 'mtp_executed': False,
                'execution_device': self.device, 'gpu_executed': self.device.split('.')[0] == 'GPU' and tokens > 0}


class OpenVINOVLMRunner(OpenVINORunner):
    """LFM3-VL: local exact export with actual image tensors in full history."""

    def __init__(self, root, plan, context, genai, *, tensor_factory=None):
        self.device = plan['device']
        self.context = context
        self.active = self.device == 'NPU'
        self.genai = genai
        if tensor_factory is None:
            from openvino import Tensor
            tensor_factory = Tensor
        self.tensor_factory = tensor_factory
        props = {'MAX_PROMPT_LEN': context, 'MIN_RESPONSE_LEN': 128,
                 'PREFILL_HINT': 'DYNAMIC', 'GENERATE_HINT': 'BEST_PERF'} if self.active else {}
        cache = openvino_cache_directory(root, plan, props, getattr(genai, '__version__', None))
        self.gpu_role_devices = {}
        self.gpu_role_fallback = None
        gpu = plan.get('vision_gpu') if self.active else None
        # MODEL_PROPERTIES role overrides are passed to AUTO. The OpenVINO
        # typed device.priorities key is MULTI_DEVICE_PRIORITIES, not the
        # similarly named but ineffective DEVICE_PRIORITIES string.
        strict = {'MULTI_DEVICE_PRIORITIES': gpu,
                  'ENABLE_STARTUP_FALLBACK': False,
                  'ENABLE_RUNTIME_FALLBACK': False}
        roles = {'vision_embeddings': strict} if gpu else {}
        def launch(extra, role_properties=None):
            if self.active:
                config = {'DEVICE_PROPERTIES': {'NPU': {**props, **extra}}}
                if role_properties:
                    config['MODEL_PROPERTIES'] = role_properties
                return genai.VLMPipeline(root, self.device, config=config)
            return genai.VLMPipeline(root, self.device)
        cache_properties = {'CACHE_DIR': str(cache), 'CACHE_MODE': 'OPTIMIZE_SIZE'} if cache is not None else {}
        self.pipeline = None
        if roles:
            try:
                self.pipeline = launch(cache_properties, roles)
                self.gpu_role_devices = {role: gpu for role in roles}
            except (RuntimeError, OSError, TypeError, ValueError) as exc:
                # Same selected NPU language graph; default GenAI encoder
                # routing remains supported if strict GPU role compilation fails.
                self.gpu_role_fallback = str(exc)
        if self.pipeline is None:
            if cache_properties:
                try:
                    self.pipeline = launch(cache_properties)
                except (RuntimeError, OSError, TypeError, ValueError):
                    self.pipeline = launch({})
            else:
                self.pipeline = launch({})
        self.tokenizer = self.pipeline.get_tokenizer()

    @staticmethod
    def image_tokens(width, height):
        # Exact LFM3-VL 2026.5.1 image-only encoder geometry: 16px patch,
        # 2x2 merge, 65,536..16,777,216 pixel resize limits. Match nearbyint
        # ties-to-even; never resize the user's original outside GenAI.
        import math
        factor = 32
        if min(height, width) <= 0:
            raise ValueError('Empty image.')
        if min(height, width) < factor:
            scale = max(factor / height, factor / width)
            height, width = int(height * scale), int(width * scale)
        if max(height, width) / min(height, width) > 200:
            raise ValueError('LFM3-VL image aspect ratio exceeds 200.')
        h, w = round(height / factor)*factor, round(width / factor)*factor
        if h*w > 16777216:
            beta = math.sqrt(height*width / 16777216)
            h, w = max(factor, math.floor(height/beta/factor)*factor), max(factor, math.floor(width/beta/factor)*factor)
        elif h*w < 65536:
            beta = math.sqrt(65536 / (height*width))
            h, w = math.ceil(height*beta/factor)*factor, math.ceil(width*beta/factor)*factor
        return h*w // (factor*factor)

    def prepare_history(self, messages, *, tensors=False):
        from PIL import Image
        rows, images, image_counts = [], [], []
        estimate_rows = []
        for row in messages:
            content = row.get('content')
            if not isinstance(content, str):
                raise ValueError('OpenVINO VLM expects structured text and local image attachments.')
            if any(tag in content for tag in ('<ov_genai_image_', '<ov_genai_video_', '<ov_genai_audio_',
                                               '<|image|>', '<|video|>')):
                raise ValueError('Use an actual attachment rather than handwritten media tokens.')
            original = {k: v for k, v in row.items() if k != 'image_path'}
            if row.get('image_path'):
                path = Path(row['image_path'])
                if not path.is_absolute() or not path.is_file():
                    raise ValueError('Archived image is missing; cannot discard it from context.')
                with Image.open(path) as image:
                    if getattr(image, 'is_animated', False):
                        raise ValueError('Animated images are not supported by this route.')
                    n = self.image_tokens(*image.size)
                    image_counts.append(n)
                    if tensors:
                        import numpy as np
                        images.append(self.tensor_factory(np.asarray(image.convert('RGB'))[None, ...].copy()))
                # Universal media tags are GenAI's documented text representation.
                # Keep every historical content entry a string: the LFM3 stateful
                # route rejects prior multipart arrays when replaying full history.
                original['content'] = f'<ov_genai_image_{len(image_counts)-1}>' + content
                # GenAI only normalizes media on user rows. Artifact cards are
                # UI metadata, not assistant-authored text; preserve their label
                # in a user-context row so the real image can be encoded.
                original['role'] = 'user'
                # LFM3 template expands the image placeholder to one native image
                # tag per visual token; count that expansion before generation.
                estimate_rows.append({**original, 'content': '<|vision_start|>' +
                    '<|image|>' * n + '<|vision_end|>' + content})
            else:
                estimate_rows.append(original)
            rows.append(original)
        estimate = self.genai.ChatHistory(estimate_rows)
        rendered = self.tokenizer.apply_chat_template(estimate, True)
        count = _scalar_count(self.tokenizer.encode(rendered, add_special_tokens=False).input_ids)
        return rows, images, count

    def count(self, messages):
        return self.prepare_history(messages)[2]

    def generate(self, messages, max_tokens, temperature, top_p, send, stop_at_tool_boundary=False):
        count = self.count(messages)
        limit = _limit(self.context, count, max_tokens)
        rows, images, verified_count = self.prepare_history(messages, tensors=True)
        if verified_count != count:
            raise ValueError('Attachment geometry changed during request.')
        config = {'max_new_tokens': limit, 'do_sample': temperature > 0}
        if temperature > 0:
            config.update(temperature=float(temperature), top_p=float(top_p))
        stopper = None
        if stop_at_tool_boundary:
            from core.tool_boundary_stop import ToolBoundaryStopper
            stopper = ToolBoundaryStopper()
        def stream(text):
            prior = len(stopper.text) if stopper else 0
            stopped = bool(stopper and stopper.feed(text))
            piece = stopper.text[prior:] if stopper else str(text or '')
            if piece:
                send({'kind': 'text', 'text': piece})
            return stopped
        # Each Studio request is authoritative full history; reset GenAI's
        # conversation-local media cache instead of accidentally reusing media
        # from another tab/branch or supplying duplicate new-image indices.
        self.pipeline.finish_chat()
        try:
            # New GenAI media tensors belong only to the last user row.
            # Re-register historical image embeddings on their exact original
            # turns before replaying actual stored assistant/user text.
            history = self.genai.ChatHistory([])
            final_images = []
            image_index = 0
            last_user = max((i for i, row in enumerate(rows) if row['role'] == 'user'), default=-1)
            for i, row in enumerate(rows):
                history.append(row)
                if f'<ov_genai_image_{image_index}>' in row['content']:
                    tensor = images[image_index]
                    image_index += 1
                    if i != last_user:
                        self.pipeline.generate(history, images=[tensor], max_new_tokens=1, do_sample=False)
                    else:
                        final_images.append(tensor)
            if image_index != len(images):
                raise RuntimeError('A historical image was not registered; refusing to discard context.')
            result = self.pipeline.generate(history, images=final_images, streamer=stream, **config)
            metrics = result.perf_metrics
            tokens = int(metrics.get_num_generated_tokens())
            return {'tokens': tokens, 'prompt_tokens': int(metrics.get_num_input_tokens()),
                    'decode_tps': float(metrics.get_throughput().mean),
                    'npu_executed': self.active and tokens > 0, 'mtp_executed': False,
                    'npu_scope': 'language_model' if self.active else 'none',
                    'execution_device': self.device, 'gpu_executed': self.device.split('.')[0] == 'GPU' and tokens > 0,
                    'gpu_role_devices': self.gpu_role_devices,
                    'gpu_vision_executed': bool(images and tokens > 0 and 'vision_embeddings' in self.gpu_role_devices)}
        finally:
            self.pipeline.finish_chat()


class ORTGenAIRunner:
    def __init__(self, root, plan, context, og):
        self.context = context
        self.active = plan['device'] == 'NPU'
        self.device = plan['device']
        self.og = og
        # A verified strict provider-specific export is passed unchanged; no
        # arbitrary runtime or CPU fallback is injected for NPU requests.
        if self.active and plan['vendor'] == 'qualcomm':
            plugin = qnn_provider_plugin()
            register = getattr(og, 'register_execution_provider_library', None)
            if plugin is not None and callable(register):
                register(*plugin)
        cfg = og.Config(root)
        if self.active and plan.get('npu_provider') == 'ryzenai':
            # AMD's official NPU-only configs omit the generic ORT fallback
            # entry; enforce it in memory, never rewrite the selected export.
            if not callable(getattr(cfg, 'overlay', None)):
                raise RuntimeError('RyzenAI NPU requires runtime support for strict CPU fallback configuration.')
            cfg.overlay(json.dumps({'model': {'decoder': {'session_options':
                {'session.disable_cpu_ep_fallback': '1'}}}}))
        if not self.active:
            cfg.clear_providers()
            # The CPU run is allowed only if the same export supports CPU.
            # Context-only graphs may fail; they are never replaced.
            if callable(getattr(cfg, 'overlay', None)):
                cfg.overlay(json.dumps({'model': {'decoder': {'session_options':
                    {'session.disable_cpu_ep_fallback': '0'}}}}))
        self.model = og.Model(cfg)
        self.tokenizer = og.Tokenizer(self.model)
        config = json.loads((Path(root) / 'tokenizer_config.json').read_text(encoding='utf-8'))
        template = config.get('chat_template')
        if not isinstance(template, str) or not template:
            raise RuntimeError('Export must include its original tokenizer chat template.')
        self.template = template
        # Strict session options ensure CPU fallback is disabled. A provider
        # must not report a contrary device; unknown device reports are not proof.
        actual = str(getattr(self.model, 'device_type', '')).strip().lower()
        # QnnGpu and ambiguous plain QNN reports are not proof of HTP.
        allowed = ({'ryzenai', 'npu'} if plan.get('npu_provider') == 'ryzenai'
                   else {'npu', 'vitisai', 'xdna'} if plan['vendor'] == 'amd'
                   else {'npu', 'htp', 'qnnhtp', 'qnn_htp', 'qnn-htp'})
        if self.active and actual not in allowed:
            raise RuntimeError(f'GenAI did not report the explicit NPU device ({actual or "unknown"}); no NPU claim.')
        if not self.active and actual != 'cpu':
            raise RuntimeError('CPU baseline could not be enforced for this export.')

    def prepare(self, messages):
        prompt = self.tokenizer.apply_chat_template(self.template, json.dumps(messages, ensure_ascii=False), add_generation_prompt=True)
        return self.tokenizer.encode(prompt)

    def count(self, messages):
        return len(self.prepare(messages))

    def generate(self, messages, max_tokens, temperature, top_p, send, stop_at_tool_boundary=False):
        ids = self.prepare(messages)
        count = len(ids)
        limit = _limit(self.context, count, max_tokens)
        params = self.og.GeneratorParams(self.model)
        options = {'max_length': count + limit, 'do_sample': temperature > 0}
        if temperature > 0:
            options.update(temperature=float(temperature), top_p=float(top_p))
        params.set_search_options(**options)
        generator = self.og.Generator(self.model, params)
        generator.append_tokens(ids)
        streamer = self.tokenizer.create_stream()
        stopper = None
        if stop_at_tool_boundary:
            from core.tool_boundary_stop import ToolBoundaryStopper
            stopper = ToolBoundaryStopper()
        generated = 0
        try:
            while not generator.is_done() and generated < limit:
                generator.generate_next_token()
                token = int(generator.get_next_tokens()[0])
                generated += 1
                text = streamer.decode(token)
                prior = len(stopper.text) if stopper else 0
                stopped = bool(stopper and stopper.feed(text))
                piece = stopper.text[prior:] if stopper else text
                send({'kind': 'token', 'text': piece, 'delta': 1})
                if stopped:
                    break
        finally:
            del generator
        return {'tokens': generated, 'prompt_tokens': count,
                'npu_executed': self.active and generated > 0, 'mtp_executed': False,
                'execution_device': self.device, 'gpu_executed': False}


def create_runner(root, plan, context, *, genai=None, og=None):
    if plan['format'] in ('openvino_ir', 'openvino_vlm'):
        if genai is None:
            import openvino_genai as genai
        runner = OpenVINOVLMRunner if plan['format'] == 'openvino_vlm' else OpenVINORunner
        return runner(root, plan, context, genai)
    if og is None:
        import onnxruntime_genai as og
    return ORTGenAIRunner(root, plan, context, og)


def load_runner(root, plan, context, *, genai=None, og=None):
    """Try an explicit compatible OpenVINO GPU first; retry the exact model on CPU only if load fails."""
    try:
        runner = create_runner(root, plan, context, genai=genai, og=og)
        if plan.get('vision_gpu'):
            plan = {**plan, 'gpu_role_devices': getattr(runner, 'gpu_role_devices', {})}
            if getattr(runner, 'gpu_role_fallback', None):
                plan['gpu_role_fallback'] = runner.gpu_role_fallback
        return runner, plan
    except (RuntimeError, OSError, TypeError, ValueError) as exc:
        if (plan['format'] not in ('openvino_ir', 'openvino_vlm')
                or plan['requested'] or plan['device'].split('.')[0] != 'GPU'):
            raise
        # Explicit NPU requests never silently fall back. No generation has
        # begun yet, so another load cannot duplicate partially streamed output.
        fallback = {**plan, 'device': 'CPU', 'fallback_from': plan['device'],
                    'fallback_reason': str(exc)}
        return create_runner(root, fallback, context, genai=genai, og=og), fallback


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--probe', action='store_true')
    p.add_argument('--model')
    p.add_argument('--enabled', action='store_true')
    p.add_argument('--context', type=int, default=1024)
    args=p.parse_args()
    if args.probe:
        emit({'kind':'probe','providers':probe_npu_backends()})
        return 0
    try:
        info=inspect_npu_artifact(args.model)
        if not info:
            raise ValueError('No supported local NPU export at the selected path.')
        available = (probe_npu_backends() if args.enabled else
                     {'openvino_gpu': probe_openvino_gpu()} if info['npu_format'] in ('openvino_ir','openvino_vlm') else {})
        if args.enabled and info['npu_format'] == 'openvino_vlm':
            available['openvino_gpu'] = probe_openvino_gpu()
        plan=npu_execution_plan(info,args.enabled,available=available)
        runner, plan=load_runner(info['model_path'], plan, min(args.context, info['max_context']))
        emit({'kind':'ready','plan':plan,'npu_executed':False})
        for line in sys.stdin:
            try:
                req=json.loads(line)
                op=req.get('op')
                if op=='close':
                    return 0
                if op=='count':
                    emit({'kind':'count','tokens':runner.count(req['messages'])})
                elif op=='generate':
                    result=runner.generate(req['messages'],int(req['max_tokens']),float(req['temperature']),float(req['top_p']),emit,bool(req.get('stop_at_tool_boundary',False)))
                    emit({'kind':'done',**result})
                else:
                    raise ValueError('Unsupported worker operation')
            except Exception as exc:
                emit({'kind':'error','message':str(exc)})
    except Exception as exc:
        emit({'kind':'error','message':str(exc)})
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
