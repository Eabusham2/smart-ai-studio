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

from core.npu_acceleration import inspect_npu_artifact, npu_execution_plan, probe_npu_backends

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
        # Retain the selected context. No duplicate weight cache is written.
        props = {'MAX_PROMPT_LEN': context, 'MIN_RESPONSE_LEN': 128,
                 'PREFILL_HINT': 'DYNAMIC', 'GENERATE_HINT': 'BEST_PERF'} if self.active else {}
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
                'npu_executed': self.active and tokens > 0, 'mtp_executed': False}


class ORTGenAIRunner:
    def __init__(self, root, plan, context, og):
        self.context = context
        self.active = plan['device'] == 'NPU'
        self.device = plan['device']
        self.og = og
        # A verified strict provider-specific export is passed unchanged; no
        # arbitrary runtime or CPU fallback is injected for NPU requests.
        cfg = og.Config(root)
        if not self.active:
            cfg.clear_providers()
            # The CPU run is allowed only when the export can run CPU. An
            # EP-context-only graph can fail here; it is not replaced.
            if hasattr(cfg, 'overlay'):
                cfg.overlay(json.dumps({'model': {'decoder': {'session_options': {'disable_cpu_ep_fallback': False}}}}))
        self.model = og.Model(cfg)
        self.tokenizer = og.Tokenizer(self.model)
        config = json.loads((Path(root) / 'tokenizer_config.json').read_text(encoding='utf-8'))
        template = config.get('chat_template')
        if not isinstance(template, str) or not template:
            raise RuntimeError('Export must include its original tokenizer chat template.')
        self.template = template
        # Strict session options ensure CPU fallback is disabled. A provider
        # must not report a contrary device; unknown device reports are not proof.
        actual = str(getattr(self.model, 'device_type', '')).lower()
        allowed = ('npu', 'vitisai', 'xdna') if plan['vendor'] == 'amd' else ('npu', 'qnn', 'htp')
        if self.active and not any(value in actual for value in allowed):
            raise RuntimeError(f'GenAI did not report the explicit NPU device ({actual or "unknown"}); no NPU claim.')
        if not self.active and any(value in actual for value in allowed):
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
                'npu_executed': self.active and generated > 0, 'mtp_executed': False}


def create_runner(root, plan, context, *, genai=None, og=None):
    if plan['format'] == 'openvino_ir':
        if genai is None:
            import openvino_genai as genai
        return OpenVINORunner(root, plan, context, genai)
    if og is None:
        import onnxruntime_genai as og
    return ORTGenAIRunner(root, plan, context, og)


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
        plan=npu_execution_plan(info,args.enabled,available=probe_npu_backends() if args.enabled else {})
        runner=create_runner(info['model_path'], plan, min(args.context, info['max_context']))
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
