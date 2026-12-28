"""Bounded native Bonsai 2.5 execution calibration on the selected weights.

These are synthetic measurements, not claimed real-chat performance. Retune
uses one server at a time, never changes context, quantization, user sampling,
model or projector, and requires identical seeded publisher-sampled output
in repeated controls.
The native flags require server restart; normal loads only reuse measured
profiles keyed to the verified artifacts, runtime, device and context.
"""
from __future__ import annotations

import hashlib
import math
import os
import platform
from pathlib import Path
import re
import subprocess
import time

from core.bonsai_sampling import publisher_defaults
from core.native_speed import tuning_memory_ok
from core.speed_tuning import SpeedProfileStore, SpeedResult, SpeedSample, SpeedTuningStopped, speed_fingerprint

from config.bonsai_models import BONSAI25_DEFAULT_DRAFT_TOKENS, BONSAI25_DEFAULT_DRAFT_PMIN_PERCENT

_VERSION = 'bonsai-native-v4-publisher-sampled'
_SEED = 0
_TOKENS = 24
_PROMPT = ('Explain the procedure for checking and totaling this synthetic inventory. '
           'Continue with at least twelve numbered steps.\n' + ''.join(
               f'Record {i+1}: quantity {i % 11 + 1}, cost {i % 17 + 2}, valid yes.\n' for i in range(32)) +
           '\nProcedure:')


def baseline_profile(backend):
    result = {'bonsai_batch': 512, 'bonsai_ubatch': 512}
    if backend.mode in {'auto', 'mtp'}:
        result['bonsai_draft'] = backend.max_draft_tokens or BONSAI25_DEFAULT_DRAFT_TOKENS
        result['bonsai_draft_pmin_pct'] = BONSAI25_DEFAULT_DRAFT_PMIN_PERCENT + 1
    result['bonsai_flash'] = 2 if getattr(backend, "kv_cache_precision", "f16") == "q8_0" else 1  # Q8 V requires flash attention; FP16 retains publisher auto
    return result


def _devices(backend):
    """Record stable actual native device names; not volatile free-memory counts."""
    try:
        result = subprocess.run([backend.server_path, '--list-devices'], capture_output=True,
                                text=True, timeout=8, env=backend._runtime_env(),
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
                                if platform.system() == "Windows" else 0)
        if result.returncode:
            return None
        rows = []
        for line in (result.stdout + '\n' + result.stderr).splitlines():
            row = re.match(r'^\s*((?:CUDA|Vulkan|Metal|HIP|ROCm|SYCL|OpenCL|CPU|RPC|CANN|BLAS)[\w.-]*):\s*(.+)$', line, re.I)
            if row:
                name = re.sub(r'\s*\([^)]*(?:MiB|GiB|MB|GB|free)[^)]*\)\s*$', '', row.group(2)).strip()
                rows.append(f'{row.group(1)}: {name}')
        return sorted(set(rows))
    except (OSError, subprocess.TimeoutExpired, TypeError):
        return None


def _fingerprint(backend):
    if backend._profile_fingerprint is not None:
        return backend._profile_fingerprint
    if not backend._plan or not Path(backend.server_path).is_file():
        return None
    try:
        from core.speculative_runtime import sha256_file
        devices = _devices(backend)
        if devices is None:
            return None  # no trustworthy native hardware identity, no persisted cache
        backend._tune_devices = devices
        effective_env = backend._runtime_env()
        backend._profile_fingerprint = speed_fingerprint(
            _VERSION, backend.model_path, context=backend.n_ctx,
            adapter_path=backend.adapter_path or None, projector_path=backend.mmproj_path,
            hardware={'native_devices': devices},
            extra={'runtime_sha256': sha256_file(backend.server_path),
                   'model_sha256': backend._plan.target_sha256,
                   'mode': backend.mode, 'initial': baseline_profile(backend),
                   **({'kv_cache_precision': 'q8_0'} if getattr(backend, 'kv_cache_precision', 'f16') == 'q8_0' else {}),
                   **({'native_weight_load_args': backend._native_loading_args} if getattr(backend, '_native_loading_args', []) else {}),
                   'calibration_sampling': {**publisher_defaults(True), 'seed': _SEED},
                   'gpu_layers': backend.n_gpu_layers, 'threads': backend.n_threads,
                   'batch_threads': backend.n_threads_batch,
                   'memory_limit_gb': backend.memory_limit_gb,
                   'native_environment': {key: effective_env.get(key) for key in
                    ('SMARTAI_BONSAI_NATIVE_VARIANT', 'GGML_VK_VISIBLE_DEVICES',
                     'CUDA_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES',
                     'ONEAPI_DEVICE_SELECTOR', 'GGML_SYCL_DISABLE_XMX', 'GGML_SYCL_PTQ1_T2',
                     'GGML_SYCL_FA_DEC_DPAS', 'LLAMA_MTP_PREFILL_LEAN', 'LLAMA_MTP_KV_ONLY')},
                   })
        return backend._profile_fingerprint
    except (OSError, ValueError, RuntimeError, TypeError):
        return None


def _store():
    from config.paths import get_portable_data_dir
    return SpeedProfileStore(str(Path(get_portable_data_dir()) / 'bonsai_speed_profiles.json'))


def candidates(backend, original):
    """Small, conservative mutations; an explicitly chosen draft length is fixed."""
    result = []
    # Change one setting at a time. No additional model, cache precision change,
    # GPU layer increase, or larger physical batch than the existing 512.
    if 'bonsai_draft' in original and backend.max_draft_tokens is None:
        for length in (3, 5, 2, 6, 1, 8, 4):
            result.append({**original, 'bonsai_draft': length})
    if 'bonsai_draft_pmin_pct' in original and '--spec-draft-p-min' in backend._native_help:
        # Encode percentage + 1 so the general profile schema remains positive-integer-only.
        for percentage in (0, 10, 25):
            result.append({**original, 'bonsai_draft_pmin_pct': percentage + 1})
    if '--batch-size' in backend._native_help and '--ubatch-size' in backend._native_help:
        # Bound physical microbatches to baseline or below. Logical batch size
        # can be larger on a detected accelerator without a larger ubatch.
        result.append({**original, 'bonsai_batch': 256, 'bonsai_ubatch': 256})
        native_devices = getattr(backend, '_tune_devices', None) or []
        gpu = backend.n_gpu_layers != 0 and any(not row.lower().startswith('cpu') for row in native_devices)
        result.append({**original, 'bonsai_batch': 1024 if gpu else 512, 'bonsai_ubatch': 256})
        if gpu and '--flash-attn' in backend._native_help:
            # On may improve prefill/decode; off raises memory for some GPUs,
            # and is not a safe default candidate on constrained devices.
            result.append({**original, 'bonsai_flash': 2})
    unique = []
    for item in result:
        if item != original and item not in unique:
            unique.append(item)
    return unique[:12]


def _allowed(backend, profile):
    baseline = baseline_profile(backend)
    return profile == baseline or profile in candidates(backend, baseline)


def _memory_ok(backend):
    limit = getattr(backend, 'speed_memory_limit_gb', None)
    if limit is None:
        limit = backend.memory_limit_gb
    return tuning_memory_ok(limit)


def apply_cached_profile(backend):
    """Called before native startup, after exact preflight and adapter selection."""
    fingerprint = _fingerprint(backend)
    record = _store().get(fingerprint) if fingerprint else None
    if record and _allowed(backend, record.get('settings')) and _memory_ok(backend):
        backend._cached_profile = record
        backend._execution_profile = dict(record['settings'])


def _budget():
    try:
        value = float(os.environ.get('SMARTAI_BONSAI_TUNE_SECONDS', '300'))
        if math.isfinite(value):
            return max(15.0, min(600.0, value))
    except ValueError:
        pass
    return 300.0


def _measure(backend, stopped):
    """Real native request at publisher thinking sampling, with a fixed seed."""
    template = backend._request('/apply-template', {
        'messages': [{'role': 'user', 'content': _PROMPT}],
        'add_generation_prompt': True,
        'chat_template_kwargs': {'enable_thinking': True},
    }, timeout=15)
    prompt = template.get('prompt')
    if not isinstance(prompt, str) or not prompt:
        raise ValueError('Native chat template unavailable')
    output = []
    stream = backend.stream_generate_tokens(prompt, max_tokens=_TOKENS, seed=_SEED,
                                            cancelled=stopped, **publisher_defaults(True))
    try:
        for part in stream:
            output.append(part)
    finally:
        stream.close()
    if stopped():
        raise RuntimeError('Native calibration interrupted')
    usage = backend.last_generation.get('usage') or {}
    meter = getattr(backend, 'last_generation_metrics', {}) or {}
    timings = backend.last_generation.get('timings') or {}
    if backend.last_generation.get('status') != 'completed' or timings.get('cache_n', 0) != 0:
        raise RuntimeError('Native benchmark did not complete with a cold prompt')
    count = usage.get('completion_tokens')
    if type(count) is not int or count < 2:
        raise RuntimeError('Native benchmark did not generate enough measured tokens')
    rate = meter.get('decode_tps')
    if type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0:
        raise ValueError('Native decoder did not report a valid rate')
    sample = SpeedSample(usage.get('prompt_tokens'), count, meter.get('ttft_s'),
                         (count - 1) / rate, hashlib.sha256(''.join(output).encode()).hexdigest())
    sample.validate()
    telemetry = backend.get_speculative_telemetry()
    return sample, {
        'ttft_s': sample.prefill_seconds,
        'decode_tokens_per_second': rate,
        'prompt_tokens': sample.prompt_tokens, 'completion_tokens': sample.generated_tokens,
        'draft_tokens_proposed': telemetry.get('draft_tokens_proposed'),
        'draft_tokens_accepted': telemetry.get('draft_tokens_accepted'),
        'acceptance_rate_percent': telemetry.get('acceptance_rate_percent'),
    }


def configure_native_speed(backend, *, enabled, force, progress=None, cancelled=None):
    initial = baseline_profile(backend)
    current = dict(backend._execution_profile or initial)
    fingerprint = _fingerprint(backend)

    def result(status, message, **kwargs):
        return {'status': status, 'settings': dict(backend._execution_profile or initial),
                'message': message, 'model_loaded': backend.is_loaded, **kwargs}

    if not backend.is_loaded:
        return result('idle', 'Load Bonsai before native calibration.')
    if not enabled:
        # Programmatic disable restores default flags without changing model.
        if current != initial:
            try:
                backend._restart_profile(initial, lambda: False, 180.0)
            except Exception as exc:
                return result('error', f'Could not restore native defaults: {exc}')
        return result('disabled', 'Native automatic execution profile disabled.')
    if not force:
        if backend._cached_profile:
            return {**backend._cached_profile, 'cached': True, 'model_loaded': True}
        return result('configured', 'Native defaults active. Retune measures execution candidates; no calibration on ordinary load.')

    # Retune explicitly compares against the default profile; previous working
    # settings are restored on cancellation/pressure/error, not a partial trial.
    if not _memory_ok(backend):
        return result('memory_pressure', 'Not enough memory headroom to calibrate; working settings retained.')
    choices = candidates(backend, initial)
    if not choices:
        return result('unsupported', 'This native runtime exposes no supported calibration alternatives.')
    deadline = time.monotonic() + _budget()
    reason = None
    last_pressure_check = 0.0
    trials = []
    previous = backend._cached_profile
    baseline = None
    winning = None
    # Keep actual wall-clock durations; GPU startup can dwarf inference time.
    # Normal startup supplies a native load observation for the first candidate.
    # If that observation is absent, project a conservative 30-second launch.
    first_load_seconds = getattr(backend, '_last_native_load_seconds', None)
    restart_cost = (float(first_load_seconds) if type(first_load_seconds) in (int, float)
                    and math.isfinite(first_load_seconds) and first_load_seconds > 0 else 30.0)
    sample_cost = 0.0
    active_candidate = None
    budget_limited = False
    # Calibration cannot leak synthetic token metrics or prefix state into chat.
    metric_names = ('last_generation', '_last_timings', 'last_prompt_token_count', 'last_generation_tokens',
                    'last_tok_per_sec', 'last_generation_seconds', 'last_generation_metrics', 'last_branch_usage')
    absent = object()
    saved_metrics = {name: getattr(backend, name, absent) for name in metric_names}

    def stopped():
        nonlocal reason, last_pressure_check
        if reason is not None:
            return True
        now = time.monotonic()
        if backend._external_cancelled(cancelled):
            reason = 'cancelled'
        elif now >= deadline:
            reason = 'timeout'
        elif now - last_pressure_check >= 0.5:
            last_pressure_check = now
            if not _memory_ok(backend):
                reason = 'memory_pressure'
        return reason is not None

    def check():
        if stopped():
            raise SpeedTuningStopped(reason, f'Native retune {reason.replace("_", " ")}; working settings retained.')

    def announce(message):
        if callable(progress):
            progress(message)

    def activate(profile):
        nonlocal restart_cost
        check()
        if not backend.is_loaded or backend._execution_profile != profile:
            started = time.monotonic()
            backend._restart_profile(profile, stopped, min(180.0, deadline - started))
            restart_cost = max(restart_cost, time.monotonic() - started)
        check()

    def measure():
        nonlocal sample_cost
        check()
        started = time.monotonic()
        value = _measure(backend, stopped)
        sample_cost = max(sample_cost, time.monotonic() - started)
        check()
        return value

    def estimate_trial_seconds():
        # Candidate restart + one warmup + two scored samples, baseline restart
        # + warmup + one scored control. Reserve a final restart (even if no
        # winner yet), since the next candidate may prove faster than baseline.
        return 1.15 * (3 * restart_cost + 5 * sample_cost) + 5.0

    def coverage_message(checked, limited):
        return (f'Compared {checked}/{len(choices)} candidate settings.'
                + (' Remaining settings were not fully measured within the time budget.' if limited else
                   ' Some settings were unavailable.' if checked < len(choices) else ''))

    def finish(validated_winner, *, limited):
        """Publish only on an actually running, fully compared profile."""
        checked = sum(row.get('validated') is True for row in trials)
        status = 'improved' if validated_winner else 'baseline'
        selected = validated_winner['settings'] if validated_winner else initial
        message = ('Selected faster native execution flags on the measured synthetic workload.' if validated_winner else
                   'Native baseline retained; no repeatable quality-preserving improvement among compared candidates.')
        message += ' ' + coverage_message(checked, limited)
        record = SpeedResult(status, selected, message,
                             validated_winner['gain_pct'] if validated_winner else 0.0,
                             baseline, validated_winner['rates'] if validated_winner else baseline,
                             trials, fingerprint or '')
        # A baseline-only run with no fully validated alternative does not
        # become a measured profile in the cache.
        if checked:
            backend._cached_profile = record.to_dict()
            if fingerprint:
                _store().put(fingerprint, record)
        return result(status, message, gain_pct=record.gain_pct, baseline=record.baseline,
                      selected=record.selected, trials=trials, fingerprint=fingerprint,
                      candidate_count=len(choices), candidates_checked=checked,
                      partial=checked < len(choices))

    def recover(profile, *, keep_verified=False):
        """Stop outstanding native work then restore one safe owned process."""
        backend._unload_locked()
        backend._execution_profile = dict(profile)
        if not _memory_ok(backend):
            return False
        # Final recovery is separate from the measurement budget, still capped
        # by observed start cost; never leave a partial or interrupted server.
        timeout = min(180.0, max(30.0, 2 * restart_cost + 10.0))
        backend._restart_profile(profile,
                                 lambda: bool(keep_verified and backend._external_cancelled(cancelled)), timeout)
        return bool(backend.is_loaded)

    def same_output(a, b):
        return (a.output_digest, a.prompt_tokens, a.generated_tokens) == (b.output_digest, b.prompt_tokens, b.generated_tokens)

    def compare(candidate, reference):
        gains = [candidate[key] / reference[key] for key in reference]
        return (math.sqrt(gains[0] * gains[1]) - 1.0) * 100, min(gains)

    def average(a, b):
        return {key: math.sqrt(a[key] * b[key]) for key in a}

    status = 'error'
    message = 'Calibration did not complete; working settings retained.'
    backend._calibrating = True
    backend._prefix_reusable = False
    backend._cancelled.clear()
    try:
        announce('Warming native baseline…')
        activate(initial)
        measure()  # cold kernel warmup, not scored
        first, _ = measure()
        second, _ = measure()
        if not same_output(first, second):
            raise ValueError('Seeded publisher-sampling controls produced different output; no execution profile selected')
        baseline = average(first.rates(), second.rates())
        noise = max(max(first.rates()[key], second.rates()[key]) / min(first.rates()[key], second.rates()[key]) - 1.0
                    for key in baseline) * 100
        control = second
        for index, candidate in enumerate(choices, 1):
            check()
            remaining = deadline - time.monotonic()
            if remaining < estimate_trial_seconds():
                budget_limited = True
                announce(f'Stopping Retune before candidate {index}: insufficient measured time for a complete comparison and final startup.')
                break
            active_candidate = candidate
            announce(f'Native Retune {index}/{len(choices)}: {candidate}')
            try:
                activate(candidate)
                measure()  # warm each restarted native runtime, not scored
                a, details_a = measure()
                b, details_b = measure()
            except Exception as exc:
                check()  # explicit stop/pressure/deadline must abort, not try more flags
                trials.append({'settings': candidate, 'accepted': False, 'validated': False,
                               'reason': f'Native candidate unavailable: {str(exc)[:180]}'})
                activate(initial)
                measure()
                control, _ = measure()
                if not same_output(first, control):
                    raise ValueError('Baseline output changed during recovery')
                active_candidate = None
                continue
            activate(initial)
            measure()  # warm the restarted control too, eliminating cold-start bias
            after, _ = measure()
            if not same_output(first, after):
                raise ValueError('Baseline output changed during calibration')
            reference = average(control.rates(), after.rates())
            drift = max(max(control.rates()[key], after.rates()[key]) / min(control.rates()[key], after.rates()[key]) - 1
                        for key in reference) * 100
            threshold = max(3.0, 2 * noise, 2 * drift)
            gain_a, min_a = compare(a.rates(), reference)
            gain_b, min_b = compare(b.rates(), reference)
            compatible = same_output(first, a) and same_output(first, b)
            accepted = compatible and min(min_a, min_b) >= .98 and min(gain_a, gain_b) > threshold
            trial = {'settings': candidate, 'accepted': accepted, 'validated': True, 'gain_pct': min(gain_a, gain_b),
                     'threshold_pct': threshold, 'measurements': [details_a, details_b],
                     'reason': 'Repeatably faster with identical seeded publisher-sampled output' if accepted else
                     'Output changed or improvement did not exceed noise/drift without regressions'}
            trials.append(trial)
            if accepted and (winning is None or trial['gain_pct'] > winning['gain_pct']):
                winning = dict(trial, rates=average(a.rates(), b.rates()))
            control = after
            active_candidate = None
        check()
        checked = sum(row.get('validated') is True for row in trials)
        if not checked:
            # No comparison proved a change; retain the previously working
            # settings, including a previously verified profile if present.
            activate(current)
            backend._cached_profile = previous
            return result('configured', 'No complete native candidate comparison; working settings retained. '
                          + coverage_message(0, budget_limited), trials=trials, candidate_count=len(choices),
                          candidates_checked=0, partial=True)
        selected = winning['settings'] if winning else initial
        activate(selected)
        return finish(winning, limited=budget_limited)
    except Exception as exc:
        status = reason or (exc.status if isinstance(exc, SpeedTuningStopped) else 'error')
        message = f'Native retune {status.replace("_", " ")}: {str(exc)[:180]}'
        checked = sum(row.get('validated') is True for row in trials)
        if (status == 'timeout' and active_candidate is not None
                and not any(row.get('settings') == active_candidate for row in trials)):
            trials.append({'settings': active_candidate, 'accepted': False, 'validated': False,
                           'reason': 'Time budget expired before candidate and control were fully measured'})
        # An unexpected deadline may still leave completed, repeatable trials.
        # Keep their validated winner (or tested baseline) after one safe final
        # restart; never grade or cache the interrupted candidate. Explicit user
        # cancellation and memory pressure retain the old rollback semantics.
        if (status == 'timeout' and checked and baseline is not None
                and not backend._external_cancelled(cancelled) and _memory_ok(backend)):
            try:
                selected = winning['settings'] if winning else initial
                if recover(selected, keep_verified=True) and not backend._external_cancelled(cancelled):
                    return finish(winning, limited=True)
            except Exception as restore:
                message += f'; could not activate the verified partial result: {str(restore)[:120]}'
        backend._cached_profile = previous
        try:
            if status == 'memory_pressure':
                backend._unload_locked()
                backend._execution_profile = current
                return result(status, message + '; model unloaded due to memory pressure. '
                              + coverage_message(checked, status == 'timeout'), trials=trials,
                              candidate_count=len(choices), candidates_checked=checked, partial=True)
            if recover(current):
                message += '; previous working settings retained.'
            else:
                message += '; model unloaded due to memory pressure.'
        except Exception as restore:
            message += f'; model unloaded because restoring its previous server failed: {str(restore)[:150]}'
        return result(status, message + ' ' + coverage_message(checked, status == 'timeout'), trials=trials,
                      candidate_count=len(choices), candidates_checked=checked, partial=checked < len(choices))
    finally:
        backend._calibrating = False
        backend._prefix_reusable = False
        for name, value in saved_metrics.items():
            if value is absent:
                if hasattr(backend, name):
                    delattr(backend, name)
            else:
                setattr(backend, name, value)
