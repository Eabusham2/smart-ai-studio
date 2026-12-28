"""Bonsai 2.5 publisher runtime with embedded MTP, separate from the strict verifier.

This uses the publisher's target-verified speculative decoding. It deliberately
does not advertise Studio's older one-row exactness contract. Optional native
calibration measures selected execution knobs; real-chat speed gains are not
assumed. The strict Bonsai 2 / DFlash launch settings remain unchanged.
"""
from __future__ import annotations

from dataclasses import replace
import http.client
import logging
import math
import os
import platform
import re
from pathlib import Path
import subprocess
import tempfile
import uuid
import threading
import time

from config.bonsai_models import (GGUF_MTP_HASHES, MMPROJ_SHA256,
                                  BONSAI25_DEFAULT_DRAFT_TOKENS, BONSAI25_DEFAULT_DRAFT_PMIN_PERCENT)
from core.bonsai_native_runtime import (ensure_bonsai_server, is_managed_auto_sycl_server,
                                        available_ram_gib, verified_compact_sycl_server,
                                        compact_sycl_device_supported)
from core.engines.gguf_engine import GGUFReasoningBackend
from core.engines.prism_speculative_engine import PrismSpeculativeReasoningBackend, _NativeModelProxy
from core.speculative_runtime import SpeculativePlan, sha256_file

PUBLISHER_CONTRACT = "prism-bonsai25-target-verification"
_RAW_T2_ENV = "GGML_SYCL_PTQ1_T2"
_PTQ1_HASHES = frozenset(value for filename, value in GGUF_MTP_HASHES.items()
                         if "-PTQ1_0-mtp.gguf" in filename)


class _BonsaiModelProxy(_NativeModelProxy):
    chat_template = "publisher-owned Bonsai 2.5 native template"

    def apply_chat_template(self, messages, *, tokenize=False, add_generation_prompt=True,
                            tools=None, enable_thinking=None, **kwargs):
        if kwargs:
            raise ValueError("Unsupported Bonsai publisher template option: " + ", ".join(kwargs))
        if type(tokenize) is not bool or type(add_generation_prompt) is not bool:
            raise ValueError("Bonsai template controls must be booleans")
        if enable_thinking is not None and type(enable_thinking) is not bool:
            raise ValueError("Bonsai enable_thinking must be a boolean")
        # The pinned native endpoint parses complete structured messages and
        # owns generation markers, tool syntax, and thinking configuration.
        payload = {"messages": messages, "add_generation_prompt": add_generation_prompt}
        if tools is not None:
            payload["tools"] = tools
        if enable_thinking is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
        with self.backend._io_lock:
            self.backend.prepare_request()
            value = self.backend._request("/apply-template", payload).get("prompt")
            if not isinstance(value, str) or not value:
                raise RuntimeError("The selected Bonsai server did not return a chat template prompt")
            return self.encode(value) if tokenize else value

    def create_chat_completion(self, **payload):
        payload.setdefault("stream", False)
        messages = payload.get("messages") or []
        with self.backend._io_lock:
            if self.backend._compact_text_only and any(
                    isinstance(part, dict) and part.get("type") in {"image_url", "input_image", "video_url"}
                    for message in messages if isinstance(message, dict)
                    for part in (message.get("content") if isinstance(message.get("content"), list) else [])):
                self.backend._switch_to_vulkan()
            return self.backend._request("/v1/chat/completions", payload, timeout=1800.0)


class Bonsai25ReasoningBackend(PrismSpeculativeReasoningBackend):
    # Preserve existing native ownership, cancellation and usage integration.
    runtime = "prism_speculative"
    publisher_chat_template = True

    def __init__(self, model_path, server_path=None, *, model_sha256=None, **kwargs):
        self.kv_cache_precision = kwargs.pop("kv_cache_precision", "f16")
        if self.kv_cache_precision not in ("f16", "q8_0"):
            raise ValueError("Bonsai KV cache precision must be f16 or q8_0")
        self._managed_server = not server_path
        self._selected_model_sha256 = model_sha256
        self._auto_profile_enabled = bool(kwargs.pop("auto_profile_enabled", True))
        self._native_prompt_reuse_enabled = bool(kwargs.pop("prompt_reuse", True))
        self._prefix_reusable = False
        self._slot_directory = None
        self._native_disk_prompt_cache_enabled = False
        self._calibrating = False
        self._native_help = ""
        self._execution_profile = {}
        self._cached_profile = None
        self._profile_startup_pending = False
        self._profile_fingerprint = None
        self._last_native_load_seconds = None
        self._startup_retryable = False
        self._raw_t2_auto = False
        self._raw_t2_disabled = False
        self._managed_runtime_verified = False
        self._load_cancel_request = None
        self._cleanup_thread = None
        self._last_cache_prompt_requested = False
        self._compact_candidate = None
        self._compact_text_only = False
        self._sycl_guard_stop = None
        self._sycl_guard_thread = None
        self._sycl_memory_pressure = False
        self._native_emergency_stop = False
        self._native_guard_reason = ""
        self._recovery_attempts = 0
        self._recovery_error = ""
        self._recovery_cancel_request = None
        self._mapped_retry_paths = set()
        defaults = {"top_k": 20, "min_p": 0.0, "repeat_penalty": 1.0}
        defaults.update(kwargs.pop("sampling_defaults", {}) or {})
        super().__init__(model_path, server_path or "unprepared-bonsai-server",
                         sampling_defaults=defaults, **kwargs)

    def preflight(self, cancelled=None):
        if self.mode not in {"auto", "mtp", "none"}:
            raise ValueError("Bonsai 2.5 uses its embedded MTP head; older DFlash2 and lookup presets are not compatible")
        if self.draft_model_path:
            raise ValueError("Bonsai 2.5 MTP is embedded in the selected GGUF; remove the external draft model")
        if self.max_draft_tokens is not None and (
                type(self.max_draft_tokens) is not int or not 1 <= self.max_draft_tokens <= 64):
            raise ValueError("MTP draft tokens must be an integer from 1 through 64")
        target_hash = sha256_file(self.model_path, cancelled)
        if target_hash not in GGUF_MTP_HASHES.values() or (
                self._selected_model_sha256 and target_hash != self._selected_model_sha256):
            raise ValueError("Selected Bonsai 2.5 GGUF checksum does not match the pinned MTP model")
        if self.mmproj_path and sha256_file(self.mmproj_path, cancelled) != MMPROJ_SHA256:
            raise ValueError("The selected projector does not match Bonsai 2.5")
        if cancelled and cancelled():
            raise RuntimeError("Bonsai model loading cancelled")
        # No weights are loaded by --help. An explicitly selected binary is
        # accepted only if it exposes the embedded-MTP and template interfaces.
        result = subprocess.run([self.server_path, "--help"], capture_output=True,
                                text=True, timeout=30, env=self._runtime_env(),
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
                                if platform.system() == "Windows" else 0)
        help_text = (result.stdout or "") + (result.stderr or "")
        self._native_help = help_text
        required = {"--spec-type", "draft-mtp", "--spec-draft-n-max", "--jinja"}
        if result.returncode or not all(flag in help_text for flag in required):
            raise RuntimeError("This llama-server does not expose the required Bonsai 2.5 MTP flags")
        mode = "none" if self.mode == "none" else "mtp"
        if self.kv_cache_precision == "q8_0":
            kv_flags = {"--cache-type-k", "--cache-type-v", "--flash-attn", "q8_0"}
            if mode == "mtp":
                kv_flags.update({"--spec-draft-type-k", "--spec-draft-type-v"})
            if not all(flag in help_text for flag in kv_flags):
                raise RuntimeError("Selected Bonsai runtime does not support Q8 KV cache; choose FP16 or a compatible runtime")
        self._plan = SpeculativePlan(self.mode, mode, target_hash, None,
                                     (self.max_draft_tokens or BONSAI25_DEFAULT_DRAFT_TOKENS) if mode == "mtp" else 0,
                                     runtime_contract=PUBLISHER_CONTRACT)
        self._raw_t2_auto = self._can_enable_raw_t2()
        from core.native_model_loading import probe_native_unmapped_args
        self._native_loading_args = ([] if self.server_path in self._mapped_retry_paths else
                                     probe_native_unmapped_args(self.server_path, self._runtime_env(), self.n_gpu_layers,
                                                                help_text=help_text, cancelled=cancelled))
        return {"status": "ready", "plan": self._plan.as_dict(), "model_loaded": False,
                "message": "Pinned Bonsai 2.5 weights and MTP-capable runtime verified; hardware output and speed are unmeasured."}

    def _can_enable_raw_t2(self):
        """Only the measured Windows Arc 140V / PTQ1_0 raw execution path."""
        if (self._raw_t2_disabled or not self._managed_server or not self._managed_runtime_verified
                or self.mode != "none" or not self._plan or self._plan.active_mode != "none"
                or self._plan.target_sha256 not in _PTQ1_HASHES or self.n_gpu_layers == 0
                or platform.system() != "Windows"
                or not is_managed_auto_sycl_server(self.server_path)
                or any(key in os.environ for key in (_RAW_T2_ENV, "GGML_SYCL_DISABLE_XMX",
                                                     "GGML_SYCL_FA_DEC_DPAS"))):
            return False
        # No guessed PCI/adapter labels: query the pinned native runtime's
        # selected devices. Mixed or ambiguous accelerators are excluded.
        from core.bonsai_speed_tuning import _devices
        rows = _devices(self)
        if not rows:
            return False
        accelerator_rows = [row for row in rows if not row.upper().startswith(("CPU", "BLAS"))]
        return (len(accelerator_rows) == 1 and bool(re.match(
            r"^SYCL[0-9]+:\s*Intel\(R\) Arc\(TM\) 140V GPU(?:\s|$)",
            accelerator_rows[0], re.I)))

    def _runtime_env(self):
        env = super()._runtime_env()
        # Never change the process-global environment; explicitly set values
        # win even for MTP or other models. The automatic policy alone is raw.
        if (self._raw_t2_auto and not self._raw_t2_disabled and self.mode == "none"
                and self._plan and self._plan.active_mode == "none"):
            env.setdefault(_RAW_T2_ENV, "all")
        return env

    def _reset_native_profile(self, *, use_cache):
        from core.bonsai_speed_tuning import baseline_profile
        self._prefix_reusable = False
        self._cached_profile = None
        self._profile_fingerprint = None
        self._execution_profile = baseline_profile(self)
        self._native_loading_args = []
        self._profile_startup_pending = use_cache and self._auto_profile_enabled
        self._native_help = ""
        self._plan = None
        self._last_cache_prompt_requested = False
        self._startup_retryable = False
        self._raw_t2_auto = False
        self._tune_devices = None
        self._last_native_load_seconds = None

    def _compact_eligible(self):
        return (self._managed_server and self.mode in {"auto", "mtp"}
                and self.n_ctx == 65536 and self.n_gpu_layers == -1
                and self.max_draft_tokens in {None, 4}
                and any(self.model_path.endswith(name) for name, digest in GGUF_MTP_HASHES.items()
                        if digest in _PTQ1_HASHES))

    def _use_compact(self):
        self.server_path = self._compact_candidate
        self._compact_text_only = True
        self._reset_native_profile(use_cache=False)

    def _memory_cap_gib(self):
        # The live desktop/API preference takes precedence, including explicit
        # None when the user disables the limit after loading.
        value = getattr(self, "speed_memory_limit_gb", self.memory_limit_gb)
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0 else None

    def _compact_headroom_ok(self):
        return self._memory_cap_gib() is not None or available_ram_gib() >= 18.9

    def _memory_guard_reason(self, *, sycl):
        cap = self._memory_cap_gib()
        if cap is None and sycl and available_ram_gib() < 1.4:
            return "Automatic host RAM reserve reached"
        if cap is not None:
            from core.memory_watchdog import SystemMemoryWatchdog
            try:
                stats = SystemMemoryWatchdog.get_detailed_memory_breakdown(owned_pids=self.owned_process_ids())
            except Exception:
                return "Unable to measure the enabled Studio memory cap"
            if not stats.get("process_memory_known") or not stats.get("owned_memory_complete"):
                return "Unable to measure the enabled Studio memory cap"
            if stats["total_allocated_bytes"] >= cap * 1024**3:
                return f"Studio memory cap of {cap:g} GiB reached"
        return None

    def _critical_host_stop(self):
        # The user previously requested a hard emergency kill below 25 MiB.
        # This stops the owned worker outright; it never selects a fallback.
        # Ordinary free-RAM pressure is deliberately ignored with a cap on.
        if self._memory_cap_gib() is None:
            return False
        try:
            import psutil
            return psutil.virtual_memory().available < 25 * 1024**2
        except (ImportError, OSError, AttributeError):
            return False

    def _load_selected_model(self, cancelled):
        # A failed startup cleans up via unload_model(), which sets the normal
        # generation cancellation event. Track real external cancellation
        # independently so internal cleanup cannot authorize or prevent retries.
        request_cancel = threading.Event()
        self._load_cancel_request = request_cancel

        def was_cancelled():
            return request_cancel.is_set() or self._external_cancelled(cancelled)

        def install_cancelled():
            return self._cancelled.is_set() or was_cancelled()

        try:
            self._recovery_attempts = 0
            self._recovery_error = ""
            self._raw_t2_disabled = False
            self._mapped_retry_paths.clear()
            self._compact_candidate = None
            self._compact_text_only = False
            self._managed_runtime_verified = False
            if self._managed_server:
                try:
                    self.server_path = ensure_bonsai_server(install_cancelled)
                    self._managed_runtime_verified = True
                except Exception as exc:
                    self.last_error = str(exc)
                    return False
            self._reset_native_profile(use_cache=True)
            if self._compact_eligible() and is_managed_auto_sycl_server(self.server_path):
                self._compact_candidate = verified_compact_sycl_server(self.server_path, install_cancelled)
                # Measured Arc 140V PTQ1_0 MTP path: compact is the default;
                # full SYCL is never loaded as an automatic alternate. If the
                # attested overlay is absent or automatic headroom disallows
                # it, use projected Vulkan. Other devices keep their supported
                # runtime; do not assert compact compatibility without evidence.
                if self._compact_candidate:
                    if self._compact_headroom_ok():
                        self._use_compact()
                    else:
                        self.server_path = ensure_bonsai_server(install_cancelled, prefer_sycl=False)
                elif compact_sycl_device_supported(self.server_path, install_cancelled):
                    self.server_path = ensure_bonsai_server(install_cancelled, prefer_sycl=False)
            loaded = super()._load_selected_model(was_cancelled)
            if not loaded and self._startup_retryable and self._raw_t2_auto and not was_cancelled():
                # Retry the same SYCL runtime once without our automatic
                # kernel override. Never remove an explicit user override.
                logging.getLogger(__name__).warning("Bonsai raw SYCL T2 startup failed; retrying native defaults: %s", self.last_error)
                self._raw_t2_disabled = True
                self._reset_native_profile(use_cache=True)
                self._cancelled.clear()
                loaded = super()._load_selected_model(was_cancelled)
            if not loaded and self._startup_retryable and self._cached_profile and not self._sycl_memory_pressure and not was_cancelled():
                # A cached profile may become infeasible under live memory
                # pressure. Retry the baseline once, never swap artifacts.
                self._reset_native_profile(use_cache=False)
                self._cancelled.clear()
                loaded = super()._load_selected_model(was_cancelled)
            if (not loaded and self._startup_retryable and self._native_loading_args
                    and not self._native_guard_reason and not self._sycl_memory_pressure and not was_cancelled()):
                # A driver/binary can advertise unmapped loading but fail to
                # load with it. Retry the same target once with the former
                # default; never retry a guard stop or cancellation.
                self._mapped_retry_paths.add(self.server_path)
                self._reset_native_profile(use_cache=False)
                self._cancelled.clear()
                loaded = super()._load_selected_model(was_cancelled)
            if (not loaded and self._startup_retryable and not was_cancelled()
                    and self._managed_server and (self._compact_text_only or is_managed_auto_sycl_server(self.server_path))):
                sycl_error = self.last_error
                # Same model/context/artifacts, one alternate runtime on AUTO
                # only. Failed preflight, explicit settings and cancellation
                # never enter this branch. The preceding attempt is unloaded.
                logging.getLogger(__name__).warning("Bonsai AUTO SYCL startup failed; retrying Vulkan: %s", sycl_error)
                self._compact_text_only = False
                self._reset_native_profile(use_cache=True)
                self._cancelled.clear()
                try:
                    self.server_path = ensure_bonsai_server(install_cancelled, prefer_sycl=False)
                except Exception as exc:
                    self.last_error = f"SYCL startup failed: {sycl_error}; Vulkan preparation failed: {exc}"
                    return False
                loaded = super()._load_selected_model(was_cancelled)
                if not loaded and not was_cancelled():
                    self.last_error = f"SYCL startup failed: {sycl_error}; Vulkan startup failed: {self.last_error}"
            if loaded and was_cancelled():
                self.unload_model()
                self.last_error = "Native model loading cancelled"
                return False
            if loaded:
                self.last_error = ""
                self._install_proxy()
            return loaded
        finally:
            self._load_cancel_request = None

    def _install_proxy(self):
        self.model = self.tokenizer = _BonsaiModelProxy(self)
        self.chat_handler = bool(self.mmproj_path)

    def _start_verified_server(self, cancelled_now, *, startup_timeout=180.0):
        # The verified publisher server can serialize the target, hybrid
        # checkpoints and MTP draft state together. The directory is private
        # to this worker; no slot is saved unless the media lease asks for it.
        if self._managed_runtime_verified and "--slot-save-path" in self._native_help:
            try:
                self._slot_directory = tempfile.TemporaryDirectory(prefix="smartai-native-slot-", ignore_cleanup_errors=True)
            except OSError:
                self._slot_directory = None
        started = time.monotonic()
        self._startup_retryable = False
        self._sycl_memory_pressure = False
        self._native_emergency_stop = False
        self._native_guard_reason = ""
        sycl = bool(self._compact_text_only or is_managed_auto_sycl_server(self.server_path))
        if sycl or self._memory_cap_gib() is not None:
            stop = threading.Event()
            self._sycl_guard_stop = stop
            def guard():
                process = None
                while not stop.wait(0.10):
                    if process is None:
                        process = self._process
                        if process is None:
                            continue
                    if self._process is not process or process.poll() is not None:
                        return
                    emergency = self._critical_host_stop()
                    reason = "Emergency stop: less than 25 MiB host RAM" if emergency else self._memory_guard_reason(sycl=sycl)
                    if reason:
                        # A true emergency or missing cap telemetry is a stop,
                        # not permission to load another worker.
                        self._native_guard_reason = reason
                        self._native_emergency_stop = emergency or reason.startswith("Unable to measure")
                        self._sycl_memory_pressure = sycl and not self._native_emergency_stop
                        logging.getLogger(__name__).warning("Bonsai native memory guard: %s", reason)
                        try:
                            process.terminate()
                        except OSError:
                            pass
                        return
            self._sycl_guard_thread = threading.Thread(target=guard, daemon=True)
            self._sycl_guard_thread.start()
        try:
            result = super()._start_verified_server(cancelled_now, startup_timeout=startup_timeout)
        except Exception:
            # Capture actual cancellation before the superclass unload marks
            # its generation cancel event during failed-startup cleanup.
            self._startup_retryable = not cancelled_now() and not self._native_emergency_stop
            raise
        self._last_native_load_seconds = max(0.0, time.monotonic() - started)
        return result

    def _restart_profile(self, profile, cancelled, timeout):
        """Replace only this owned server; never keep two copies resident."""
        self._unload_locked()
        self._execution_profile = dict(profile)
        self._profile_startup_pending = False
        self._prefix_reusable = False
        self._cancelled.clear()
        try:
            with self._monitor_cancellation(cancelled):
                self._start_verified_server(lambda: self._cancelled.is_set() or cancelled(),
                                            startup_timeout=max(0.1, timeout))
            self._install_proxy()
        except BaseException:
            self._unload_locked()
            raise

    def _build_command(self, port):
        from core.bonsai_speed_tuning import apply_cached_profile
        if self._profile_startup_pending:
            self._profile_startup_pending = False
            apply_cached_profile(self)
        profile = self._execution_profile
        if profile.get("bonsai_draft") and self._plan and self._plan.active_mode == "mtp":
            self._plan = replace(self._plan, max_draft_tokens=profile["bonsai_draft"])
        command = super()._build_command(port)
        for flag, key in (("-b", "bonsai_batch"), ("-ub", "bonsai_ubatch")):
            if key in profile:
                command[command.index(flag) + 1] = str(profile[key])
        if self.kv_cache_precision == "q8_0":
            command[command.index("--cache-type-k") + 1] = "q8_0"
            command[command.index("--cache-type-v") + 1] = "q8_0"
            command += ["--flash-attn", "on"]
            if self._plan and self._plan.active_mode == "mtp":
                command += ["--spec-draft-type-k", "q8_0", "--spec-draft-type-v", "q8_0"]
        elif profile.get("bonsai_flash") in (2, 3) and "--flash-attn" in self._native_help:
            command += ["--flash-attn", "on" if profile["bonsai_flash"] == 2 else "off"]
        command += ["--jinja", "--no-webui"]
        if self._slot_directory is not None:
            command += ["--slot-save-path", self._slot_directory.name]
        if "--cache-reuse" in self._native_help:
            command += ["--cache-reuse", "0"]
        if "--cache-ram" in self._native_help:
            command += ["--cache-ram", "0"]  # avoid copying the owned single-slot KV cache into extra RAM
        if self._plan and self._plan.active_mode == "mtp":
            command += ["--spec-draft-n-min", "0"]
            if "--spec-draft-p-min" in command:
                encoded = profile.get("bonsai_draft_pmin_pct", BONSAI25_DEFAULT_DRAFT_PMIN_PERCENT + 1)
                command[command.index("--spec-draft-p-min") + 1] = format((encoded - 1) / 100, ".2g")
        if self._compact_text_only:
            command += ["--no-mmproj", "--fit", "off"]
        elif self.mmproj_path:
            command += ["--mmproj", self.mmproj_path]
        return command

    def _completion_payload(self, prompt, max_tokens, temperature, top_p, **overrides):
        # Use the model's actual EOS markers; ordinary source lines beginning
        # with 'user' or 'Human:' must not prematurely stop an external harness.
        overrides.setdefault("stop", ["<|im_end|>", "<|endoftext|>"])
        payload = super()._completion_payload(prompt, max_tokens, temperature, top_p, **overrides)
        # Publisher exact-prefix KV reuse only; never enable shifted non-prefix
        # chunk reuse, or carry unconfirmed state across cancellation/restart.
        payload["cache_prompt"] = bool(self._native_prefix_supported() and self._native_prompt_reuse_enabled
                                       and self._prefix_reusable and not self._calibrating)
        self._last_cache_prompt_requested = payload["cache_prompt"]
        return payload

    def prepare_chat_prompt(self, messages):
        if self.tokenizer is None:
            raise RuntimeError("Load the selected Bonsai server before formatting a chat request")
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def stream_generate_tokens(self, prompt, max_tokens=1536, temperature=0.75, top_p=0.92,
                               image_bytes=None, cancelled=None, stop_at_tool_boundary=False, **sampling):
        from core.generation_metrics import annotate_empty_cache_retry

        def stream_once():
            return super(Bonsai25ReasoningBackend, self).stream_generate_tokens(
                prompt, max_tokens, temperature, top_p, image_bytes=image_bytes,
                cancelled=cancelled, stop_at_tool_boundary=stop_at_tool_boundary, **sampling)

        # Preserve ownership across both attempts so another native request or
        # learning job cannot overwrite the slot or change the selected target.
        with self._io_lock:
            started = time.perf_counter()
            emitted = False
            self._last_cache_prompt_requested = False
            def relay():
                nonlocal emitted
                iterator = stream_once()
                try:
                    for piece in iterator:
                        if piece:
                            emitted = True
                        yield piece
                finally:
                    iterator.close()

            try:
                while True:
                    try:
                        yield from relay()
                        break
                    except (RuntimeError, OSError):
                        if (emitted or self._cancelled.is_set() or self._external_cancelled(cancelled)
                                or not self.worker_recovery_needed() or not self.recover_dead_worker(cancelled)):
                            raise
                generation = self.last_generation
                timings = generation.get("timings") or {}
                cache_n = timings.get("cache_n")
                usage = generation.get("usage") or {}
                count = usage.get("completion_tokens")
                if (not emitted and not self._calibrating and self._last_cache_prompt_requested
                        and generation.get("status") == "completed" and generation.get("stop_type") == "eos"
                        and (cache_n is None or (type(cache_n) is int and cache_n > 0))
                        and (count is None or (type(count) is int and 0 <= count <= 1))
                        and not self._cancelled.is_set() and not self._external_cancelled(cancelled)):
                    # Do not retry after any visible/thought/tool content, cancellation,
                    # or explicitly reported cache miss. Same complete prompt and
                    # sampling, exactly one cold native attempt, no repeated retries.
                    annotate_empty_cache_retry(self)
                    self._prefix_reusable = False
                    self._last_cache_prompt_requested = False
                    yield from relay()
                    self.last_generation["empty_cache_retry"] = True
                    metrics = getattr(self, "last_generation_metrics", {})
                    if emitted and isinstance(metrics, dict) and isinstance(metrics.get("first_token_at"), (float, int)):
                        # Native attempt TTFT is preserved; report also the full
                        # request wait across the discarded empty cached attempt.
                        metrics["request_ttft_s"] = max(0.0, metrics["first_token_at"] - started)
            finally:
                if emitted and not self._calibrating and self.last_generation.get("status") == "completed":
                    self._recovery_attempts = 0
                # A tool boundary deliberately closes a stream. The pinned
                # publisher releases its slot but retains its evaluated prefix;
                # the next request still performs native token-prefix matching.
                # Never reuse on a transport failure or an unverified binary.
                self._prefix_reusable = bool(emitted and not self._calibrating and not self._cancelled.is_set()
                                             and not self._external_cancelled(cancelled)
                                             and self.last_generation.get("status") == "completed"
                                             and (self.last_generation.get("stop_type") != "tool_boundary"
                                                  or self._managed_runtime_verified))

    def _native_prefix_supported(self):
        return all(flag in self._native_help for flag in ("--cache-prompt", "--cache-reuse"))

    def configure_native_prompt_reuse(self, enabled):
        enabled = bool(enabled)
        with self._io_lock:
            if enabled != self._native_prompt_reuse_enabled or not self._native_prefix_supported():
                self._prefix_reusable = False
            self._native_prompt_reuse_enabled = enabled
            return enabled and self._native_prefix_supported()

    def configure_native_disk_prompt_cache(self, enabled):
        with self._io_lock:
            self._native_disk_prompt_cache_enabled = bool(enabled)
            return bool(enabled and self._slot_directory is not None and self._native_prompt_reuse_enabled)

    def _slot_checkpoint_identity(self):
        # Only the same verified runtime, weights and execution profile may
        # restore a checkpoint. Learned adapters, other binaries and precision
        # changes require normal prompt evaluation instead.
        if (not self._managed_runtime_verified or self._slot_directory is None
                or not self._native_prompt_reuse_enabled or not self._native_prefix_supported()
                or not self._plan or self.adapter_path or self.training_base_model_id):
            return None
        return (self.model_path, self._plan.target_sha256, self.server_path,
                self.mmproj_path, self._compact_text_only, self.n_ctx, self.n_gpu_layers,
                self.kv_cache_precision, self._plan.active_mode, self._plan.max_draft_tokens,
                tuple(sorted(self._execution_profile.items())))

    def save_media_prefix(self, directory):
        """Save a completed native slot only for an explicit disk-cache media lease."""
        with self._io_lock:
            identity = self._slot_checkpoint_identity()
            if (identity is None or not self._prefix_reusable or self._calibrating
                    or self._cancelled.is_set() or not self.is_loaded
                    or self.worker_recovery_needed()):
                return None
            filename = uuid.uuid4().hex + ".bin"
            source = Path(self._slot_directory.name) / filename
            destination = Path(directory) / filename
            try:
                result = self._request("/slots/0?action=save", {"filename": filename}, timeout=60.0)
                tokens, size = result.get("n_saved"), result.get("n_written")
                if (type(tokens) is not int or tokens <= 0 or type(size) is not int
                        or size <= 0 or not source.is_file() or source.stat().st_size != size):
                    return None
                # Both directories are created in the local temporary directory.
                # Rename, rather than copy large cache files or retain a second RAM copy.
                source.replace(destination)
                return (identity, destination, tokens, size)
            except (OSError, RuntimeError, http.client.HTTPException):
                return None
            finally:
                try:
                    source.unlink(missing_ok=True)
                except OSError:
                    pass

    def restore_media_prefix(self, checkpoint):
        with self._io_lock:
            identity, source, tokens, size = checkpoint
            if (identity != self._slot_checkpoint_identity() or not self.is_loaded
                    or self._cancelled.is_set() or self.worker_recovery_needed()):
                return False
            filename = uuid.uuid4().hex + ".bin"
            destination = Path(self._slot_directory.name) / filename
            self._prefix_reusable = False
            try:
                if source.stat().st_size != size:
                    return False
                source.replace(destination)
                result = self._request("/slots/0?action=restore", {"filename": filename}, timeout=60.0)
                self._prefix_reusable = (result.get("n_restored") == tokens and result.get("n_read") == size)
                return self._prefix_reusable
            except (OSError, RuntimeError, http.client.HTTPException):
                return False
            finally:
                try:
                    destination.unlink(missing_ok=True)
                except OSError:
                    pass

    def cancel_generation(self):
        # A stop on an idle, verified worker does not change its completed
        # slot. An active cancellation still invalidates the uncertain state.
        # Never wait for the IO lock: cancellation must interrupt blocked I/O.
        idle_lock = self._io_lock.acquire(blocking=False)
        try:
            request = self._load_cancel_request
            recovery = self._recovery_cancel_request
            if not (idle_lock and self._managed_runtime_verified and self.is_loaded
                    and self._process is not None and self._process.poll() is None
                    and self._active_connection is None and not self._calibrating
                    and self._cleanup_thread != threading.get_ident()
                    and request is None and recovery is None):
                self._prefix_reusable = False
            if self._cleanup_thread != threading.get_ident():
                if request is not None:
                    request.set()
                if recovery is not None:
                    recovery.set()
            return super().cancel_generation()
        finally:
            if idle_lock:
                self._io_lock.release()

    def unload_model(self):
        # Explicit unload cancels an in-flight recovery before waiting for
        # ownership; internal profile cleanup uses _unload_locked directly.
        recovery = self._recovery_cancel_request
        if recovery is not None:
            recovery.set()
        with self._learning_lock, self._io_lock:
            self._unload_locked()

    def _unload_locked(self):
        if self._sycl_guard_stop is not None:
            self._sycl_guard_stop.set()
        self._sycl_guard_stop = None
        self._sycl_guard_thread = None
        previous = self._cleanup_thread
        self._cleanup_thread = threading.get_ident()
        try:
            result = super()._unload_locked()
            if self._slot_directory is not None:
                try:
                    self._slot_directory.cleanup()
                except OSError:
                    logging.getLogger(__name__).warning("Native cache directory cleanup failed")
                self._slot_directory = None
            return result
        finally:
            self._cleanup_thread = previous

    def _switch_to_vulkan(self, cancelled=None):
        """Unload the owned worker and select projected Vulkan directly."""
        if self._external_cancelled(cancelled):
            raise RuntimeError("Native request cancelled")
        request = threading.Event()
        previous = self._load_cancel_request
        self._load_cancel_request = request
        def cancelled_now():
            return request.is_set() or self._external_cancelled(cancelled)
        try:
            self._unload_locked()
            if cancelled_now():
                raise RuntimeError("Native request cancelled")
            self._compact_text_only = False
            self._reset_native_profile(use_cache=True)
            self._cancelled.clear()
            self.server_path = ensure_bonsai_server(cancelled_now, prefer_sycl=False)
            self.preflight(cancelled_now)
            self._start_verified_server(cancelled_now)
            self._install_proxy()
        except BaseException:
            self._unload_locked()
            raise
        finally:
            self._load_cancel_request = previous

    def worker_recovery_needed(self):
        """Cheap idle-poll predicate: never restart an intentionally unloaded model."""
        process = self._process
        return bool(self._recovery_error or (self.is_loaded and process is not None
                                             and process.poll() is not None))

    def _fail_worker_recovery(self, message):
        self._recovery_error = self.last_error = message
        self._unload_locked()
        raise RuntimeError(message)

    def recover_dead_worker(self, cancelled=None):
        """Recover this selected worker only, without replaying any conversation.

        The IO lock serializes GUI idle recovery and requests; three attempts
        are shared across successive exits until an actual generation completes.
        A manual load starts a fresh budget. Guard stops are not crashes.
        """
        with self._io_lock:
            if self._recovery_error:
                raise RuntimeError(self._recovery_error)
            process = self._process
            if not self.is_loaded or process is None or process.poll() is None:
                return False
            code = process.poll()
            reason = self._native_guard_reason
            if self._native_emergency_stop or (reason and not self._sycl_memory_pressure):
                self._fail_worker_recovery(f"Bonsai worker stopped for safety: {reason or 'emergency stop'}; automatic reload disabled.")
            if self._cancelled.is_set() or self._external_cancelled(cancelled):
                return False
            recovery = threading.Event()
            self._recovery_cancel_request = recovery
            detail = f"native worker exit code {code}"
            logger = logging.getLogger(__name__)
            try:
                while self._recovery_attempts < 3:
                    if recovery.is_set() or self._external_cancelled(cancelled):
                        return False
                    self._recovery_attempts += 1
                    attempt = self._recovery_attempts
                    logger.warning("Bonsai worker exited (code %s); reload attempt %s/3", code, attempt)
                    try:
                        # Respect existing cap-based fallback; on repeated unexpected
                        # managed SYCL exits try Vulkan on the final attempt only.
                        if self._sycl_memory_pressure or (attempt == 3 and self._managed_server and (
                                self._compact_text_only or is_managed_auto_sycl_server(self.server_path))):
                            self._switch_to_vulkan(lambda: recovery.is_set() or self._external_cancelled(cancelled))
                        else:
                            self._restart_profile(dict(self._execution_profile), lambda: recovery.is_set() or self._external_cancelled(cancelled), 180.0)
                        if self.is_loaded and self._process is not None and self._process.poll() is None:
                            self.last_error = ""
                            return True
                        detail = "reloaded worker exited before remaining ready"
                    except Exception as exc:
                        detail = str(exc) or type(exc).__name__
                        logger.warning("Bonsai reload attempt %s/3 failed (%s)", attempt, type(exc).__name__)
                    if recovery.is_set() or self._external_cancelled(cancelled):
                        return False
                    if self._native_emergency_stop or (self._native_guard_reason and not self._sycl_memory_pressure):
                        self._fail_worker_recovery(f"Bonsai reload stopped for safety: {self._native_guard_reason or 'emergency stop'}.")
                self._fail_worker_recovery(f"Bonsai worker exited (code {code}); 3 automatic reload attempts failed: {detail}")
            finally:
                self._recovery_cancel_request = None

    def prepare_request(self):
        """Reset a completed cancellation before template/tokenizer API calls."""
        with self._io_lock:
            if self._recovery_error:
                raise RuntimeError(self._recovery_error)
            self._cancelled.clear()
            while self.worker_recovery_needed():
                if not self.recover_dead_worker():
                    break
            if not self.is_loaded or self._process is None or self._process.poll() is not None:
                raise RuntimeError("The selected Bonsai server is not running")

    def _request(self, path, payload=None, timeout=120.0):
        # Template/tokenizer operations are side-effect free. Recover a crash
        # in the gap after prepare_request, but never replay generation or tools.
        if path not in {"/apply-template", "/tokenize"}:
            return super()._request(path, payload, timeout=timeout)
        with self._io_lock:
            while True:
                try:
                    return super()._request(path, payload, timeout=timeout)
                except (RuntimeError, OSError):
                    if (self._cancelled.is_set() or not self.worker_recovery_needed()
                            or not self.recover_dead_worker()):
                        raise

    def get_speculative_telemetry(self):
        result = super().get_speculative_telemetry()
        result["runtime_contract"] = PUBLISHER_CONTRACT
        result["kv_cache_precision"] = self.kv_cache_precision
        result["weight_load_mode"] = "unmapped" if self._native_loading_args else "runtime_default"
        result["native_prompt_reuse_enabled"] = self._native_prompt_reuse_enabled and self._native_prefix_supported()
        meter = getattr(self, "last_generation_metrics", {}) or {}
        result["ttft_s"] = (meter.get("request_ttft_s", meter.get("ttft_s"))
                            if self.last_generation.get("status") == "completed" else None)
        result["empty_cache_retry"] = bool(self.last_generation.get("empty_cache_retry"))
        result["cached_prompt_tokens"] = meter.get("cached_prompt_tokens") if self.last_generation.get("status") == "completed" else None
        result["message"] = (
            "Publisher MTP verifies proposals with the selected target. "
            "Native request measurements report actual throughput and draft acceptance; no universal speedup claim is made."
        )
        return result

    def configure_auto_speed(self, enabled=True, force=False, progress=None, cancelled=None):
        from core.bonsai_speed_tuning import configure_native_speed
        with self._io_lock:
            if not (force and enabled and self._native_disk_prompt_cache_enabled and self._prefix_reusable):
                result = configure_native_speed(self, enabled=enabled, force=force,
                                                progress=progress, cancelled=cancelled)
            else:
                # Retuning deliberately replaces the slot with synthetic inputs.
                # Restore the original cache only if the exact execution identity
                # is still active. Actual profile changes remain cold.
                try:
                    directory = tempfile.TemporaryDirectory(prefix="smartai-retune-prefix-", ignore_cleanup_errors=True)
                except OSError:
                    directory = None
                try:
                    checkpoint = self.save_media_prefix(directory.name) if directory is not None else None
                    result = configure_native_speed(self, enabled=enabled, force=force,
                                                    progress=progress, cancelled=cancelled)
                    if checkpoint and not self._external_cancelled(cancelled) and not self._prefix_reusable:
                        self.restore_media_prefix(checkpoint)
                finally:
                    if directory is not None:
                        directory.cleanup()
            self.auto_speed_result = dict(result)
            return result

    # Preserve image and sampled-video review using the same loaded projector
    # and existing review parser, with the native chat endpoint as its transport.
    supports_media_input = GGUFReasoningBackend.supports_media_input
    _image_data_url_from_bytes = staticmethod(GGUFReasoningBackend._image_data_url_from_bytes)
    _video_frame_data_urls = GGUFReasoningBackend._video_frame_data_urls

    def review_media_input(self, path, kind, prompt=""):
        with self._io_lock:
            if self._compact_text_only:
                self._switch_to_vulkan()
            self.prepare_request()
            try:
                return GGUFReasoningBackend.review_media_input(self, path, kind, prompt)
            finally:
                self._prefix_reusable = False
