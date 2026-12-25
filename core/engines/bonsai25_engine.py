"""Bonsai 2.5 publisher runtime with embedded MTP, separate from the strict verifier.

This uses the publisher's target-verified speculative decoding. It deliberately
does not advertise Studio's older one-row exactness contract. Optional native
calibration measures selected execution knobs; real-chat speed gains are not
assumed. The strict Bonsai 2 / DFlash launch settings remain unchanged.
"""
from __future__ import annotations

from dataclasses import replace
import subprocess

from config.bonsai_models import GGUF_MTP_HASHES, MMPROJ_SHA256
from core.bonsai_native_runtime import ensure_bonsai_server
from core.engines.gguf_engine import GGUFReasoningBackend
from core.engines.prism_speculative_engine import PrismSpeculativeReasoningBackend, _NativeModelProxy
from core.speculative_runtime import SpeculativePlan, sha256_file

PUBLISHER_CONTRACT = "prism-bonsai25-target-verification"


class _BonsaiModelProxy(_NativeModelProxy):
    def create_chat_completion(self, **payload):
        payload.setdefault("stream", False)
        return self.backend._request("/v1/chat/completions", payload, timeout=1800.0)


class Bonsai25ReasoningBackend(PrismSpeculativeReasoningBackend):
    # Preserve existing native ownership, cancellation and usage integration.
    runtime = "prism_speculative"

    def __init__(self, model_path, server_path=None, *, model_sha256=None, **kwargs):
        self._managed_server = not server_path
        self._selected_model_sha256 = model_sha256
        self._auto_profile_enabled = bool(kwargs.pop("auto_profile_enabled", True))
        self._native_prompt_reuse_enabled = bool(kwargs.pop("prompt_reuse", True))
        self._prefix_reusable = False
        self._calibrating = False
        self._native_help = ""
        self._execution_profile = {}
        self._cached_profile = None
        self._profile_startup_pending = False
        self._profile_fingerprint = None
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
                                text=True, timeout=30, env=self._runtime_env())
        help_text = (result.stdout or "") + (result.stderr or "")
        self._native_help = help_text
        required = {"--spec-type", "draft-mtp", "--spec-draft-n-max", "--jinja"}
        if result.returncode or not all(flag in help_text for flag in required):
            raise RuntimeError("This llama-server does not expose the required Bonsai 2.5 MTP flags")
        mode = "none" if self.mode == "none" else "mtp"
        self._plan = SpeculativePlan(self.mode, mode, target_hash, None,
                                     (self.max_draft_tokens or 2) if mode == "mtp" else 0,
                                     runtime_contract=PUBLISHER_CONTRACT)
        return {"status": "ready", "plan": self._plan.as_dict(), "model_loaded": False,
                "message": "Pinned Bonsai 2.5 weights and MTP-capable runtime verified; hardware output and speed are unmeasured."}

    def _load_selected_model(self, cancelled):
        if self._managed_server:
            try:
                self.server_path = ensure_bonsai_server(
                    lambda: self._cancelled.is_set() or self._external_cancelled(cancelled))
            except Exception as exc:
                self.last_error = str(exc)
                return False
        from core.bonsai_speed_tuning import baseline_profile
        self._prefix_reusable = False
        self._cached_profile = None
        self._profile_fingerprint = None
        self._execution_profile = baseline_profile(self)
        self._profile_startup_pending = self._auto_profile_enabled
        loaded = super()._load_selected_model(cancelled)
        if not loaded and self._cached_profile and not self._external_cancelled(cancelled):
            # A verified cache entry can become infeasible under new live memory
            # pressure. Retry the ordinary launch once, never swap artifacts.
            self._cached_profile = None
            self._execution_profile = baseline_profile(self)
            self._profile_startup_pending = False
            self._cancelled.clear()
            loaded = super()._load_selected_model(cancelled)
        if loaded:
            self._install_proxy()
        return loaded

    def _install_proxy(self):
        self.model = self.tokenizer = _BonsaiModelProxy(self)
        self.chat_handler = bool(self.mmproj_path)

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
        if profile.get("bonsai_flash") in (2, 3) and "--flash-attn" in self._native_help:
            command += ["--flash-attn", "on" if profile["bonsai_flash"] == 2 else "off"]
        command += ["--jinja", "--no-webui"]
        if "--cache-reuse" in self._native_help:
            command += ["--cache-reuse", "0"]
        if "--cache-ram" in self._native_help:
            command += ["--cache-ram", "0"]  # avoid copying the owned single-slot KV cache into extra RAM
        if self._plan and self._plan.active_mode == "mtp":
            command += ["--spec-draft-n-min", "0"]
        if self.mmproj_path:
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
        return payload

    def stream_generate_tokens(self, *args, **kwargs):
        try:
            yield from super().stream_generate_tokens(*args, **kwargs)
        finally:
            self._prefix_reusable = bool(not self._calibrating and not self._cancelled.is_set()
                                         and self.last_generation.get("status") == "completed"
                                         and self.last_generation.get("stop_type") != "tool_boundary")

    def _native_prefix_supported(self):
        return all(flag in self._native_help for flag in ("--cache-prompt", "--cache-reuse"))

    def configure_native_prompt_reuse(self, enabled):
        self._native_prompt_reuse_enabled = bool(enabled)
        self._prefix_reusable = False
        return self._native_prompt_reuse_enabled and self._native_prefix_supported()

    def cancel_generation(self):
        self._prefix_reusable = False
        return super().cancel_generation()

    def prepare_request(self):
        """Reset a completed cancellation before template/tokenizer API calls."""
        with self._io_lock:
            if not self.is_loaded or self._process is None or self._process.poll() is not None:
                raise RuntimeError("The selected Bonsai server is not running")
            self._cancelled.clear()

    def get_speculative_telemetry(self):
        result = super().get_speculative_telemetry()
        result["runtime_contract"] = PUBLISHER_CONTRACT
        result["native_prompt_reuse_enabled"] = self._native_prompt_reuse_enabled and self._native_prefix_supported()
        meter = getattr(self, "last_generation_metrics", {}) or {}
        result["ttft_s"] = meter.get("ttft_s") if self.last_generation.get("status") == "completed" else None
        result["cached_prompt_tokens"] = meter.get("cached_prompt_tokens") if self.last_generation.get("status") == "completed" else None
        result["message"] = (
            "Publisher MTP verifies proposals with the selected target. "
            "Native request measurements report actual throughput and draft acceptance; no universal speedup claim is made."
        )
        return result

    def configure_auto_speed(self, enabled=True, force=False, progress=None, cancelled=None):
        from core.bonsai_speed_tuning import configure_native_speed
        with self._io_lock:
            result = configure_native_speed(self, enabled=enabled, force=force,
                                            progress=progress, cancelled=cancelled)
            self.auto_speed_result = dict(result)
            return result

    # Preserve image and sampled-video review using the same loaded projector
    # and existing review parser, with the native chat endpoint as its transport.
    supports_media_input = GGUFReasoningBackend.supports_media_input
    _image_data_url_from_bytes = staticmethod(GGUFReasoningBackend._image_data_url_from_bytes)
    _video_frame_data_urls = GGUFReasoningBackend._video_frame_data_urls

    def review_media_input(self, path, kind, prompt=""):
        with self._io_lock:
            self.prepare_request()
            try:
                return GGUFReasoningBackend.review_media_input(self, path, kind, prompt)
            finally:
                self._prefix_reusable = False
