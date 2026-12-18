"""Opt-in, text-only EAGLE-4 GGUF through an explicitly selected local cafe-llama.cpp server.

No weights or runtime are bundled, downloaded or converted. Pinned original
model / draft provenance URLs are recorded below; the project does not redistribute either.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import tempfile
import time

from core.engines.prism_speculative_engine import PrismSpeculativeReasoningBackend
from core.speculative_runtime import SpeculativePlan, sha256_file

MODE = "eagle4_gguf"
CONTRACT = "cafe-llama-draft-eagle4"
# Byte counts reject unrelated GGUFs quickly; the whole-file SHA is mandatory.
# https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/1cff334a4a228324d4ee1f76d55d372588f0d556
_TARGETS = {
    10676423744: "46151b52a5cad673d90a00222103254864326c251130b8fc4381d6f34386b3c8",  # UD-Q2_K_XL
    13818689504: "c78958f4019f5beda8df2fe3e000abc8df535d910f9dda803ebf109a00c606ca",  # Q3_K_M
    17106773984: "7b2aec3b9ababdfd75aa17552ee95607d866e44decf547f6f12fcef85cc89f1b",  # Q4_K_M
    19834054624: "ad2e1b783498d03090cb724925553b14f74d30a82a689effd738327015b17e2d",  # Q5_K_M
}
# https://huggingface.co/quimmedes/Qwen3.8-27B-EAGLE4-GGUF/tree/cd65ebc8a7a576801bec47382bd6bfa39a8a233e
_DRAFTS = {
    613363968: "911a7ff02046791b8fbf72e54d6fcc336746e3acd453be237b3851c1aad060a2",   # Q2_0
    1302946048: "2ff10b6048f3970b102e0ecb800834ea02d105acd6ef37fcf138c20bcad55a0e",  # Q3_0
    1431089408: "91f6e533e83052eb50141aa4bfe68455f64edaa7bf8a35c906799cf13feab274",  # Q4_0
    1907863808: "d1fc3cf4d9b79f84655d5338e6bfb2be8756599b863fbaa0f9b4c45642083ba4",  # Q8_0
}


def _selected_file(value, label):
    if not value or not Path(value).is_absolute() or not Path(value).is_file():
        raise ValueError(f"Choose an existing absolute path for the EAGLE-4 {label}.")
    return str(Path(value).resolve(strict=True))


def _verified(path, known, label, cancelled):
    size = Path(path).stat().st_size
    allowed = known.get(size)
    if not allowed or sha256_file(path, cancelled) != allowed:
        raise ValueError(f"EAGLE-4 {label} is not a pinned Qwen3.8-27B {label}; no files were changed.")
    return allowed


def _help_tokens(path, environment, cancelled):
    # A timeout and output limit keep GUI preflight cancellable and prevent an
    # unexpected CLI build from filling Python's memory. A tempfile drains both
    # output streams, including on Windows, without pipe-buffer deadlocks.
    max_bytes = 1024 * 1024
    with tempfile.TemporaryFile() as output:
        child = subprocess.Popen([path, "--help"], stdin=subprocess.DEVNULL, stdout=output,
                                 stderr=subprocess.STDOUT, env=environment)
        deadline = time.monotonic() + 12
        try:
            while child.poll() is None:
                if cancelled and cancelled():
                    raise RuntimeError("EAGLE-4 verification cancelled")
                if time.monotonic() >= deadline or os.fstat(output.fileno()).st_size > max_bytes:
                    raise ValueError("EAGLE-4 server help exceeded its time or output limit.")
                try:
                    child.wait(timeout=.05)
                except subprocess.TimeoutExpired:
                    pass
            if child.returncode != 0 or output.seek(0, os.SEEK_END) > max_bytes:
                raise ValueError("The selected EAGLE-4 server did not return valid help.")
            output.seek(0)
            return set(re.findall(r"[A-Za-z0-9_-]+", output.read(max_bytes).decode(errors="replace")))
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=3)


class CafeEagle4Backend(PrismSpeculativeReasoningBackend):
    """Reuse the existing single child, cancel, tokenizer, SSE, and unload lifecycle."""
    supports_learning_modes = False
    uses_cafe_eagle4 = True

    def __init__(self, model_path, server_path, *, draft_model_path=None, mode=MODE, **kwargs):
        if mode != MODE:
            raise ValueError("Select the local EAGLE-4 GGUF mode explicitly.")
        server = _selected_file(server_path, "cafe-llama.cpp executable")
        if not os.access(server, os.X_OK) or (os.name == "nt" and Path(server).suffix.lower() != ".exe"):
            raise ValueError("Choose the trusted cafe-llama.cpp llama-server executable, not a command or batch file.")
        target = _selected_file(model_path, "target GGUF")
        draft = _selected_file(draft_model_path, "draft GGUF")
        if kwargs.get("mmproj_path") or kwargs.get("legacy_adapter_path"):
            raise ValueError("Local EAGLE-4 supports text-only target weights, without projectors or LoRA.")
        # The EAGLE head is pinned to the unchanged target. Never deploy a trained
        # adapter or inherit an old draft artifact even when a preset enables it.
        kwargs["training_base_model_id"] = None
        super().__init__(target, server, mode="none", draft_model_path=draft, **kwargs)
        self.mode = MODE
        self._child_key = ""
        self._alias = ""

    def preflight(self, cancelled=None):
        depth = self.max_draft_tokens if self.max_draft_tokens is not None else 3
        if type(depth) is not int or not 1 <= depth <= 64:
            raise ValueError("Maximum EAGLE-4 draft tokens must be an integer from 1 to 64.")
        target = _verified(self.model_path, _TARGETS, "target", cancelled)
        draft = _verified(self.draft_model_path, _DRAFTS, "draft", cancelled)
        if cancelled and cancelled():
            raise RuntimeError("EAGLE-4 verification cancelled")
        help_tokens = _help_tokens(self.server_path, self._runtime_env(), cancelled)
        if not {"draft-eagle4", "--spec-type", "--model-draft", "--offline", "--slots", "--api-key",
                "--alias", "--spec-draft-n-max", "--spec-draft-p-min"} <= help_tokens:
            raise ValueError("The selected executable lacks the required cafe-llama.cpp EAGLE-4 options.")
        self._plan = SpeculativePlan(MODE, MODE, target, draft, depth, runtime_contract=CONTRACT)
        return {"status": "ready", "model_loaded": False, "plan": self._plan.as_dict(),
                "message": "Pinned local target and draft verified; a running draft slot is checked on load."}

    def _build_command(self, port):
        if self._plan is None:
            raise RuntimeError("Validate EAGLE-4 files first.")
        self._alias = "smartai-eagle4-" + secrets.token_hex(16)
        self._child_key = secrets.token_urlsafe(32)
        return [self.server_path, "--host", "127.0.0.1", "--port", str(port), "--offline",
                "--alias", self._alias, "-m", self.model_path, "--model-draft", self.draft_model_path,
                "--spec-type", "draft-eagle4", "--spec-draft-n-max", str(self._plan.max_draft_tokens),
                "--spec-draft-p-min", "0.5", "-np", "1", "-c", str(self.n_ctx),
                "--no-context-shift", "--no-webui", "--no-ui-mcp-proxy", "--slots"]

    def _runtime_env(self):
        env = super()._runtime_env()
        # Discard inherited llama.cpp switches and model-service credentials.
        for key in list(env):
            if key.upper().startswith(("LLAMA_", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")):
                del env[key]
        if self._child_key:
            env["LLAMA_API_KEY"] = self._child_key
        return env

    def _connect(self, timeout):
        if self._process is None or self._process.poll() is not None:
            raise RuntimeError("The owned EAGLE-4 server has stopped.")
        return super()._connect(timeout)

    def _child_http_headers(self):
        return {"Authorization": "Bearer " + self._child_key}

    def _request(self, path, payload=None, timeout=120.0):
        result = super()._request(path, payload, timeout)
        if path != "/health" or result.get("status") != "ok" or self.is_loaded:
            return result
        # /props alone does NOT prove speculation: cafe can keep serving
        # normally after a failed drafter init. /slots exposes the live ctx.
        props = super()._request("/props", timeout=3.0)
        reported = props.get("model_path")
        if (props.get("model_alias") != self._alias or not isinstance(reported, str)
                or os.path.normcase(os.path.abspath(reported)) != os.path.normcase(self.model_path)):
            raise ValueError("EAGLE-4 server did not confirm this owned process and selected target.")
        slot = self._request_slots()
        if (len(slot) != 1 or not isinstance(slot[0], dict) or slot[0].get("speculative") is not True
                or self._process is None or self._process.poll() is not None):
            raise ValueError("The EAGLE-4 server has no live speculative slot; refusing ordinary decoding.")
        if type(slot[0].get("n_ctx")) is not int or slot[0]["n_ctx"] < self.n_ctx:
            raise ValueError("The EAGLE-4 slot did not confirm the requested context size.")
        return result

    def _request_slots(self):
        conn = self._connect(3.0)
        try:
            conn.request("GET", "/slots", headers=self._child_http_headers())
            self._remember_socket(conn)
            with conn.getresponse() as response:
                data = response.read(64 * 1024 + 1)
                if response.status != 200 or len(data) > 64 * 1024:
                    raise ValueError("The selected EAGLE-4 server could not verify its draft slot.")
                value = json.loads(data)
                if not isinstance(value, list):
                    raise ValueError("The EAGLE-4 server returned an invalid slots response.")
                return value
        finally:
            self._close_connection(conn)

    def _unload_locked(self):
        super()._unload_locked()
        self._alias = self._child_key = ""
        self.last_generation = {}

    def _completion_payload(self, prompt, max_tokens, temperature, top_p, **overrides):
        # Do not inherit an old backend's textual stop words for the new target.
        overrides.setdefault("stop", ["<|im_end|>", "<|endoftext|>"])
        return super()._completion_payload(prompt, max_tokens, temperature, top_p, **overrides)

    def get_speculative_telemetry(self):
        result = super().get_speculative_telemetry()
        if self.is_loaded and not self.owned_process_ids():
            result.update(mode="none", status="stopped", runtime_contract=CONTRACT,
                          message="The owned EAGLE-4 server has stopped.")
            return result
        result.update(runtime_contract=CONTRACT, message=(
            "Local EAGLE-4: the selected target verifies draft tokens. Hardware speedup has not been measured."
            if self.is_loaded else "Local EAGLE-4 is not running."))
        return result

    def configure_auto_speed(self, *_, **__):
        return {"status": "unsupported", "settings": {},
                "message": "Local EAGLE-4 uses the selected cafe-llama.cpp runtime; no benchmark was run."}
