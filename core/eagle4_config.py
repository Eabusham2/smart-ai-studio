"""Opt-in connection settings and a read-only preflight for an EAGLE-4 SGLang server.

This client never loads a runtime, fetches weights or launches a process.
Capability comes from resolved serving metadata, not an endpoint name or a
claim about the client OS. No response bodies, API keys or prompts are logged.
"""
from __future__ import annotations

import ipaddress
import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


DEFAULT_BASE_URL = "http://127.0.0.1:30000"
DEFAULT_TARGET_MODEL = "Qwen/Qwen3.8-27B"
DEFAULT_DRAFT_MODEL = "EAGLE-Corp/Qwen3.8-27B-EAGLE4"
# Published checkpoint/target pairs; custom pairs must match the running server too.
_PUBLIC_TARGETS = {
    DEFAULT_DRAFT_MODEL: DEFAULT_TARGET_MODEL,
    "EAGLE-Corp/Nemotron-3.5-Super-VL-120B-A12B-EAGLE4":
        "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16",
}
_PREFERENCES = "eagle4_preferences.json"
_MAX_METADATA = 1024 * 1024


def _label(value: str, name: str) -> str:
    if (not isinstance(value, str) or not value.strip() or len(value) > 2048
            or any(not c.isprintable() for c in value)):
        raise ValueError(f"Enter a valid {name}.")
    return value.strip()


def _origin(url: str) -> str:
    error = "Use a loopback HTTP(S) server URL without credentials, query or fragment."
    url = _label(url, "server URL")
    try:
        parsed = urlsplit(url)
        port = parsed.port
        if (parsed.scheme not in {"http", "https"} or not parsed.hostname
                or parsed.username is not None or parsed.password is not None
                or "?" in url or "#" in url or "%" in parsed.netloc
                or parsed.path not in {"", "/", "/v1", "/v1/"} or port == 0):
            raise ValueError
        host = parsed.hostname
        # Resolve localhost to a numeric address here, not through DNS or a proxy.
        addr = ipaddress.ip_address("127.0.0.1" if host == "localhost" else host)
        if not addr.is_loopback:
            raise ValueError
        host = f"[{addr}]" if addr.version == 6 else str(addr)
        return f"{parsed.scheme}://{host}" + (f":{port}" if port is not None else "")
    except ValueError:
        raise ValueError(error) from None


@dataclass(frozen=True)
class Eagle4Config:
    """Exact model paths/Hub IDs on the server, not names chosen by Studio."""
    base_url: str
    target_model: str
    draft_model: str

    def __post_init__(self):
        object.__setattr__(self, "base_url", _origin(self.base_url))
        object.__setattr__(self, "target_model", _label(self.target_model, "target model"))
        object.__setattr__(self, "draft_model", _label(self.draft_model, "EAGLE-4 draft model"))
        if self.target_model == self.draft_model:
            raise ValueError("The target and EAGLE-4 draft must be different models.")
        expected = _PUBLIC_TARGETS.get(self.draft_model)
        # A locally staged copy can have a server filesystem path, not a Hub ID.
        if (expected and self.target_model != expected and not self.target_model.startswith("/")):
            raise ValueError(f"This published EAGLE-4 draft is for {expected}.")


@dataclass(frozen=True)
class Eagle4Status:
    available: bool
    reason: str
    served_model: str = ""


def load_eagle4_preferences(path) -> Eagle4Config | None:
    """Given APP_PREFS_FILE, read only its dedicated EAGLE-4 sibling. Never connect."""
    try:
        with Path(path).with_name(_PREFERENCES).open("rb") as src:
            data = src.read(32 * 1024 + 1)
    except FileNotFoundError:
        return None
    if len(data) > 32 * 1024:
        raise ValueError("The EAGLE-4 settings file is too large.")
    try:
        fields = json.loads(data)
        if not isinstance(fields, dict) or fields.pop("version", None) != 1:
            raise ValueError
        return Eagle4Config(**fields)
    except (TypeError, ValueError, RecursionError):
        raise ValueError("Invalid EAGLE-4 settings; save the connection again.") from None


def save_eagle4_preferences(path, config: Eagle4Config) -> None:
    """Atomically save non-secret fields without opening or updating existing Studio settings."""
    if not isinstance(config, Eagle4Config):
        raise ValueError("Invalid EAGLE-4 settings.")
    target = Path(path).with_name(_PREFERENCES)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent,
                                         prefix=".eagle4-", delete=False) as dest:
            tmp = Path(dest.name)
            json.dump({"version": 1, **asdict(config)}, dest)
        os.replace(tmp, target)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def eagle4_opener():
    """Keep even loopback traffic direct and never forward prompts or credentials on redirects."""
    return build_opener(ProxyHandler({}), _NoRedirect())


def _get_json(opener, origin, endpoint, timeout, key):
    headers = {"Accept": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    req = Request(origin + endpoint, headers=headers)
    with opener.open(req, timeout=timeout) as response:
        raw = response.read(_MAX_METADATA + 1)
    if len(raw) > _MAX_METADATA:
        raise ValueError
    result = json.loads(raw)
    if not isinstance(result, dict):
        raise ValueError
    return result


def probe_eagle4(config: Eagle4Config, timeout=3, *, api_key: str = "") -> Eagle4Status:
    """Check what a selected SGLang server is configured to serve, without generation.

    /server_info is launch-time configuration; /model_info reflects current
    target weights (including hot swaps) and the request model name. This
    checks server-reported capability, not per-token acceptance or speed.
    """
    if (not isinstance(config, Eagle4Config) or not isinstance(timeout, (float, int))
            or not math.isfinite(timeout) or not 0 < timeout <= 120):
        raise ValueError("Invalid EAGLE-4 connection or probe timeout.")
    if not isinstance(api_key, str) or not all(32 <= ord(c) < 127 for c in api_key):
        raise ValueError("Invalid EAGLE-4 API key.")

    opener = eagle4_opener()
    try:
        server = _get_json(opener, config.base_url, "/server_info", timeout, api_key)
        if server.get("speculative_algorithm") != "EAGLE_HARNESS":
            return Eagle4Status(False, "Server is not running SGLang with EAGLE_HARNESS.")
        # The harness can also run with older draft-family settings. Its public
        # defaults are eagle4/serve; never load a file named by server metadata.
        method = server.get("speculative_algorithm_config")
        if method is None or method == "":
            method = {}
        elif isinstance(method, str):
            if not method.lstrip().startswith("{"):
                return Eagle4Status(False, "Cannot verify a server-side config file; use inline harness options.")
            method = json.loads(method)
        if (not isinstance(method, dict) or method.get("draft_family", "eagle4") != "eagle4"
                or method.get("mode", "serve") not in ("serve", "static")):
            return Eagle4Status(False, "Server is not in an EAGLE-4 generation mode.")
        if server.get("model_path") != config.target_model:
            return Eagle4Status(False, "Server target model does not match the selected target.")
        if server.get("speculative_draft_model_path") != config.draft_model:
            return Eagle4Status(False, "Server EAGLE-4 draft does not match the selected draft.")
        if server.get("speculative_draft_load_format") == "dummy" or server.get("load_format") == "dummy":
            return Eagle4Status(False, "The server was started with dummy weights.")
        model = _get_json(opener, config.base_url, "/model_info", timeout, api_key)
        if model.get("model_path") != config.target_model or model.get("is_generation") is not True:
            return Eagle4Status(False, "The current generation model does not match the selected target.")
        if model.get("load_format") == "dummy":
            return Eagle4Status(False, "The current target has dummy weights.")
        # Older releases may omit the alias in /model_info; use the startup
        # alias if explicitly configured, otherwise SGLang serves model_path.
        name = _label(model.get("served_model_name") or server.get("served_model_name") or
                      config.target_model, "served model name")
    except HTTPError as exc:
        exc.close()
        return Eagle4Status(False, f"SGLang metadata returned HTTP {exc.code}; check the server and access.")
    except (OSError, URLError, HTTPException):
        return Eagle4Status(False, "Cannot reach the selected local SGLang server.")
    except (ValueError, RecursionError):
        return Eagle4Status(False, "The server returned invalid or oversized SGLang metadata.")
    return Eagle4Status(True, "SGLang reports EAGLE-4 with the selected target and draft.", name)
