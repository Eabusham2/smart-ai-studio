"""Edit explicit, preset-bound Qwen4 server connections without contacting a server."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile

from config.qwen4_models import QWEN4_PRESETS, qwen4_preset

QWEN4_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def _preset(info):
    key = info.get("key") or info.get("id")
    if not info.get("qwen4_server") or not isinstance(key, str) or key not in QWEN4_PRESETS:
        raise ValueError("Choose an available built-in Qwen4 server preset.")
    return key, QWEN4_PRESETS[key]


def _connection(preset, address):
    from core.engines.qwen4_server_engine import Qwen4ServerConfig
    lora = {"lora_filename": preset["lora_filename"]} if preset.get("lora_filename") else {}
    return Qwen4ServerConfig(base_url=address, checkpoint_filename=preset["checkpoint_filename"],
                             model_id=preset["model_id"], projector_filename=preset["projector_filename"], **lora)


def _prefs(prefs_path, key):
    # Key comes from the curated table, not a server, attachment name, or URL.
    return Path(prefs_path).with_name(key + ".json")


def qwen4_load_info(info, prefs_path):
    """Bind the saved URL to the fixed preset identity for this Connect attempt."""
    key, preset = _preset(info)
    try:
        with _prefs(prefs_path, key).open("rb") as stream:
            raw = stream.read(8193)
    except FileNotFoundError:
        raise ValueError("Configure the Qwen4 server and save its address before connecting.") from None
    try:
        if len(raw) > 8192:
            raise ValueError
        payload = json.loads(raw)
        if not isinstance(payload, dict) or set(payload) != {"version", "base_url"} or payload["version"] != 1:
            raise ValueError
        cfg = _connection(preset, payload["base_url"])
    except (TypeError, ValueError, RecursionError):
        raise ValueError("Invalid Qwen4 connection settings. Save its loopback address again.") from None
    return {**qwen4_preset(key), "qwen4_connection": cfg}


def _save_url(info, prefs_path, address):
    key, preset = _preset(info)
    cfg = _connection(preset, address)  # local validation only
    target = _prefs(prefs_path, key)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent,
                                         prefix=".qwen4-", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump({"version": 1, "base_url": cfg.base_url}, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def open_qwen4_settings(app, info, prefs_path, *, tk=None):
    if tk is None:
        import tkinter as tk
    key, preset = _preset(info)
    dialogs = getattr(app, "_qwen4_dialogs", None)
    if dialogs is None:
        dialogs = app._qwen4_dialogs = {}
    existing = dialogs.get(key)
    if existing and existing[0].winfo_exists():
        existing[0].lift()
        return
    address = ""
    status = "Save this address, then use Connect in the model picker."
    if _prefs(prefs_path, key).exists():
        try:
            address = qwen4_load_info(info, prefs_path)["qwen4_connection"].base_url
        except (OSError, ValueError):
            status = "Saved address could not be read. Enter its loopback address again."
    window = tk.Toplevel(app.root)
    window.title(preset["name"])
    window.transient(app.root)
    colors = app.C
    window.configure(bg=colors["bg_hud"])
    from core.gui_geometry import fit_window_to_screen
    fit_window_to_screen(window, 620, 340, min_width=350, min_height=290)
    panel = tk.Frame(window, bg=colors["bg_hud"])
    panel.pack(fill="both", expand=True, padx=14, pady=12)

    def label(text):
        widget = tk.Label(panel, text=text, anchor="w", justify="left", wraplength=560,
                          bg=colors["bg_hud"], fg=colors["text_main"])
        widget.pack(fill="x", pady=(0, 6))
        return widget

    help_text = label("Enter the loopback URL of a server you already started, such as http://127.0.0.1:8080. "
                      "Studio will not launch a server or install weights. Chat and images you explicitly "
                      "send through this model go to the connected service.")
    adapter = f" Required adapter: {preset['lora_filename']}." if preset.get("lora_filename") else ""
    expected = label(f"{preset['precision']}\nUse the server alias {preset['model_id']}."
                     + adapter + " Image input is available only if Connect verifies vision support.")
    label("Server URL")
    value = tk.StringVar(value=address)
    tk.Entry(panel, textvariable=value, bg=colors["btn_bg"], fg=colors["text_main"],
             insertbackground=colors["text_main"]).pack(fill="x", pady=(0, 8))
    message = label(status)

    def wrap(event):
        for widget in (help_text, expected, message):
            widget.configure(wraplength=max(160, event.width - 8))

    panel.bind("<Configure>", wrap)

    def save():
        try:
            _save_url(info, prefs_path, value.get().strip())
        except (ValueError, OSError) as exc:
            message.configure(text=f"Settings not saved: {exc}")
            return
        message.configure(text="Saved. Use Connect to verify the server. If connected, disconnect and reconnect.")

    def close():
        dialogs.pop(key, None)
        window.destroy()

    buttons = tk.Frame(panel, bg=colors["bg_hud"])
    buttons.pack(fill="x")
    style = dict(bg=colors["btn_bg"], fg=colors["btn_fg"], activebackground=colors["btn_hover"],
                 activeforeground=colors["btn_fg"])
    save_button = tk.Button(buttons, text="Save settings", command=save, **style)
    save_button.pack(side="right")
    tk.Button(buttons, text="Close", command=close, **style).pack(side="right", padx=6)
    dialogs[key] = (window, value, save_button, message)
    window.protocol("WM_DELETE_WINDOW", close)
    window.bind("<Escape>", lambda _event: close())


def qwen4_image_available(engine):
    backend = getattr(engine, "controller_backend", None)
    supports = getattr(backend, "supports_media_input", None)
    return (
        getattr(engine, "active_backend", None) == "controller"
        and getattr(backend, "runtime", None) == "qwen4_server"
        and getattr(backend, "is_loaded", False)
        and callable(getattr(backend, "review_media_input", None))
        and callable(supports) and supports("image") is True
    )


def qwen4_review_image(engine, path, prompt, cancel_event):
    if cancel_event.is_set():
        raise InterruptedError("Qwen4 image request stopped.")
    if not qwen4_image_available(engine):
        raise ValueError("Image input is not verified for this Qwen4 connection.")
    receipt = engine.controller_backend.review_media_input(
        path=path, kind="image", prompt=prompt, cancelled=cancel_event.is_set,
    )
    if cancel_event.is_set():
        raise InterruptedError("Qwen4 image request stopped.")
    if not isinstance(receipt, dict) or receipt.get("perception_available") is not True:
        reason = receipt.get("reason") if isinstance(receipt, dict) else None
        raise ValueError(reason or "The Qwen4 server did not return an image response.")
    if not isinstance(receipt.get("review"), str) or not receipt["review"].strip():
        raise ValueError("The Qwen4 server returned an empty image response.")
    return receipt
