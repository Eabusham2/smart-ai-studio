"""Small desktop control for serving the resident model to local clients."""
from __future__ import annotations

import functools
import os
import secrets
import threading


def api_serving(app):
    controller = getattr(app, "_local_api_ui", None)
    return bool(controller is not None and controller.reserves_model)


def _shares_chat(app):
    # Older embedders without AgentRuntime bypass the shared generation gate.
    return getattr(app, "agent_runtime", None) is not None


def desktop_busy_reason(app, *, allow_chat=False):
    if not allow_chat and getattr(getattr(app, "agent_runtime", None), "busy", False):
        return "Finish or cancel active agents before starting the API server."
    for flag in ("is_generating", "_model_load_in_progress", "_model_unload_in_progress",
                 "_model_unload_pending", "_strata_unload_pending", "_native_unload_pending",
                 "_sleep_consolidating", "_speed_ui_running"):
        if getattr(app, flag, False) and not (allow_chat and flag == "is_generating"):
            return "Finish or cancel the current model operation before starting the API server."
    engine = getattr(app, "engine", None)
    if (getattr(engine, "speed_tuning_active", False)
            or getattr(getattr(engine, "awake_consolidator", None), "is_consolidating", False)
            or getattr(getattr(app, "multimodal", None), "busy", False)):
        return "Finish the current model, learning, or media task first."
    worker = getattr(app, "_generation_worker", None)
    if not allow_chat and worker is not None and worker.is_alive():
        return "Wait for the model worker to finish."
    evaluation = getattr(app, "_eval_proc", None)
    if evaluation is not None and evaluation.poll() is None:
        return "Finish or cancel evaluation first."
    if not allow_chat and (getattr(app, "prompt_queue", ()) or any((getattr(app, "_model_prompt_queues", None) or {}).values())):
        return "Finish or clear queued prompts first."
    return ""


class LocalAPIUI:
    def __init__(self, app, *, server_factory=None, adapter_factory=None):
        from core.local_api import DEFAULT_API_MEMORY_LIMIT_GB
        self.app = app
        self.server_factory = server_factory
        self.adapter_factory = adapter_factory
        self.server = None
        self._dialog = None
        self._worker = None
        self._stopping = False
        self._paused_watchdog = None
        self.memory_limit_defaults = {"enabled": False, "limit_gb": DEFAULT_API_MEMORY_LIMIT_GB}
        self._memory_enabled_var = None
        self.max_concurrent_agents = 1
        self._agents_var = None
        self._status = "Load a text model, then start serving it to other programs."
        self.host = os.getenv("SMARTAI_API_HOST", "127.0.0.1")
        self.port = os.getenv("SMARTAI_API_PORT", "1234")
        self.api_key = os.getenv("SMARTAI_API_KEY", "")
        from config.paths import get_portable_data_dir
        tls_dir = os.path.join(get_portable_data_dir(), "api_tls")
        self.tls_enabled = os.getenv("SMARTAI_API_TLS", "").lower() in {"1", "true", "yes"}
        self.tls_certfile = os.getenv("SMARTAI_API_TLS_CERT", os.path.join(tls_dir, "fullchain.pem"))
        self.tls_keyfile = os.getenv("SMARTAI_API_TLS_KEY", os.path.join(tls_dir, "privkey.pem"))
        self.public_host = os.getenv("SMARTAI_API_PUBLIC_HOST", "")

    @property
    def reserves_model(self):
        return self.server is not None

    def create_button(self, parent, font):
        import tkinter as tk
        colors = self.app.C
        self.app.btn_local_api = tk.Button(
            parent, text="API Server", command=self.open, font=font,
            bg=colors["btn_bg"], fg=colors["btn_fg"], activebackground=colors["btn_hover"],
            activeforeground=colors["btn_fg"], highlightbackground=colors["btn_bg"],
            relief="flat", bd=0, padx=8, pady=4, cursor="hand2", highlightthickness=0,
        )
        self.app.btn_local_api.pack(side="left", padx=2)

    def start(self, *, host=None, port=None, api_key=None, memory_limit_enabled=None, memory_limit_gb=None,
              max_concurrent_agents=None, tls_enabled=None, tls_certfile=None,
              tls_keyfile=None, public_host=None):
        if self.reserves_model:
            return False
        reason = desktop_busy_reason(self.app)
        if reason:
            self._status = reason
            self._render()
            return False
        from core.local_api_engine import LoadedModelAdapter
        from core.local_api import LocalModelAPIServer, validate_concurrency, validate_memory_limit
        from core.generation_sessions import slots_for
        count = self.max_concurrent_agents if max_concurrent_agents is None else max_concurrent_agents
        try:
            count = validate_concurrency(int(count.strip()) if isinstance(count, str) and count.strip().isdecimal() else count)
        except ValueError as error:
            self._status = str(error)
            self._render()
            return False
        limit = dict(self.memory_limit_defaults)
        try:
            if memory_limit_enabled is not None:
                limit["enabled"] = memory_limit_enabled
            if memory_limit_gb is not None:
                limit["limit_gb"] = float(memory_limit_gb) if isinstance(memory_limit_gb, str) else memory_limit_gb
            limit = validate_memory_limit(limit)
        except (ValueError, TypeError, OverflowError):
            self._status = "Enter a finite API memory limit of at least 0.5 GiB."
            self._render()
            return False
        factory = self.adapter_factory or LoadedModelAdapter
        # API Pro is opt-in, regardless of the desktop Pro checkbox.
        # Keep the app's pass count as the default when a client opts in.
        settings = getattr(self.app, "settings", None)
        pro_defaults = {"best_work_passes": getattr(settings, "best_work_passes", 2)}

        def busy():
            return desktop_busy_reason(self.app, allow_chat=_shares_chat(self.app))

        adapter = factory(
            self.app.engine, selected_model=lambda: self.app.models_config.get(self.app.active_tab_id, {}),
            busy=busy, pro_defaults=pro_defaults, max_concurrent_agents=count,
            memory_limit_defaults=limit, owned_processes_provider=getattr(self.app, "_owned_runtime_pids", None),
        )
        model = adapter.model_info()
        if not model:
            self._status = "Select and load a text model with the Load button first."
            self._render()
            return False
        slots = slots_for(self.app.engine)
        try:
            self.host = str(self.host if host is None else host).strip()
            self.port = str(self.port if port is None else port).strip()
            self.api_key = self.api_key if api_key is None else str(api_key)
            self.tls_enabled = self.tls_enabled if tls_enabled is None else bool(tls_enabled)
            self.tls_certfile = self.tls_certfile if tls_certfile is None else str(tls_certfile).strip()
            self.tls_keyfile = self.tls_keyfile if tls_keyfile is None else str(tls_keyfile).strip()
            self.public_host = self.public_host if public_host is None else str(public_host).strip()
            if self.tls_enabled and not (self.tls_certfile and self.tls_keyfile):
                raise ValueError("HTTPS requires a certificate chain and private key.")
            server = (self.server_factory or LocalModelAPIServer)(
                adapter.generate, adapter.model_info, host=self.host,
                port=int(self.port), api_key=self.api_key, count_tokens=adapter.count_tokens,
                busy=busy, max_concurrent_agents=count, generation_slots=slots,
                tls_certfile=self.tls_certfile if self.tls_enabled else None,
                tls_keyfile=self.tls_keyfile if self.tls_enabled else None,
                public_host=self.public_host or None,
            )
            watchdog = getattr(self.app, "watchdog", None)
            if not _shares_chat(self.app) and watchdog is not None and getattr(watchdog, "_running", False):
                self._paused_watchdog = watchdog
                self.app._sync_memory_watchdog(force_stop=True)
            slots.configure(count)
            server.start()
        except Exception as error:
            slots.configure(None)
            self._resume_desktop_watchdog()
            self._status = f"Could not start API server: {error}"
            self._render()
            return False
        self.server = server
        self._slots = slots
        self.max_concurrent_agents = count
        if self._agents_var is not None:
            self._agents_var.set(str(count))
        self.memory_limit_defaults = limit
        if self._memory_enabled_var is not None:
            self._memory_enabled_var.set(limit["enabled"])
            self._memory_gb_var.set(str(limit["limit_gb"]))
        self._status = f"Serving {model['name']} at {server.base_url}"
        self._render()
        return True

    def stop(self):
        if self.server is None or self._stopping:
            return
        self._stopping = True
        self._status = "Stopping server and cancelling active requests…"
        self._render()
        server = self.server

        def work():
            from core.gui_dispatch import post_ui
            try:
                stopped = server.stop(timeout=2)
            except Exception as error:
                post_ui(self.app, lambda error=str(error): self._stop_failed(error))
            else:
                post_ui(self.app, lambda: self._finish_stop(server, stopped))

        self._worker = threading.Thread(target=work, name="smartai-api-stop", daemon=True)
        self._worker.start()

    def _stop_failed(self, error):
        self._stopping = False
        self._status = f"Server shutdown is incomplete: {error}. Choose Stop to retry."
        self._render()

    def _resume_desktop_watchdog(self):
        watchdog, self._paused_watchdog = self._paused_watchdog, None
        if watchdog is not None and getattr(self.app, "is_model_loaded", False):
            # Restart the same monitor and threshold without recalculating or saving desktop preferences.
            self.app._memory_watchdog_epoch += 1
            watchdog.start_monitoring()

    def _finish_stop(self, server, stopped):
        if self.server is not server:
            return
        if not stopped or server.active_requests:
            self._status = "Request cancelled; waiting for the model's current operation to finish…"
            self._render()
            self.app.root.after(200, lambda: self._finish_stop(server, not server.active_requests))
            return
        self.server = None
        self._slots.configure(None)
        self._stopping = False
        self._resume_desktop_watchdog()
        self._status = "API server stopped. The model is still loaded and ready in Studio."
        self._render()

    def shutdown_ready(self):
        if not self.reserves_model:
            return True
        self.stop()
        return False

    def _render(self):
        active = self.reserves_model
        button = getattr(self.app, "btn_local_api", None)
        if button is not None:
            button.configure(text="API • Serving" if active else "API Server")
        if self._dialog is None:
            return
        try:
            if not self._dialog.winfo_exists():
                self._dialog = None
                return
            self._status_var.set(self._status)
            self._start_button.configure(state="disabled" if active else "normal")
            self._stop_button.configure(state="normal" if active and not self._stopping else "disabled")
            self._key_button.configure(state="disabled" if active else "normal")
            self._memory_toggle.configure(state="disabled" if active else "normal")
            self._memory_entry.configure(state="normal" if self._memory_enabled_var.get() and not active else "disabled")
            for entry in self._entries:
                entry.configure(state="disabled" if active else "normal")
            self._tls_toggle.configure(state="disabled" if active else "normal")
            for widget in self._tls_entries:
                widget.configure(state="normal" if self._tls_var.get() and not active else "disabled")
            if self.server:
                self._endpoint_var.set(self.server.base_url)
            else:
                from core.local_api import _url_host
                try:
                    scheme = "https" if self._tls_var.get() else "http"
                    host = _url_host(self._public_host_var.get() or self._host_var.get())
                    self._endpoint_var.set(f"{scheme}://{host}:{self._port_var.get()}/v1")
                except ValueError:
                    self._endpoint_var.set("")
        except Exception:
            self._dialog = None

    def open(self):
        import tkinter as tk
        from tkinter import ttk, filedialog
        from core.gui_geometry import fit_window_to_screen
        from core.local_api import MAX_CONCURRENT_AGENTS
        if self._dialog is not None and self._dialog.winfo_exists():
            self._dialog.lift()
            return
        dialog = self._dialog = tk.Toplevel(self.app.root)
        dialog.title("Local model API")
        dialog.transient(self.app.root)
        fit_window_to_screen(dialog, 710, 790, min_width=540, min_height=650)
        frame = ttk.Frame(dialog, padding=16)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="Use your loaded model in other apps", font=("Arial", 16, "bold")).pack(anchor="w")
        ttk.Label(frame, text="OpenAI Chat Completions and Responses · Anthropic Messages",
                  wraplength=580).pack(anchor="w", pady=(5, 12))
        self._host_var = tk.StringVar(value=self.host)
        self._port_var = tk.StringVar(value=self.port)
        self._key_var = tk.StringVar(value=self.api_key)
        self._entries = []
        for label, variable, secret in (("Listen address", self._host_var, False),
                                        ("Port", self._port_var, False),
                                        ("API key (optional on localhost)", self._key_var, True)):
            row = ttk.Frame(frame)
            row.pack(fill="x", pady=4)
            ttk.Label(row, text=label, width=29).pack(side="left")
            entry = ttk.Entry(row, textvariable=variable, show="•" if secret else "")
            entry.pack(side="left", fill="x", expand=True)
            self._entries.append(entry)
        ttk.Label(frame, text="127.0.0.1 serves this computer. For your LAN, use 0.0.0.0 and set an API key.",
                  wraplength=580).pack(anchor="w", pady=5)
        if self._agents_var is None:
            self._agents_var = tk.StringVar(self.app.root, value=str(self.max_concurrent_agents))
        agents = ttk.Frame(frame)
        agents.pack(fill="x", pady=(6, 2))
        ttk.Label(agents, text="Max concurrent agents", width=29).pack(side="left")
        picker = ttk.Spinbox(agents, from_=1, to=MAX_CONCURRENT_AGENTS, width=6, textvariable=self._agents_var)
        picker.pack(side="left")
        self._entries.append(picker)
        ttk.Label(frame, text="Shared across Studio chat and API requests on this model. Send one request "
                  "per agent. Single-stream backends take turns.", wraplength=580,
                  justify="left").pack(anchor="w", pady=3)
        if self._memory_enabled_var is None:
            self._memory_enabled_var = tk.BooleanVar(self.app.root, value=self.memory_limit_defaults["enabled"])
            self._memory_gb_var = tk.StringVar(self.app.root, value=str(self.memory_limit_defaults["limit_gb"]))
        memory = ttk.Frame(frame)
        memory.pack(fill="x", pady=(6, 2))
        self._memory_toggle = ttk.Checkbutton(memory, text="API memory limit", variable=self._memory_enabled_var,
                                              command=self._render)
        self._memory_toggle.pack(side="left")
        self._memory_entry = ttk.Entry(memory, textvariable=self._memory_gb_var, width=8)
        self._memory_entry.pack(side="left", padx=(12, 4))
        ttk.Label(memory, text="GiB").pack(side="left")
        ttk.Label(frame, text="Clients can override this default. When Studio and its workers exceed the limit, "
                  "the request is cancelled at the next memory check.", wraplength=580,
                  justify="left").pack(anchor="w", pady=3)
        self._tls_var = tk.BooleanVar(dialog, value=self.tls_enabled)
        self._cert_var = tk.StringVar(dialog, value=self.tls_certfile)
        self._tls_key_var = tk.StringVar(dialog, value=self.tls_keyfile)
        self._public_host_var = tk.StringVar(dialog, value=self.public_host)
        self._tls_toggle = ttk.Checkbutton(frame, text="HTTPS (TLS)", variable=self._tls_var, command=self._render)
        self._tls_toggle.pack(anchor="w", pady=(6, 2))
        self._tls_entries = []
        for label, variable, browse in (("Public IP / hostname (optional)", self._public_host_var, False),
                                        ("Certificate chain (PEM)", self._cert_var, True),
                                        ("Private key (PEM)", self._tls_key_var, True)):
            row = ttk.Frame(frame)
            row.pack(fill="x", pady=2)
            ttk.Label(row, text=label, width=29).pack(side="left")
            entry = ttk.Entry(row, textvariable=variable)
            entry.pack(side="left", fill="x", expand=True)
            self._tls_entries.append(entry)
            if browse:
                def choose(v=variable):
                    path = filedialog.askopenfilename(parent=dialog, title="Select TLS PEM file")
                    if path:
                        v.set(path)
                button = ttk.Button(row, text="Browse", command=choose)
                button.pack(side="left", padx=(4, 0))
                self._tls_entries.append(button)
        ttk.Label(frame, text="Use a trusted certificate matching the public IP/hostname. "
                  "Forward only this HTTPS port; certificate issuance/renewal must be configured separately.",
                  wraplength=640, justify="left").pack(anchor="w", pady=3)
        actions = ttk.Frame(frame)
        actions.pack(fill="x", pady=10)
        self._start_button = ttk.Button(actions, text="Start server", command=lambda: self.start(
            host=self._host_var.get(), port=self._port_var.get(), api_key=self._key_var.get(),
            memory_limit_enabled=self._memory_enabled_var.get(), memory_limit_gb=self._memory_gb_var.get(),
            max_concurrent_agents=self._agents_var.get(), tls_enabled=self._tls_var.get(),
            tls_certfile=self._cert_var.get(), tls_keyfile=self._tls_key_var.get(),
            public_host=self._public_host_var.get() if self._tls_var.get() else ""))
        self._start_button.pack(side="left")
        self._stop_button = ttk.Button(actions, text="Stop server", command=self.stop)
        self._stop_button.pack(side="left", padx=6)
        self._key_button = ttk.Button(actions, text="Generate key", command=lambda: self._key_var.set(secrets.token_urlsafe(32)))
        self._key_button.pack(side="right")
        self._endpoint_var = tk.StringVar(value="")
        self._status_var = tk.StringVar(value=self._status)
        endpoint_row = ttk.Frame(frame)
        endpoint_row.pack(fill="x", pady=5)
        ttk.Entry(endpoint_row, textvariable=self._endpoint_var, state="readonly").pack(side="left", fill="x", expand=True)

        def copy_url():
            self.app.root.clipboard_clear()
            self.app.root.clipboard_append(self._endpoint_var.get())

        ttk.Button(endpoint_row, text="Copy URL", command=copy_url).pack(side="left", padx=(6, 0))
        ttk.Label(frame, text="Model ID: smart-ai-studio\nClaude Code base URL: omit /v1 from the URL above.",
                  wraplength=580).pack(anchor="w", pady=5)
        ttk.Label(frame, textvariable=self._status_var, wraplength=580, justify="left").pack(anchor="w", pady=8)
        ttk.Label(frame, text="API Pro is off by default. Set smartai.pro.enabled to true to opt in. "
                  "Stop the server to switch models or change limits.",
                  wraplength=580, justify="left").pack(anchor="w", pady=5)
        self._render()


def install_local_api_ui(module=None):
    from core.gui_extensions import resolve_gui_module
    mod = resolve_gui_module(module)
    cls = mod.SmartAIChatbotApp
    if getattr(cls, "_local_api_ui_installed", False):
        return

    def guard(method, *, chat=False, queued=False):
        @functools.wraps(method)
        def guarded(self, *args, **kwargs):
            if api_serving(self) and not (chat and _shares_chat(self)):
                if queued:
                    self.root.after(250, lambda: guarded(self, *args, **kwargs))
                else:
                    self._local_api_ui._status = "Stop the API server before using this model in Studio."
                    self._local_api_ui.open()
                    self._local_api_ui._render()
                return None
            return method(self, *args, **kwargs)
        return guarded

    for name in ("_on_send_message", "_on_steer_button_pressed", "_execute_steered_generation",
                 "_on_toggle_load_unload", "_on_switch_model_tab", "_on_open_sleep_consolidation_panel",
                 "_on_reset_and_reinstall_single_confirm", "_remove_hf_fetched_model",
                 "_on_download_hf_model", "_on_import_custom_model_dialog", "_on_fetch_custom_hf_model_dialog",
                 "_on_memory_limit_toggle", "_on_memory_limit_entry_commit", "_run_queued_task",
                 "_open_eval_window", "_open_lossless_speedups", "_on_new_chat", "_on_clear_chat",
                 "_learning_implementation_changed"):
        method = getattr(cls, name, None)
        if callable(method):
            chat = name in {"_on_send_message", "_on_steer_button_pressed", "_execute_steered_generation", "_run_queued_task"}
            setattr(cls, name, guard(method, chat=chat, queued=name == "_run_queued_task"))

    close = cls._on_close_app

    @functools.wraps(close)
    def close_after_api(self, *args, **kwargs):
        controller = getattr(self, "_local_api_ui", None)
        if controller is not None and not controller.shutdown_ready():
            self.root.after(100, lambda: close_after_api(self, *args, **kwargs))
            return
        return close(self, *args, **kwargs)

    sync_watchdog = getattr(cls, "_sync_memory_watchdog", None)
    if callable(sync_watchdog):
        @functools.wraps(sync_watchdog)
        def sync_desktop_watchdog(self, model_info=None, *, force_stop=False):
            return sync_watchdog(self, model_info, force_stop=force_stop or (api_serving(self) and not _shares_chat(self)))
        cls._sync_memory_watchdog = sync_desktop_watchdog

    emergency = getattr(cls, "_on_memory_pressure_emergency", None)
    if callable(emergency):
        @functools.wraps(emergency)
        def emergency_after_api(self, *args, **kwargs):
            # A desktop sample already in flight when the listener started belongs to the old policy.
            if api_serving(self) and not _shares_chat(self):
                return
            return emergency(self, *args, **kwargs)
        cls._on_memory_pressure_emergency = emergency_after_api
    cls._on_close_app = close_after_api
    cls._local_api_ui_installed = True
