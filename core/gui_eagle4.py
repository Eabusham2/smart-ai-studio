"""Edit an optional EAGLE-4 connection without probing or changing active models."""
from core.eagle4_config import (
    DEFAULT_BASE_URL, DEFAULT_DRAFT_MODEL, DEFAULT_TARGET_MODEL, Eagle4Config,
    load_eagle4_preferences, save_eagle4_preferences,
)


def eagle4_load_info(info, prefs_path):
    """Freeze the validated selection for this Connect attempt, not the shared catalog."""
    cfg = load_eagle4_preferences(prefs_path)
    if cfg is None:
        raise ValueError("Configure the EAGLE-4 server and save its settings before connecting.")
    return {**info, "eagle4_config": cfg}


def open_eagle4_settings(app, prefs_path, *, tk=None):
    if tk is None:
        import tkinter as tk
    existing = getattr(app, "_eagle4_dialog", None)
    if existing is not None and existing.winfo_exists():
        existing.lift()
        return
    error = ""
    try:
        cfg = load_eagle4_preferences(prefs_path)
    except (ValueError, OSError) as exc:
        cfg = None
        error = f"Saved settings could not be read: {exc}"
    window = app._eagle4_dialog = tk.Toplevel(app.root)
    window.title("EAGLE-4 server")
    window.transient(app.root)
    from core.gui_geometry import fit_window_to_screen
    fit_window_to_screen(window, 570, 400, min_width=330, min_height=320)
    colors = app.C
    window.configure(bg=colors["bg_hud"])
    body = tk.Frame(window, bg=colors["bg_hud"])
    body.pack(fill="both", expand=True, padx=14, pady=12)

    def label(text, **options):
        w = tk.Label(body, text=text, anchor="w", justify="left",
                     fg=colors["text_main"], bg=colors["bg_hud"], **options)
        w.pack(fill="x")
        return w

    help_text = label("Use an already running SGLang EAGLE-4 server on this computer or through "
                      "a loopback tunnel you set up. When you chat, this server receives the "
                      "messages in the EAGLE-4 conversation. Local models and drafting settings stay unchanged.",
                      wraplength=510)
    values = app._eagle4_values = {}
    for key, title, default in (
        ("base_url", "Server URL", DEFAULT_BASE_URL), ("target_model", "Target model", DEFAULT_TARGET_MODEL),
        ("draft_model", "Draft model", DEFAULT_DRAFT_MODEL),
    ):
        label(title)
        values[key] = tk.StringVar(value=getattr(cfg, key, default))
        tk.Entry(body, textvariable=values[key], bg=colors["btn_bg"], fg=colors["text_main"],
                 insertbackground=colors["text_main"]).pack(fill="x", pady=(0, 6))
    message = app._eagle4_status = label(error or "Save settings, then select EAGLE-4 server and click Connect.",
                                         wraplength=510)
    body.bind("<Configure>", lambda e: [w.configure(wraplength=max(190, e.width - 8))
                                        for w in (help_text, message)])

    def save():
        try:
            cfg = Eagle4Config(**{k: v.get().strip() for k, v in values.items()})
            save_eagle4_preferences(prefs_path, cfg)
        except (ValueError, OSError) as exc:
            message.configure(text=f"Settings not saved: {exc}")
            return
        message.configure(text="Saved. Use Connect to verify the server. If already connected, disconnect and reconnect.")

    row = tk.Frame(body, bg=colors["bg_hud"])
    row.pack(fill="x", pady=(6, 0))
    style = dict(bg=colors["btn_bg"], fg=colors["btn_fg"], activebackground=colors["btn_hover"],
                 activeforeground=colors["btn_fg"])
    save_button = app._eagle4_save_button = tk.Button(row, text="Save settings", command=save, **style)
    save_button.pack(side="right")
    tk.Button(row, text="Close", command=window.destroy, **style).pack(side="right", padx=6)
    window.protocol("WM_DELETE_WINDOW", window.destroy)
    window.bind("<Escape>", lambda _event: window.destroy())
