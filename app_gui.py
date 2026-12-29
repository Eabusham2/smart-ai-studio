"""
Smart AI Studio — High-Readability Single-Chat Studio with Live Real-Time Token Streaming,
ChatGPT-Style Side-by-Side Interactive AI Canvas, Custom Model Importer, Live Steer (Cmd/Ctrl+Enter),
Task Queue, Dynamic Unit Scaling, and a Clean Single-Row Top Navigation Bar.
"""

import ast
import json
import math
import os
import platform
import queue
import re
import subprocess
import sys
import sqlite3
import threading
import time
import tkinter as tk
import webbrowser
from datetime import datetime
from tkinter import filedialog, messagebox, ttk
from typing import Any, Callable, Dict, List, Optional, Tuple

from config.paths import get_bundled_model_path, get_custom_models_file, get_portable_data_dir, inspect_mlx_model_folder, terminate_existing_app_instances
from config.settings import Settings, get_settings
from config.bonsai_models import bonsai_model_info, cross_platform_mlx_presets
from config.strata_models import STRATA_PRESETS, get_strata_preset
from core.context_memory import ChatArchive, completed_groups
from core.training_memory import backend_label
from core.autonomous_learner import make_autonomous_learner
from consolidation.daemon import SleepConsolidationDaemon
from core.audio_engine import AudioGenerationEngine
from core.media_engine import MediaGenerationEngine
from core.media_orchestrator import MediaController
from core.hf_downloader import is_model_cached_locally, purge_local_model_cache, download_model_from_hf
from core.model_policy import admit_hf_model, admit_local_model
from core.cross_platform_mlx import native_mlx_platform, tensorfold_platform
from core.model_import_entry import import_runtime_choices, make_imported_model_entry
from core.model_import_download import download_imported_model
from core.memory_watchdog import SystemMemoryWatchdog
from core.learning_sources import inspect_learning_source
from core.platform import get_auto_context_window_size
from core.gui_geometry import fit_window_to_screen
from core.gui_session_preferences import load_session_preferences, remember_session_preferences
from core.pro_engine import ProReasoningEngine, parse_reasoning_and_response
from core.tools import AgentToolRegistry
from memory.db import EpisodicMemoryDB


# ─────────────────────────────────────────────────────────
#  DYNAMIC UNIT FORMATTERS (100 -> K -> M -> B -> T)
# ─────────────────────────────────────────────────────────
def format_added_synapses(count: float) -> str:
    """Formats added/learned parameters dynamically: 100 -> K -> M -> B -> Params."""
    if count == 0:
        return "+0 Params"
    elif count < 1000:
        return f"+{int(count)} Params"
    elif count < 1_000_000:
        return f"+{count / 1000:.1f}K Params"
    elif count < 1_000_000_000:
        return f"+{count / 1_000_000:.2f}M Params"
    else:
        return f"+{count / 1_000_000_000:.2f}B Params"


format_added_params = format_added_synapses


def format_parameter_count(param_val: float) -> str:
    """Formats total model parameters dynamically: M -> B -> T."""
    if param_val < 1_000_000_000:
        return f"{param_val / 1_000_000:.0f}M"
    elif param_val < 1_000_000_000_000:
        return f"{param_val / 1_000_000_000:.1f}B"
    else:
        return f"{param_val / 1_000_000_000_000:.2f}T"


def detect_system_theme() -> str:
    """Detects whether macOS, Windows, or Linux is running in dark or light mode."""
    if platform.system() == "Darwin":
        try:
            import subprocess
            res = subprocess.run(
                ["defaults", "read", "-g", "AppleInterfaceStyle"],
                capture_output=True, text=True, timeout=1.0
            )
            if "Dark" in res.stdout:
                return "dark"
            return "light"
        except Exception:
            return "dark"
    elif platform.system() == "Windows":
        try:
            import winreg
            key = winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize")
            val, _ = winreg.QueryValueEx(key, "AppsUseLightTheme")
            return "light" if val == 1 else "dark"
        except Exception:
            return "dark"
    return "dark"


# ─────────────────────────────────────────────────────────
#  AUTO LIGHT / DARK DUAL-MODE PALETTES (PURE B&W BUTTONS)
# ─────────────────────────────────────────────────────────
_THEMES = {
    "dark": {
        "bg_app":        "#080c14",   # Deep navy midnight background (Reverted)
        "bg_hud":        "#0e1626",   # Navy top bar (Reverted)
        "bg_resources":  "#0e1626",   # Slide-out resource drawer
        "bg_chat":       "#080c14",   # Chat area background
        "bg_card":       "#172033",   # Card container
        "bg_card_hover": "#1e293b",   # Hover state
        "btn_bg":        "#000000",   # Pure Solid Black Button
        "btn_fg":        "#ffffff",   # Pure Solid White Text
        "btn_hover":     "#000000",
        "btn_primary_bg":"#ffffff",   # Pure Solid White Button (Send/Run)
        "btn_primary_fg":"#000000",   # Pure Solid Black Text (Send/Run)
        "btn_primary_hover":"#ffffff",
        "badge_bg":      "#000000",   # Pure Solid Black Badge
        "badge_fg":      "#ffffff",   # Pure Solid White Text
        "bg_input":      "#0e1626",   # Input box background
        "bg_input_inner":"#080c14",   # Inner text field
        "bg_user_bubble":"#172033",   # User message bubble
        "bg_ai_bubble":  "#080c14",   # AI message bubble
        "border":        "#1e293b",   # Card / panel borders
        "border_focus":  "#38bdf8",   # Input focus border
        "text_main":     "#ffffff",   # Pure Solid White Primary Text
        "text_muted":    "#ffffff",   # Pure Solid White Secondary Text
        "text_placeholder":"#71717a", # Subtle muted ghost text for placeholder
        "accent_cyan":   "#38bdf8",   # Sky Cyan accent
        "accent_green":  "#4ade80",   # Emerald Green accent
        "accent_purple": "#c084fc",   # Purple accent
        "accent_orange": "#fb923c",   # Orange accent
        "accent_yellow": "#facc15",   # Yellow accent
        "accent_red":    "#f87171",   # Red accent
        "code_bg":       "#0f172a",   # Monospace code block container
        "code_border":   "#1e293b",   # Code container border
        "code_fg":       "#ffffff",   # Pure Solid White Code text
        "bg_thinking":   "#131d33",   # Thinking process card
        "bg_inline_code":"#1e293b",   # Inline code background
        "bg_tool":       "#091b14",   # Tool execution card
        "bg_steer":      "#2e1065",   # Steer message background
        "bg_queue":      "#451a03",   # Queue message background
        "canvas_bg":     "#080c14",   # AI Canvas background
        "canvas_hdr":    "#0e1626",   # AI Canvas header
    },
    "light": {
        "bg_app":        "#f8fafc",   # Soft Light background (Reverted)
        "bg_hud":        "#f1f5f9",   # Top bar (Slate 100) (Reverted)
        "bg_resources":  "#f1f5f9",   # Slide-out resource drawer
        "bg_chat":       "#f8fafc",   # Chat area background
        "bg_card":       "#f1f5f9",   # Card background
        "bg_card_hover": "#e2e8f0",   # Hover state
        "btn_bg":        "#ffffff",   # Pure Solid White Button
        "btn_fg":        "#000000",   # Pure Solid Black Text
        "btn_hover":     "#ffffff",
        "btn_primary_bg":"#000000",   # Pure Solid Black Button (Send/Run)
        "btn_primary_fg":"#ffffff",   # Pure Solid White Text (Send/Run)
        "btn_primary_hover":"#000000",
        "badge_bg":      "#ffffff",   # Pure Solid White Badge
        "badge_fg":      "#000000",   # Pure Solid Black Text
        "bg_input":      "#f1f5f9",   # Input box background
        "bg_input_inner":"#ffffff",   # Inner text field
        "bg_user_bubble":"#f1f5f9",   # User message bubble
        "bg_ai_bubble":  "#f8fafc",   # AI message bubble
        "border":        "#e2e8f0",   # Card / panel borders
        "border_focus":  "#0284c7",   # Input focus border
        "text_main":     "#000000",   # Pure Solid Black Primary Text
        "text_muted":    "#000000",   # Pure Solid Black Secondary Text
        "text_placeholder":"#64748b", # Subtle muted ghost text for placeholder
        "accent_cyan":   "#0284c7",   # Sky Blue accent
        "accent_green":  "#15803d",   # Green accent
        "accent_purple": "#7e22ce",   # Deep Purple accent
        "accent_orange": "#c2410c",   # Deep Orange accent
        "accent_yellow": "#a16207",   # Amber / Yellow accent
        "accent_red":    "#b91c1c",   # Red accent
        "code_bg":       "#f1f5f9",   # Monospace code block container
        "code_border":   "#e2e8f0",   # Code container border
        "code_fg":       "#000000",   # Pure Solid Black Code text
        "bg_thinking":   "#f1f5f9",   # Thinking process card
        "bg_inline_code":"#e2e8f0",   # Inline code background
        "bg_tool":       "#dcfce7",   # Tool execution card
        "bg_steer":      "#f3e8ff",   # Steer message background
        "bg_queue":      "#fef3c7",   # Queue message background
        "canvas_bg":     "#f8fafc",   # AI Canvas background
        "canvas_hdr":    "#f1f5f9",   # AI Canvas header
    }
}

_INITIAL_THEME = detect_system_theme()
_COLORS = dict(_THEMES[_INITIAL_THEME])

_FONT_FAMILY = "SF Pro Display" if platform.system() == "Darwin" else "Segoe UI"
_FONT_MONO_FAMILY = "SF Mono" if platform.system() == "Darwin" else "Consolas"

_FONT_TITLE = (_FONT_FAMILY, 15, "bold")
_FONT_TAB = (_FONT_FAMILY, 12, "bold")
_FONT_H1 = (_FONT_FAMILY, 18, "bold")
_FONT_H2 = (_FONT_FAMILY, 16, "bold")
_FONT_H3 = (_FONT_FAMILY, 14, "bold")
_FONT_MAIN = (_FONT_FAMILY, 14)          # Large crisp 14pt body text
_FONT_INPUT = (_FONT_FAMILY, 15)         # Prominent 15pt text for input box
_FONT_BOLD = (_FONT_FAMILY, 14, "bold")
_FONT_ITALIC = (_FONT_FAMILY, 14, "italic")
_FONT_BOLD_ITALIC = (_FONT_FAMILY, 14, "bold", "italic")
_FONT_SMALL = (_FONT_FAMILY, 12)
_FONT_TINY = (_FONT_FAMILY, 10)
_FONT_TINY_BOLD = (_FONT_FAMILY, 10, "bold")
_FONT_MONO = (_FONT_MONO_FAMILY, 13)     # Clear 13pt monospace for code
_FONT_INLINE_MONO = (_FONT_MONO_FAMILY, 12)


def _chat_font(font):
    """Only transcript text is one point smaller; controls keep their fonts."""
    family, size, *style = font
    return (family, max(1, size - 1), *style)


CUSTOM_MODELS_FILE = get_custom_models_file()
APP_PREFS_FILE = os.path.join(get_portable_data_dir(), "app_preferences.json")


# ─────────────────────────────────────────────────────────
#  SOLID B&W BUTTON COMPONENT (BYPASSES MACOS AQUA GREYING)
# ─────────────────────────────────────────────────────────
class SolidButton(tk.Label):
    """
    Cross-platform solid button implemented on tk.Label.
    Bypasses macOS Aqua NSButton native rendering which forces grey backgrounds and grey text.
    Guarantees 100% pixel-perfect solid background and crisp foreground colors on macOS, Linux, and Windows.
    """
    def __init__(self, parent, text="", command=None, bg=None, fg=None,
                 font=None, padx=10, pady=5, cursor="hand2", state="normal", **kwargs):
        self._command = command
        self._state = state
        self._normal_bg = bg if bg is not None else _COLORS.get("btn_bg", "#000000")
        self._normal_fg = fg if fg is not None else _COLORS.get("btn_fg", "#ffffff")
        self._hover_bg = kwargs.pop("activebackground", self._normal_bg)
        self._hover_fg = kwargs.pop("activeforeground", self._normal_fg)
        relief = kwargs.pop("relief", "flat")
        bd = kwargs.pop("bd", kwargs.pop("borderwidth", 0))
        kwargs.pop("highlightbackground", None)
        kwargs.pop("highlightthickness", None)
        
        super().__init__(
            parent, text=text, font=font, bg=self._normal_bg, fg=self._normal_fg,
            padx=padx, pady=pady, cursor=cursor if state == "normal" else "arrow",
            relief=relief, bd=bd, **kwargs
        )
        
        self.bind("<Button-1>", self._on_click)
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)

    def _on_click(self, event=None):
        if self._state == "normal" and self._command:
            self._command()

    def _on_enter(self, event=None):
        if self._state == "normal":
            super().configure(bg=self._hover_bg, fg=self._hover_fg)

    def _on_leave(self, event=None):
        if self._state == "normal":
            super().configure(bg=self._normal_bg, fg=self._normal_fg)

    def invoke(self):
        """Simulates button click (for test suite compatibility)."""
        if self._state == "normal" and self._command:
            self._command()

    def configure(self, **kwargs):
        if "command" in kwargs:
            self._command = kwargs.pop("command")
        if "state" in kwargs:
            self._state = kwargs.pop("state")
            if self._state == "disabled":
                kwargs["cursor"] = "arrow"
            else:
                kwargs["cursor"] = "hand2"
        if "bg" in kwargs:
            self._normal_bg = kwargs["bg"]
        if "fg" in kwargs:
            self._normal_fg = kwargs["fg"]
        if "activebackground" in kwargs:
            self._hover_bg = kwargs.pop("activebackground")
        if "activeforeground" in kwargs:
            self._hover_fg = kwargs.pop("activeforeground")
        kwargs.pop("highlightbackground", None)
        kwargs.pop("highlightthickness", None)
        super().configure(**kwargs)

    config = configure

    def cget(self, key):
        # Tk's underlying Label remains "normal"; expose the actual button
        # state so model loading/tuning can reliably capture and restore it.
        if key == "state":
            return self._state
        if key == "command":
            return self._command
        if key == "activebackground":
            return self._hover_bg
        if key == "activeforeground":
            return self._hover_fg
        return super().cget(key)

    __getitem__ = cget


tk.Button = SolidButton


class SmartAIChatbotApp:
    """Clean, high-readability single-chat studio with real-time streaming, AI Canvas, custom model importer, steer & queue."""

    def __init__(self, root: tk.Tk, settings: Optional[Settings] = None):
        self.root = root
        self.settings = settings or get_settings()
        self.current_theme = detect_system_theme()
        self.C = dict(_THEMES[self.current_theme])
        _COLORS.clear()
        _COLORS.update(self.C)

        # Built-in Default Models Configuration (Expanded Multi-Modal & Uncensored Presets)
        is_apple_silicon = platform.system() == "Darwin" and platform.machine().lower() in ("arm64", "aarch64")
        # Text presets are strictly verified true-ternary. A plain low-bit quant is not enough.
        self.models_config = {
            "model_1": bonsai_model_info(is_apple_silicon=is_apple_silicon),
            "model_2": bonsai_model_info(crack=True, is_apple_silicon=is_apple_silicon),
            "model_3": {
                "name": "RealVisXL V5.0 (High-Res Photoreal Uncensored)",
                "short_name": "RealVisXL V5.0 (SDXL)",
                "repo_id": "SG161222/RealVisXL_V5.0",
                "model_path": None,
                "model_type": "image",
                "precision": "FP16 / SafeTensors (16GB RAM Optimized)",
                "raw_params": 6_600_000_000,
                "base_params": "6.6B",
                "est_speed": "🎨 ~8 it/s",
                "max_context": 4_096,
                "vram": "6.2 GB / 16 GB",
                "tag": "📸 RealVisXL V5.0 (SDXL)",
                "accent": "#ec4899"
            },
            "model_4": {
                "name": "Z-Image Turbo NSFW v2 (Q8 GGUF High-Res)",
                "short_name": "Z-Image Turbo NSFW v2",
                "repo_id": "lesliemore/z-image-turbo-nsfw-v2-GGUF",
                "model_path": None,
                "model_type": "image",
                "precision": "Q8_0 GGUF Quantized",
                "raw_params": 4_000_000_000,
                "base_params": "4.0B",
                "est_speed": "⚡ ~14 it/s",
                "max_context": 4_096,
                "vram": "4.5 GB / 16 GB",
                "tag": "⚡ Z-Image Turbo Q8",
                "accent": "#a855f7"
            },
            "model_5": {
                "name": "Qwen Image Edit Rapid AIO (Text & Image in GGUF)",
                "short_name": "Qwen Image Edit AIO",
                "repo_id": "Phil2Sat/Qwen-Image-Edit-Rapid-AIO-GGUF",
                "model_path": None,
                "model_type": "image",
                "precision": "Rapid AIO GGUF (Text & Image In)",
                "raw_params": 7_000_000_000,
                "base_params": "7.0B",
                "est_speed": "🎨 ~16 t/s",
                "max_context": 32_768,
                "vram": "5.2 GB / 16 GB",
                "tag": "🎨 Qwen Image Edit Rapid",
                "accent": "#06b6d4"
            },
            "model_6": {
                "name": "Ideogram Instant Uncensored (16GB RAM Turbo)",
                "short_name": "Ideogram Instant (16GB)",
                "repo_id": "SG161222/RealVisXL_V5.0",
                "model_path": None,
                "model_type": "image",
                "precision": "4-Step Instant Diffusion",
                "raw_params": 3_500_000_000,
                "base_params": "3.5B",
                "est_speed": "✨ ~18 it/s",
                "max_context": 2_048,
                "vram": "3.8 GB / 16 GB",
                "tag": "✨ Ideogram Instant NSFW",
                "accent": "#eab308"
            },
            "model_7": {
                "name": "LTX-Video 2.5 (MLX Q4 High-Res Video & Audio)",
                "short_name": "LTX-Video 2.5 (MLX)",
                "repo_id": "dgrauet/ltx-2.5-mlx-q4",
                "model_path": None,
                "model_type": "video",
                "precision": "Q4 Apple Silicon MLX Native",
                "raw_params": 5_000_000_000,
                "base_params": "5.0B",
                "est_speed": "🎬 ~4 fps",
                "max_context": 8_192,
                "vram": "5.8 GB / 16 GB",
                "tag": "🎬 LTX-Video 2.5 Q4",
                "accent": "#10b981"
            },
            "model_8": {
                "name": "Wan 2.2 Remix (GGUF Q4 Motion Engine)",
                "short_name": "Wan 2.2 Remix (GGUF)",
                "repo_id": "freeguyfroverrrr/Wan-2.2-Remix-GGUF",
                "model_path": None,
                "model_type": "video",
                "precision": "Q4 GGUF Quantized",
                "raw_params": 5_000_000_000,
                "base_params": "5.0B",
                "est_speed": "🎥 ~5 fps",
                "max_context": 8_192,
                "vram": "5.9 GB / 16 GB",
                "tag": "🎥 Wan 2.2 Remix Q4",
                "accent": "#6366f1"
            },
            "model_9": {
                "name": "MiniMax-H3 MLX 4-bit (AfterMidnight NSFW LoRA)",
                "short_name": "MiniMax-H3 AfterMidnight",
                "repo_id": "pipenetwork/MiniMax-H3-MLX-4bit",
                "model_path": None,
                "model_type": "video",
                "precision": "4-bit MLX + Rank 32 LoRA",
                "raw_params": 4_000_000_000,
                "base_params": "4.0B",
                "est_speed": "🌙 ~26 t/s",
                "max_context": 8_192,
                "vram": "5.7 GB / 16 GB",
                "tag": "🌙 MiniMax-H3 AfterMidnight",
                "accent": "#8b5cf6"
            },
            "model_10": {
                "name": "Bonsai Image Ternary 4B (HQ Clean)",
                "short_name": "Bonsai Image Ternary 4B",
                "repo_id": "prism-ml/bonsai-image-ternary-4B-mlx-2bit" if is_apple_silicon else "prism-ml/bonsai-image-ternary-4B-unpacked",
                "model_path": None,
                "model_type": "image",
                "real_media_engine": True,
                "precision": "Ternary 1.58-bit image transformer",
                "raw_params": 4_000_000_000,
                "base_params": "4.0B",
                "est_speed": "🎨 HQ 4-step",
                "max_context": 4_096,
                "vram": "~4 GB / 16 GB",
                "tag": "🌲 Bonsai Image Ternary",
                "accent": "#22c55e"
            },
            "model_11": {
                "name": "FLUX.2 Klein 4B (HQ Clean Detail)",
                "short_name": "FLUX.2 Klein 4B",
                "repo_id": "mlx-community/flux2-klein-4b-4bit" if is_apple_silicon else "black-forest-labs/FLUX.2-klein-4B",
                "model_path": None,
                "model_type": "image",
                "real_media_engine": True,
                "image_backend": "mflux" if is_apple_silicon else "diffusers",
                "precision": "4-bit MLX/mflux on Mac; Diffusers elsewhere",
                "raw_params": 4_000_000_000,
                "base_params": "4.0B",
                "est_speed": "🎨 HQ 4-step",
                "max_context": 0,
                "vram": "~4.6 GB model on Mac / ~13 GB VRAM elsewhere",
                "inference_steps": 4,
                "tag": "✨ FLUX.2 Klein HQ",
                "accent": "#14b8a6"
            },
            "model_12": {
                "name": "Wan2.1 T2V 1.3B (Clean Local Video)",
                "short_name": "Wan2.1 T2V 1.3B",
                "repo_id": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
                "model_path": None,
                "model_type": "video",
                "real_media_engine": True,
                "precision": "Diffusers FP16/BF16 with low-memory slicing",
                "raw_params": 1_300_000_000,
                "base_params": "1.3B",
                "est_speed": "🎥 480p/720p local",
                "max_context": 0,
                "vram": "<16 GB low-memory runtime",
                "inference_steps": 30,
                "frames": 49,
                "tag": "🎥 Wan 1.3B Clean Video",
                "accent": "#0ea5e9"
            },
            "model_13": {
                "name": "CogVideoX 2B (Consistent HQ Local Video)",
                "short_name": "CogVideoX 2B",
                "repo_id": "zai-org/CogVideoX-2b",
                "model_path": None,
                "model_type": "video",
                "real_media_engine": True,
                "precision": "Diffusers FP16 low-memory runtime",
                "raw_params": 2_000_000_000,
                "base_params": "2.0B",
                "est_speed": "🎬 Consistent local video",
                "max_context": 0,
                "vram": "~4-10 GB optimized Diffusers",
                "inference_steps": 50,
                "frames": 49,
                "tag": "🎬 CogVideoX 2B HQ",
                "accent": "#3b82f6"
            },
            "model_14": {
                "name": "Stable Audio 3 Small Music",
                "short_name": "Stable Audio 3 Music",
                "repo_id": "mlx-community/stable-audio-3-small-music" if is_apple_silicon else "stabilityai/stable-audio-3-small-music",
                "model_path": None,
                "model_type": "audio",
                "audio_backend": "mlx_audio" if is_apple_silicon else "stable_audio_3",
                "audio_variant": "small-music",
                "precision": "MLX on Mac / native Stable Audio 3 elsewhere",
                "raw_params": 568_000_000,
                "base_params": "0.57B",
                "est_speed": "🎵 Music",
                "max_context": 0,
                "vram": "~3.5 GB on Mac / <16 GB",
                "tag": "🎵 Stable Audio 3 Music",
                "accent": "#f59e0b"
            },
            "model_15": {
                "name": "Stable Audio 3 Small SFX",
                "short_name": "Stable Audio 3 SFX",
                "repo_id": "mlx-community/stable-audio-3-small-sfx" if is_apple_silicon else "stabilityai/stable-audio-3-small-sfx",
                "model_path": None,
                "model_type": "audio",
                "audio_backend": "mlx_audio" if is_apple_silicon else "stable_audio_3",
                "audio_variant": "small-sfx",
                "precision": "MLX on Mac / native Stable Audio 3 elsewhere",
                "raw_params": 568_000_000,
                "base_params": "0.57B",
                "est_speed": "🔊 SFX",
                "max_context": 0,
                "vram": "~3.5 GB on Mac / <16 GB",
                "tag": "🔊 Stable Audio 3 SFX",
                "accent": "#fb7185"
            },
            "model_16": {
                "repo_id": "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized",
                "model_path": None,
                "model_type": "image",
                "real_media_engine": True,
                "max_context": 0,
                "accent": "#06b6d4",
            }
        }
        from config.media_models import apply_builtin_media_catalog
        if not is_apple_silicon and native_mlx_platform():
            self.models_config.update(cross_platform_mlx_presets())
        apply_builtin_media_catalog(self.models_config)
        self.models_config.update({key: get_strata_preset(key) for key in STRATA_PRESETS})
        self._load_saved_custom_models()
        from config.eagle4_preset import EAGLE4_MODEL_ID, eagle4_preset
        self.models_config[EAGLE4_MODEL_ID] = eagle4_preset()
        from config.qwen4_models import QWEN4_PRESETS, qwen4_preset
        self.models_config.update({key: qwen4_preset(key) for key in QWEN4_PRESETS})
        # Restore after all built-in and custom model IDs are registered, before
        # binding memory, menus, and chat. Nothing is loaded on startup.
        self._session_preferences_path = APP_PREFS_FILE
        self._session_preferences = load_session_preferences(
            self._session_preferences_path, self.models_config,
            default_passes=self.settings.best_work_passes,
        )
        self.settings.npu_acceleration = self._session_preferences["npu_acceleration"]
        self.active_tab_id = self._session_preferences["active_model"]
        self.settings.best_work_passes = self._session_preferences["best_work_passes"]

        # Remembered top-bar memory-limit control. First-run default is OFF; once
        # the user changes it, the persisted preference remains authoritative.
        mem_prefs = self._load_memory_limit_preferences()
        self._memory_limit_enabled = bool(mem_prefs.get("enabled", False))
        self._memory_limit_custom = bool(mem_prefs.get("custom", False))
        default_mem_limit = self._default_memory_limit_gb(self.models_config[self.active_tab_id])
        try:
            saved_mem_limit = float(mem_prefs.get("limit_gb", default_mem_limit))
        except Exception:
            saved_mem_limit = default_mem_limit
        self._memory_limit_gb = max(0.5, saved_mem_limit if self._memory_limit_custom else default_mem_limit)

        # LoRA Slider Strength Parameters
        self.softer_lora_str = 1.0   # Target to improve anatomy/detail (default: 1.0)
        self.harder_lora_str = 0.8   # Softer + motion target, rank 32 (cap: 0.8)
        self.custom_lora_str = 0.7   # Mystic XXX / secondary blend (default: 0.7)

        # Core Engines & Tools
        from core.memory_preferences import load_learning_implementation
        try:
            self.settings.learning_implementation = load_learning_implementation(
                self.settings.database_path, getattr(self.settings, "learning_implementation", "legacy"))
        except (ValueError, OSError, sqlite3.Error) as error:
            print(f"Saved learning implementation could not be read: {error}")
        self.engine = ProReasoningEngine(settings=self.settings)
        from core.memory_preferences import load_memory_preference
        # No model is resident yet. The ordinary loader will bind this saved
        # namespace before looking up any learned generation.
        try:
            if getattr(self.settings, "learning_implementation", "legacy") in {"managed", "hybrid"}:
                self.engine.learning_scope = load_memory_preference(
                    self.settings.database_path, implementation=self.settings.learning_implementation)
        except (ValueError, OSError, sqlite3.Error) as error:
            print(f"Saved memory selection could not be read: {error}")
        self.audio_engine = AudioGenerationEngine()
        self.media_engine = MediaGenerationEngine()
        self._bind_model_memory()
        self.multimodal = MediaController(self)

        # State Variables
        self.workspace_dir: Optional[str] = None
        self.tools.set_workspace_dir(None)
        self.total_tokens_used = 0
        self._last_context_snapshot = None  # actual request input/output counts
        self._live_context_snapshot = None
        self._telemetry_request_pending = False
        self.max_context_window = get_auto_context_window_size()
        self.synapses_learned_count = 0.0
        self.synapses_learned_m = 0.0
        self.is_generating = False
        self.is_model_loaded = False
        self._live_tps = 0.0
        self.show_resources = False
        self.show_canvas = False
        self.canvas_preview_mode = False
        self.attached_file_path: Optional[str] = None
        self.cancel_event = threading.Event()
        self.chat_history: Dict[str, List[Dict[str, str]]] = {
            tid: self._open_tab_history(tid) for tid in self.models_config
        }
        self._saved_context_snapshot = self.chat_history[self.active_tab_id].saved_context()

        # Prompt Task Queue
        self.prompt_queue: List[Tuple[str, str, Optional[str], Optional[str]]] = []
        self._model_prompt_queues = {self.active_tab_id: self.prompt_queue}
        self._generation_epoch = 0

        # Thinking & Code Snippet Caches
        self.thinking_cache: Dict[str, str] = {}
        self.thinking_expanded: Dict[str, bool] = {}
        self.thinking_meta: Dict[str, Dict[str, Any]] = {}
        self.code_snippets: Dict[str, str] = {}
        self._generation_visuals: Dict[str, Dict[str, Any]] = {}
        self._think_counter = 0
        self._code_counter = 0
        self.last_metadata: Optional[Dict[str, Any]] = None

        # Thread-Safe Event Queue for Background Worker & Watchdog Callbacks
        self._event_queue: queue.Queue = queue.Queue()
        self._memory_watchdog_epoch = 0

        # The watcher is armed only while a model is loaded and the remembered
        # Memory Limit tick is enabled. It automatically restarts on the next load.
        self.watchdog = SystemMemoryWatchdog(
            check_interval_seconds=3.0,
            max_ram_usage_percent=98.5,
            min_free_ram_gb=0.15,
            max_process_ram_gb=self._memory_limit_gb,
            on_pressure_callback=lambda status: self._event_queue.put(
                ("memory_pressure", (self._memory_watchdog_epoch, status))
            ),
            additional_processes_provider=self._owned_runtime_pids,
        )

        self._init_window()
        self._build_ui()
        self._render_tab_transcript()
        self._update_model_action_buttons()
        self._update_input_lock_state()
        self._start_event_queue_polling()
        self._app_update_ui.start()

    def _bind_model_memory(self, tab_id=None):
        """Bind tools, episodic recall and Sleep to one model and implementation.

        The original shared database remains the preferences/transcript store;
        old unscoped episodes are never silently assigned to a selected model.
        Construct the replacement before rebinding any live reference.
        """
        from memory.model_db import model_episodic_db_path
        tab_id = tab_id or self.active_tab_id
        mode = getattr(self.settings, "learning_implementation", "legacy")
        path = model_episodic_db_path(self.settings.database_path, self.models_config[tab_id],
                                     implementation=mode, tab_id=tab_id)
        if (getattr(getattr(self, "db", None), "db_path", None) == path
                and getattr(getattr(self, "learner", None), "learning_implementation", None) == mode):
            return
        database = EpisodicMemoryDB(db_path=path)
        tools = AgentToolRegistry(db_path=path, workspace_dir=getattr(self, "workspace_dir", None),
                                  owned_processes_provider=self._owned_runtime_pids)
        learner = make_autonomous_learner(engine=self.engine, tools=tools, db=database, settings=self.settings)
        controller = getattr(self, "multimodal", None)
        if controller is not None:
            controller._install_tools(tools)
        self.db, self.tools, self.learner = database, tools, learner

    def _owned_runtime_pids(self):
        engine = getattr(self, "engine", None)
        active = getattr(engine, "active_backend", None)
        attributes = {"controller": "controller_backend", "gguf": "gguf_backend", "bitnet": "bitnet_backend"}
        names = [attributes[active]] if active in attributes else []
        if getattr(self, "_strata_unload_pending", False):
            names.append("controller_backend")
        if getattr(self, "_native_unload_pending", False):
            names.append("gguf_backend")
        pids = set()
        for name in set(names):
            hook = getattr(getattr(engine, name, None), "owned_process_ids", None)
            if callable(hook):
                pids.update(hook())
        for name in ("media_engine", "audio_engine"):
            hook = getattr(getattr(self, name, None), "owned_process_ids", None)
            if callable(hook):
                pids.update(hook())
        from core.bonsai_image_runtime import owned_process_ids as image_processes
        pids.update(image_processes())
        # Eval unloads chat and runs its own model in a retained subprocess.
        # Follow only that owner's live subtree, never all application children.
        evaluation = getattr(self, "_eval_proc", None)
        if evaluation is not None and evaluation.poll() is None:
            try:
                import psutil
            except ImportError:
                return sorted(pids)
            try:
                parent = psutil.Process(evaluation.pid)
                if parent.ppid() != os.getpid():
                    return sorted(pids)
                started = parent.create_time()
                eval_pids = {parent.pid}
                for child in parent.children(recursive=True):
                    try:
                        if child.is_running() and any(
                            ancestor.pid == parent.pid and ancestor.create_time() == started
                            for ancestor in child.parents()
                        ):
                            eval_pids.add(child.pid)
                    except (psutil.Error, OSError):
                        continue  # A child can finish during this snapshot.
                # Reject a replaced/exited owner, including PID reuse during
                # discovery. Process.is_running also checks creation identity.
                if (evaluation is getattr(self, "_eval_proc", None)
                        and evaluation.poll() is None and parent.is_running()):
                    pids.update(eval_pids)
            except (psutil.Error, OSError):
                pass
        return sorted(pids)

    def _update_memory_hud_badge(self):
        """Show the app/owned-worker footprint and host RAM without counting Metal twice."""
        if not hasattr(self, "lbl_vram"):
            return
        try:
            owned_pids = self._owned_runtime_pids()
            mem = (SystemMemoryWatchdog.get_detailed_memory_breakdown(owned_pids=owned_pids)
                   if owned_pids else SystemMemoryWatchdog.get_detailed_memory_breakdown())
            ai_ram = mem.get("total_allocated_gb", 0.0)
            sys_used = mem.get("system_used_gb", 0.0)
            sys_total = mem.get("system_total_gb", 0.0)
            ai_text = f"{ai_ram:.1f} GiB" if mem.get("process_memory_known", True) else "unavailable"
            host_text = (f"{sys_used:.1f}/{sys_total:.0f} GiB" if mem.get("system_memory_known", True)
                         else "unavailable")
            if mem.get("kv_cache_bytes") and mem.get("process_memory_known", True):
                ai_text += f" (KV {mem['kv_cache_bytes'] / 1024**2:.1f} MiB)"
            text = f"💾 AI RAM: {ai_text} | Total RAM: {host_text}"

            self.lbl_vram.configure(text=text)
        except Exception:
            self.lbl_vram.configure(text="💾 AI RAM: unavailable | Total RAM: unavailable")

    def _start_event_queue_polling(self):
        """Safely consumes thread-safe background events inside Tkinter main GUI thread."""
        self._ui_thread_ident = threading.get_ident()
        self._ui_poll_closed = False
        last_hud_update = [0.0]
        def _poll():
            if self._ui_poll_closed:
                return
            try:
                panel = getattr(self, "agent_panel", None)
                if panel and panel.changed.is_set() and time.monotonic() >= panel.next_refresh:
                    panel.next_refresh = time.monotonic() + .08
                    panel.refresh()
                # Bound each drain so a fast model cannot starve user input.
                for _ in range(128):
                    evt, data = self._event_queue.get_nowait()
                    if evt in {"model_load_complete", "ui_callback"}:
                        data()
                    elif evt == "memory_pressure":
                        try:
                            event_epoch, status = data
                        except Exception:
                            event_epoch, status = self._memory_watchdog_epoch, data
                        if (
                            event_epoch == self._memory_watchdog_epoch
                            and self._memory_limit_enabled
                            and getattr(self, "is_model_loaded", False)
                        ):
                            self._on_memory_pressure_emergency(status)
            except queue.Empty:
                pass
            except Exception as error:
                from core.gui_extensions import report_gui_failure
                report_gui_failure(sys.modules[__name__], "Background UI update", error, app=self)

            now = time.monotonic()
            if now - last_hud_update[0] >= .5:
                last_hud_update[0] = now
                if getattr(self, "_model_load_in_progress", False):
                    update = getattr(self, "_model_loading_update", None)
                    message = (getattr(self.engine, "speed_status", {}) or {}).get("message")
                    if callable(update) and message:
                        update(0, message)
                self._update_memory_hud_badge()
                self._maybe_recover_bonsai_worker()

            try:
                if hasattr(self, "root") and self.root.winfo_exists():
                    self._ui_poll_after_id = self.root.after(16, _poll)
            except Exception:
                pass

        def _stop_poll(event):
            if event.widget is self.root:
                self._ui_poll_closed = True
                pending = getattr(self, "_ui_poll_after_id", None)
                if pending is not None:
                    try:
                        self.root.after_cancel(pending)
                    except tk.TclError:
                        pass

        self.root.bind("<Destroy>", _stop_poll, add="+")
        try:
            self._ui_poll_after_id = self.root.after(16, _poll)
        except Exception:
            pass

    def _maybe_recover_bonsai_worker(self):
        """Detect an idle native crash without loading weights on Tk's thread."""
        if (not getattr(self, "is_model_loaded", False) or getattr(self, "is_generating", False)
                or getattr(self, "_model_load_in_progress", False)
                or getattr(self, "_model_unload_in_progress", False)
                or getattr(self, "_bonsai_recovery_owner", None) is not None):
            return
        backend = getattr(self.engine, "gguf_backend", None)
        needed = getattr(backend, "worker_recovery_needed", None)
        if (getattr(self.engine, "active_backend", None) != "gguf" or not callable(needed) or not needed()):
            return
        self._bonsai_recovery_owner = backend
        self.lbl_model_status.configure(text="⏳ Recovering Bonsai worker…", fg=self.C["accent_yellow"])

        def stale():
            return (getattr(self, "_ui_poll_closed", False)
                    or getattr(self.engine, "gguf_backend", None) is not backend
                    or getattr(self, "_model_unload_in_progress", False)
                    or getattr(self, "_model_load_in_progress", False))

        def worker():
            error = None
            recovered = False
            try:
                recovered = backend.recover_dead_worker(stale)
            except Exception as exc:
                error = str(exc)

            def finish():
                if getattr(self, "_bonsai_recovery_owner", None) is not backend:
                    return
                self._bonsai_recovery_owner = None
                if stale():
                    return
                if backend.is_loaded and not backend.worker_recovery_needed():
                    info = self.models_config[self.active_tab_id]
                    self.lbl_model_status.configure(text=f"● Loaded: {info['short_name']}", fg=self.C["accent_green"])
                    return
                if recovered and backend.worker_recovery_needed():
                    # A worker can exit again between its verified startup and
                    # this callback. Keep the existing three-attempt budget.
                    return
                self.is_model_loaded = False
                self._sync_memory_watchdog(force_stop=True)
                self.lbl_model_status.configure(text="⚠ Bonsai worker stopped — Load to retry", fg=self.C["accent_red"])
                self._update_model_action_buttons()
                # Preserve any unsent draft instead of clearing the input box.
                if hasattr(self, "txt_input"):
                    self.txt_input.configure(state="disabled")
                if hasattr(self, "btn_send"):
                    self.btn_send.configure(state="disabled", text="🔒 Unloaded")
                if error:
                    self._append_ai_message(f"⚠️ {error}", studio_status=True)
                self._update_memory_hud_badge()

            self._event_queue.put(("ui_callback", finish))

        threading.Thread(target=worker, name="studio-bonsai-recovery", daemon=True).start()

    # ─────────────────────────────────────────────────────
    #  PERSISTENT MEMORY LIMIT CONTROL
    # ─────────────────────────────────────────────────────
    def _load_memory_limit_preferences(self) -> Dict[str, Any]:
        try:
            with open(APP_PREFS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            prefs = data.get("memory_limit", {}) if isinstance(data, dict) else {}
            return prefs if isinstance(prefs, dict) else {}
        except Exception:
            return {}

    def _save_memory_limit_preferences(self):
        try:
            data: Dict[str, Any] = {}
            if os.path.exists(APP_PREFS_FILE):
                try:
                    with open(APP_PREFS_FILE, "r", encoding="utf-8") as f:
                        loaded = json.load(f)
                    if isinstance(loaded, dict):
                        data.update(loaded)
                except Exception:
                    pass
            data["memory_limit"] = {
                "enabled": bool(self._memory_limit_enabled),
                "limit_gb": round(float(self._memory_limit_gb), 2),
                "custom": bool(self._memory_limit_custom),
            }
            os.makedirs(os.path.dirname(APP_PREFS_FILE), exist_ok=True)
            tmp = APP_PREFS_FILE + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, sort_keys=True)
            os.replace(tmp, APP_PREFS_FILE)
        except Exception:
            pass

    def _estimate_model_size_gb(self, model_info: Optional[Dict[str, Any]] = None) -> float:
        """Best-effort local/model-card size estimate used only for the default limit."""
        info = model_info or self.models_config.get(self.active_tab_id, {})
        path = str(info.get("model_path") or "").strip()
        try:
            if path and os.path.isfile(path):
                return os.path.getsize(path) / (1024 ** 3)
            if path and os.path.isdir(path):
                total = 0
                for root, _dirs, files in os.walk(path):
                    for name in files:
                        if name.endswith((".safetensors", ".gguf", ".bin", ".npz", ".pt")):
                            try:
                                total += os.path.getsize(os.path.join(root, name))
                            except Exception:
                                pass
                if total > 0:
                    return total / (1024 ** 3)
        except Exception:
            pass

        vram_text = str(info.get("vram") or "")
        try:
            if platform.system() != "Darwin" and "elsewhere" in vram_text.lower():
                m = re.search(r"~?([0-9]+(?:\.[0-9]+)?)\s*GB\s*VRAM\s*elsewhere", vram_text, re.I)
                if m:
                    return float(m.group(1))
            m = re.search(r"~?([0-9]+(?:\.[0-9]+)?)\s*GB", vram_text, re.I)
            if m:
                return float(m.group(1))
        except Exception:
            pass
        return 0.0

    def _default_memory_limit_gb(self, model_info: Optional[Dict[str, Any]] = None) -> float:
        info = model_info or self.models_config.get(self.active_tab_id, {})
        if info.get("controller_runtime") == "strata":
            # SSD-backed model size is not resident RAM. Leave OS headroom when
            # deriving an optional default; an explicit user cap stays authoritative.
            import psutil
            total = psutil.virtual_memory().total / (1024 ** 3)
            return round(max(1.0, total - max(5.0, total * 0.15)), 1)
        model_gb = self._estimate_model_size_gb(model_info)
        return round(max(12.5, model_gb * 1.2), 1)

    def _update_memory_limit_widgets(self):
        if hasattr(self, "memory_limit_var"):
            try:
                self.memory_limit_var.set(bool(self._memory_limit_enabled))
            except Exception:
                pass
        if hasattr(self, "memory_limit_value_var"):
            try:
                self.memory_limit_value_var.set(f"{float(self._memory_limit_gb):.1f}")
            except Exception:
                pass
        if hasattr(self, "entry_memory_limit"):
            try:
                self.entry_memory_limit.configure(
                    state="normal" if self._memory_limit_enabled else "disabled"
                )
            except Exception:
                pass

    def _prepare_memory_limit_for_model(self, model_info: Optional[Dict[str, Any]] = None):
        if not self._memory_limit_custom:
            self._memory_limit_gb = self._default_memory_limit_gb(model_info)
            self._update_memory_limit_widgets()
            self._save_memory_limit_preferences()

    def _sync_memory_watchdog(self, model_info: Optional[Dict[str, Any]] = None, *, force_stop: bool = False):
        watchdog = getattr(self, "watchdog", None)
        if watchdog is None:
            return
        if force_stop or not self._memory_limit_enabled or not getattr(self, "is_model_loaded", False):
            self._memory_watchdog_epoch += 1
            try:
                watchdog.stop_monitoring()
            except Exception:
                pass
            return

        self._prepare_memory_limit_for_model(model_info)
        try:
            watchdog.set_memory_limit_gb(self._memory_limit_gb)
            if not getattr(watchdog, "_running", False):
                self._memory_watchdog_epoch += 1
            watchdog.start_monitoring()
        except Exception:
            pass

    def _on_memory_limit_toggle(self):
        try:
            self._memory_limit_enabled = bool(self.memory_limit_var.get())
        except Exception:
            self._memory_limit_enabled = not bool(self._memory_limit_enabled)
        self._update_memory_limit_widgets()
        self._save_memory_limit_preferences()
        self._sync_memory_watchdog(self.models_config.get(self.active_tab_id))

    def _on_memory_limit_entry_commit(self, _event=None):
        raw = ""
        try:
            raw = str(self.memory_limit_value_var.get()).strip().lower().replace("gib", "").replace("gb", "").strip()
            value = float(raw)
            if value < 0.5:
                raise ValueError("memory limit too small")
        except Exception:
            self._update_memory_limit_widgets()
            return "break"

        self._memory_limit_gb = float(value)
        self._memory_limit_custom = True
        self._update_memory_limit_widgets()
        self._save_memory_limit_preferences()
        self._sync_memory_watchdog(self.models_config.get(self.active_tab_id))
        return "break"

    # ─────────────────────────────────────────────────────
    #  PERSISTENT CUSTOM MODEL LOADER & SAVER
    # ─────────────────────────────────────────────────────
    def _load_saved_custom_models(self):
        """Loads user-imported models from disk."""
        if os.path.exists(CUSTOM_MODELS_FILE):
            try:
                with open(CUSTOM_MODELS_FILE, "r", encoding="utf-8") as f:
                    saved = json.load(f)
                if isinstance(saved, dict):
                    for mid, mdata in saved.items():
                        if isinstance(mdata, dict) and mid.startswith("custom_"):
                            # Backward compatibility: fetched-HF entries created before
                            # source_kind existed stored both repo_id + cached model_path
                            # and used the "(HF Custom)" / globe-tag convention.
                            if not mdata.get("source_kind"):
                                name = str(mdata.get("name") or "")
                                tag = str(mdata.get("tag") or "")
                                if (
                                    mdata.get("repo_id")
                                    and mdata.get("model_path")
                                    and (name.endswith("(HF Custom)") or tag.startswith("🌐"))
                                ):
                                    mdata["source_kind"] = "hf_fetch"
                        self.models_config[mid] = mdata
            except Exception:
                pass

    def _save_custom_models(self):
        """Saves user-imported models to disk."""
        os.makedirs(os.path.dirname(CUSTOM_MODELS_FILE), exist_ok=True)
        custom_only = {k: v for k, v in self.models_config.items() if k.startswith("custom_")}
        try:
            with open(CUSTOM_MODELS_FILE, "w", encoding="utf-8") as f:
                json.dump(custom_only, f, indent=2)
        except Exception:
            pass

    # ─────────────────────────────────────────────────────
    #  WINDOW INITIALIZATION
    # ─────────────────────────────────────────────────────
    def _init_window(self):
        self.root.title("Smart AI Studio — Autonomous Local AI")
        
        # Calculate dynamic large starting size to fit all controls comfortably
        try:
            screen_w = self.root.winfo_screenwidth()
            screen_h = self.root.winfo_screenheight()
            # Never make the starting window wider than its screen. The header
            # reflows for compact/Retina-scaled desktops instead of clipping.
            init_w = min(max(760, int(screen_w * 0.90)), max(640, screen_w - 28))
            init_h = min(max(620, int(screen_h * 0.88)), max(500, screen_h - 52))
            x = max(10, (screen_w - init_w) // 2)
            y = max(10, (screen_h - init_h) // 2)
            self.root.geometry(f"{init_w}x{init_h}+{x}+{y}")
        except Exception:
            self.root.geometry("1380x880")

        self.root.minsize(760, 600)
        self.root.configure(bg=self.C["bg_app"])

        icon_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app_icon.png")
        if os.path.exists(icon_path):
            try:
                img = tk.PhotoImage(file=icon_path)
                self.root.iconphoto(True, img)
                self._icon_img = img
            except Exception:
                pass

        # Zoom Management & Keyboard Shortcuts
        self.zoom_scale = 1.0
        self.root.bind("<Command-plus>", lambda e: self._on_zoom_in())
        self.root.bind("<Command-equal>", lambda e: self._on_zoom_in())
        self.root.bind("<Control-plus>", lambda e: self._on_zoom_in())
        self.root.bind("<Control-equal>", lambda e: self._on_zoom_in())
        self.root.bind("<Command-minus>", lambda e: self._on_zoom_out())
        self.root.bind("<Control-minus>", lambda e: self._on_zoom_out())
        self.root.bind("<Command-0>", lambda e: self._on_zoom_reset())
        self.root.bind("<Control-0>", lambda e: self._on_zoom_reset())

        self._configure_ttk_styles()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close_app)

    def _on_zoom_in(self):
        """Increases UI text and element zoom scale."""
        self._apply_zoom(min(1.6, self.zoom_scale + 0.1))

    def _on_zoom_out(self):
        """Decreases UI text and element zoom scale."""
        self._apply_zoom(max(0.75, self.zoom_scale - 0.1))

    def _on_zoom_reset(self):
        """Resets UI zoom scale to 100%."""
        self._apply_zoom(1.0)

    def _apply_zoom(self, new_scale: float):
        """Scales font sizes across chat stream, code blocks, and input fields."""
        self.zoom_scale = round(new_scale, 2)
        pct = int(self.zoom_scale * 100)
        if hasattr(self, "lbl_zoom") and self.lbl_zoom:
            try:
                self.lbl_zoom.configure(text=f"🔍 {pct}%")
            except Exception:
                pass

        scale = self.zoom_scale
        scaled_main = (_FONT_FAMILY, max(10, int(14 * scale)))
        scaled_h1 = (_FONT_FAMILY, max(14, int(18 * scale)), "bold")
        scaled_h2 = (_FONT_FAMILY, max(12, int(16 * scale)), "bold")
        scaled_h3 = (_FONT_FAMILY, max(11, int(14 * scale)), "bold")
        scaled_bold = (_FONT_FAMILY, max(10, int(14 * scale)), "bold")
        scaled_bold_italic = (_FONT_FAMILY, max(10, int(14 * scale)), "bold", "italic")
        scaled_italic = (_FONT_FAMILY, max(10, int(14 * scale)), "italic")
        scaled_small = (_FONT_FAMILY, max(9, int(12 * scale)))
        scaled_tiny = (_FONT_FAMILY, max(8, int(10 * scale)))
        scaled_tiny_bold = (_FONT_FAMILY, max(8, int(10 * scale)), "bold")
        scaled_mono = (_FONT_MONO_FAMILY, max(10, int(13 * scale)))
        scaled_inline_mono = (_FONT_MONO_FAMILY, max(9, int(12 * scale)))
        scaled_input = (_FONT_FAMILY, max(11, int(15 * scale)))

        for stream in self.chat_streams.values():
            try:
                stream.configure(font=_chat_font(scaled_main))
                stream.tag_configure("reply_stats", font=_chat_font(scaled_tiny))
                stream.tag_configure("turn_divider", font=_chat_font(scaled_tiny))
                stream.tag_configure("user_header", font=_chat_font(scaled_h3))
                stream.tag_configure("user_msg", font=_chat_font(scaled_main))
                stream.tag_configure("ai_header", font=_chat_font(scaled_h3))
                stream.tag_configure("ai_msg", font=_chat_font(scaled_main))
                stream.tag_configure("steer_header", font=_chat_font(scaled_h3))
                stream.tag_configure("steer_msg", font=_chat_font(scaled_main))
                stream.tag_configure("queue_header", font=_chat_font(scaled_h3))
                stream.tag_configure("queue_msg", font=_chat_font(scaled_main))
                stream.tag_configure("md_h1", font=_chat_font(scaled_h1))
                stream.tag_configure("md_h2", font=_chat_font(scaled_h2))
                stream.tag_configure("md_h3", font=_chat_font(scaled_h3))
                stream.tag_configure("md_bold", font=_chat_font(scaled_bold))
                stream.tag_configure("md_bold_italic", font=_chat_font(scaled_bold_italic))
                stream.tag_configure("md_italic", font=_chat_font(scaled_italic))
                stream.tag_configure("md_quote", font=_chat_font(scaled_italic))
                stream.tag_configure("md_bullet", font=_chat_font(scaled_main))
                stream.tag_configure("md_inline_code", font=_chat_font(scaled_inline_mono))
                stream.tag_configure("code_block", font=_chat_font(scaled_mono))
                stream.tag_configure("code_hdr", font=_chat_font(scaled_tiny_bold))
                stream.tag_configure("code_action_copy", font=_chat_font(scaled_tiny_bold))
                stream.tag_configure("code_action_canvas", font=_chat_font(scaled_tiny_bold))
                stream.tag_configure("think_dropdown_btn", font=_chat_font(scaled_tiny_bold))
                stream.tag_configure("think_body", font=_chat_font(scaled_small))
                stream.tag_configure("tool_pill", font=_chat_font(scaled_tiny_bold))
                stream.tag_configure("tool_output", font=_chat_font(scaled_small))
                stream.tag_configure("separator", font=_chat_font(scaled_tiny))
            except Exception:
                pass

        if hasattr(self, "txt_input") and self.txt_input:
            try:
                self.txt_input.configure(font=scaled_input)
            except Exception:
                pass

        if hasattr(self, "txt_canvas") and self.txt_canvas:
            try:
                self.txt_canvas.configure(font=scaled_mono)
            except Exception:
                pass

    def _on_show_zoom_menu(self):
        """Displays popup menu with zoom presets and shortcuts."""
        menu = tk.Menu(self.root, tearoff=0, bg=self.C["btn_bg"], fg=self.C["btn_fg"], font=_FONT_SMALL)
        menu.add_command(label="➕ Zoom In (+10%)  [Cmd +]", command=self._on_zoom_in)
        menu.add_command(label="➖ Zoom Out (-10%) [Cmd -]", command=self._on_zoom_out)
        menu.add_separator()
        menu.add_command(label="85% (Compact)", command=lambda: self._apply_zoom(0.85))
        menu.add_command(label="100% (Default) [Cmd 0]", command=lambda: self._apply_zoom(1.0))
        menu.add_command(label="115% (Comfortable)", command=lambda: self._apply_zoom(1.15))
        menu.add_command(label="130% (Large)", command=lambda: self._apply_zoom(1.30))
        menu.add_command(label="150% (Extra Large)", command=lambda: self._apply_zoom(1.50))
        try:
            x = self.btn_zoom.winfo_rootx()
            y = self.btn_zoom.winfo_rooty() + self.btn_zoom.winfo_height()
            menu.tk_popup(x, y)
        finally:
            menu.grab_release()

    def _configure_ttk_styles(self):
        """Configures ttk widget styles (Treeview, Combobox, Scrollbar) according to active light/dark theme."""
        try:
            style = ttk.Style()
            if "clam" in style.theme_names():
                style.theme_use("clam")

            is_dark = (self.current_theme == "dark")
            bg_app = self.C["bg_app"]
            bg_card = self.C["bg_card"]
            fg_main = self.C["text_main"]
            accent_cyan = self.C["accent_cyan"]
            bg_inner = self.C["bg_input_inner"]
            style.configure(".", background=bg_card, foreground=fg_main,
                            fieldbackground=bg_inner, troughcolor=bg_app,
                            bordercolor=self.C["border"], lightcolor=self.C["border"],
                            darkcolor=self.C["border"])

            # Treeview Styling
            style.configure(
                "Treeview",
                background=bg_app,
                foreground=fg_main,
                fieldbackground=bg_app,
                font=_FONT_SMALL,
                rowheight=26,
                borderwidth=0
            )
            style.configure(
                "Treeview.Heading",
                background=bg_card,
                foreground=accent_cyan,
                font=_FONT_TINY_BOLD,
                relief="flat"
            )
            style.map(
                "Treeview",
                background=[("selected", "#333333" if is_dark else "#e0e0e0")],
                foreground=[("selected", fg_main)]
            )
            style.map(
                "Treeview.Heading",
                background=[("active", self.C["bg_card_hover"])],
                foreground=[("active", accent_cyan)]
            )

            # Combobox Styling
            style.configure(
                "TCombobox",
                background=bg_card,
                foreground=fg_main,
                fieldbackground=bg_inner,
                selectbackground="#333333" if is_dark else "#e0e0e0",
                selectforeground=fg_main,
                arrowcolor=accent_cyan,
                font=_FONT_SMALL
            )
            style.map(
                "TCombobox",
                fieldbackground=[("readonly", bg_inner), ("disabled", bg_inner)],
                selectbackground=[("readonly", "#333333" if is_dark else "#e0e0e0")],
                selectforeground=[("readonly", fg_main)],
                foreground=[("readonly", fg_main), ("disabled", self.C["text_placeholder"])],
            )
            for name in ("TFrame", "TLabel", "TCheckbutton", "TRadiobutton", "TLabelframe", "TLabelframe.Label"):
                style.configure(name, background=bg_card, foreground=fg_main)
            for name in ("Horizontal.TScrollbar", "Vertical.TScrollbar"):
                style.configure(name, background=bg_card, troughcolor=bg_app,
                                arrowcolor=fg_main, bordercolor=self.C["border"])
            style.configure("TEntry", foreground=fg_main, fieldbackground=bg_inner,
                            insertcolor=fg_main)
            style.configure("TSpinbox", foreground=fg_main, fieldbackground=bg_inner,
                            insertcolor=fg_main, arrowcolor=fg_main)
            style.configure("TPanedwindow", background=self.C["border"])
            for name in ("TCheckbutton", "TRadiobutton"):
                style.map(name, background=[("active", self.C["bg_card_hover"])],
                          foreground=[("disabled", self.C["text_placeholder"]), ("active", fg_main)])
            style.configure("TButton", background=self.C["btn_bg"], foreground=self.C["btn_fg"])
            style.map("TButton", background=[("active", self.C["btn_hover"])],
                      foreground=[("active", self.C["btn_fg"])])
        except Exception as error:
            from core.gui_extensions import report_gui_failure
            report_gui_failure(sys.modules[__name__], "Widget theme", error)

    def _on_toggle_theme(self):
        """Toggles between Dark Mode and Light Mode with instant high-contrast visual refresh."""
        self.current_theme = "light" if self.current_theme == "dark" else "dark"
        self._apply_theme_colors()

    def _apply_theme_colors(self):
        """Applies current light/dark theme colors dynamically across all UI widgets and ttk styles."""
        previous = dict(self.C)
        # Dialog callbacks retain this palette. Keep its identity when changing
        # themes, otherwise later updates repaint old dark colors into light UI.
        self.C.clear()
        self.C.update(_THEMES[self.current_theme])
        _COLORS.clear()
        _COLORS.update(self.C)

        from core.gui_theme import apply_widget_palette
        roles = {self.root: {"background": "bg_app"}}
        for name, role in {
            "main_container": "bg_app", "hud_bar": "bg_hud",
            "workspace_box": "bg_hud", "memory_limit_box": "bg_hud",
            "chat_stream": "bg_chat", "input_container": "bg_input",
            "input_card": "bg_input_inner", "txt_input": "bg_input_inner",
            "entry_memory_limit": "bg_input_inner", "ent_generation_cap": "bg_input_inner",
            "content_paned": "border", "canvas_panel": "canvas_bg",
            "txt_canvas": "code_bg",
        }.items():
            widget = getattr(self, name, None)
            if widget is not None:
                roles[widget] = {"background": role}
        apply_widget_palette(self.root, previous, self.C, roles)
        for info in self.models_config.values():
            accent = info.get("accent")
            for name in ("accent_cyan", "accent_green", "accent_purple", "accent_orange", "accent_yellow", "accent_red"):
                if accent == previous[name]:
                    info["accent"] = self.C[name]
                    break

        is_dark = (self.current_theme == "dark")
        fg_main = self.C["text_main"]
        bg_app = self.C["bg_app"]
        bg_hud = self.C["bg_hud"]
        btn_bg = self.C["btn_bg"]
        btn_fg = self.C["btn_fg"]
        btn_hover = self.C["btn_hover"]
        btn_p_bg = self.C["btn_primary_bg"]
        btn_p_fg = self.C["btn_primary_fg"]
        btn_p_hover = self.C["btn_primary_hover"]
        badge_bg = self.C["badge_bg"]
        badge_fg = self.C["badge_fg"]
        bg_input = self.C["bg_input"]
        bg_inner = self.C["bg_input_inner"]

        self.root.configure(bg=bg_app)
        if hasattr(self, "main_container"):
            self.main_container.configure(bg=bg_app)
        if hasattr(self, "hud_bar"):
            self.hud_bar.configure(bg=bg_hud)

        # Reconfigure Top Bar buttons
        top_buttons = [
            "btn_model_menu", "btn_import_model", "lbl_workspace", "btn_remove_folder",
            "btn_download_model", "btn_reset_reinstall", "btn_export_chat", "btn_branch_vis",
            "btn_memory_exp", "btn_sleep_panel", "btn_dsl_play", "btn_toggle_canvas",
            "btn_load_unload", "btn_toggle_resources", "btn_theme_toggle"
        ]
        for btn_name in top_buttons:
            if hasattr(self, btn_name):
                btn = getattr(self, btn_name)
                try:
                    btn.configure(
                        bg=btn_bg, fg=btn_fg,
                        highlightbackground=btn_bg,
                        activebackground=btn_hover, activeforeground=btn_fg
                    )
                except Exception:
                    pass

        # Reconfigure Badges
        badges = ["lbl_model_speed_params", "lbl_params", "lbl_synapses", "lbl_context", "lbl_vram", "lbl_tps"]
        for badge_name in badges:
            if hasattr(self, badge_name):
                b = getattr(self, badge_name)
                try:
                    b.configure(bg=badge_bg, fg=badge_fg, highlightbackground=badge_bg)
                except Exception:
                    pass

        if hasattr(self, "lbl_model_status"):
            self.lbl_model_status.configure(bg=bg_hud, fg=btn_fg)

        # Chat stream
        if hasattr(self, "chat_stream"):
            self.chat_stream.configure(bg=self.C["bg_chat"], fg=fg_main, insertbackground=fg_main)
            self._configure_stream_tags(self.chat_stream)

        # Input container & buttons
        if hasattr(self, "input_container"):
            self.input_container.configure(bg=bg_input)
        if hasattr(self, "input_card"):
            self.input_card.configure(bg=bg_inner, highlightbackground=self.C["border"])
        if hasattr(self, "txt_input"):
            self.txt_input.configure(
                bg=bg_inner,
                fg=fg_main if not getattr(self, "_placeholder_active", False) else self.C.get("text_placeholder", "#71717a"),
                insertbackground=fg_main
            )
        if hasattr(self, "btn_send"):
            self.btn_send.configure(
                bg=self.C["accent_red"] if self.is_generating else btn_p_bg,
                fg="#ffffff" if self.is_generating else btn_p_fg,
                highlightbackground=btn_p_bg,
                activebackground="#dc2626" if self.is_generating else btn_p_hover,
                activeforeground="#ffffff" if self.is_generating else btn_p_fg,
            )

        bottom_buttons = ["btn_attach", "btn_steer", "btn_live_steer", "btn_stop", "btn_reset_chat", "btn_export_chat"]
        for btn_name in bottom_buttons:
            if hasattr(self, btn_name):
                btn = getattr(self, btn_name)
                try:
                    btn.configure(
                        bg=btn_bg, fg=btn_fg,
                        highlightbackground=btn_bg,
                        activebackground=btn_hover, activeforeground=btn_fg
                    )
                except Exception:
                    pass

        if hasattr(self, "btn_theme_toggle"):
            self.btn_theme_toggle.configure(text="☀️ Light" if is_dark else "🌙 Dark")

        # Canvas panel
        if hasattr(self, "canvas_panel"):
            self.canvas_panel.configure(bg=self.C["canvas_bg"])
        if hasattr(self, "txt_canvas"):
            self.txt_canvas.configure(
                bg=self.C["code_bg"],
                fg=self.C["code_fg"],
                insertbackground=self.C["code_fg"]
            )

        self._configure_ttk_styles()

        # Theme changes must preserve loading/tuning locks while updating the
        # current Send/Queue/Steer/Stop colors for this model's actual state.
        if hasattr(self, "btn_send"):
            state = self.btn_send.cget("state")
            self._update_send_button_state()
            self.btn_send.configure(state=state)

    def _on_close_app(self):
        """Cleanly halts all background threads, unloads models from VRAM, and terminates."""
        try:
            if hasattr(self, "watchdog") and self.watchdog:
                self.watchdog.stop_monitoring()
            self._closing_during_learning = True  # stop queued prompts during shutdown
            if hasattr(self, "cancel_event"):
                self.cancel_event.set()
            worker = getattr(self, "_generation_worker", None)
            if worker is not None and worker.is_alive():
                # Allow the worker to commit its interrupted reply before destroying Tk.
                self.root.after(100, self._on_close_app)
                return
            if getattr(self, "agent_runtime", None) and self.agent_runtime.busy:
                self.agent_runtime.stop()
                self.root.after(100, self._on_close_app)
                return
            setup_cancel = getattr(self, "_model_load_cancel_event", None)
            if setup_cancel is not None:
                setup_cancel.set()
            service = getattr(getattr(self, "engine", None), "awake_consolidator", None)
            if getattr(service, "is_consolidating", False) or getattr(self, "_sleep_consolidating", False):
                self._closing_during_learning = True
                self.root.after(100, self._on_close_app)
                return
            for event in getattr(self, "_hf_download_events", {}).values():
                event.set()
            if hasattr(self, "engine") and self.engine:
                from core.native_restart_cache import save as save_restart_prefix
                backend = getattr(self.engine, "gguf_backend", None)
                archive = getattr(self, "chat_history", {}).get(getattr(self, "active_tab_id", None))
                if getattr(self, "is_model_loaded", False) and backend is not None and archive is not None:
                    save_restart_prefix(backend, archive)
                self.engine.unload_model()
        except Exception:
            pass
        try:
            self.root.destroy()
        except Exception:
            pass
        import sys
        sys.exit(0)

    # ─────────────────────────────────────────────────────
    #  MASTER UI STRUCTURE
    # ─────────────────────────────────────────────────────
    def _build_ui(self):
        from core.gui_agents import AgentPanel
        self.agent_panel = AgentPanel(self, sys.modules[__name__])
        self.agent_runtime = self.agent_panel.runtime
        self.main_container = tk.Frame(self.root, bg=self.C["bg_app"])
        self.main_container.pack(fill="both", expand=True)

        # 1. TOP HEADER BAR (Clean Spacing)
        self._build_single_top_bar()

        # 2. SLIDE-OUT RESOURCE VIEWER (Hidden by default)
        self._build_resource_viewer()
        self.chat_workspace = self.agent_panel.mount()

        # 3. BOTTOM INPUT AREA (Packed on bottom FIRST so it is ALWAYS 100% visible!)
        self._build_bottom_input_area()

        # 4. ATTACHMENT BAR (Positioned above input area, hidden when no file)
        self._build_attachment_bar()

        # 5. QUEUE BAR (Positioned above input area, hidden when empty)
        self._build_queue_bar()

        # 6. CENTER WORKSPACE (Single Chat Feed + Optional Side-by-Side AI Canvas)
        self.content_paned = tk.PanedWindow(
            self.chat_workspace, orient="horizontal", bg=self.C["border"],
            sashwidth=4, bd=0
        )
        self.content_paned.pack(fill="both", expand=True, padx=16, pady=(4, 6))

        # Single Unified Chat Feed
        self._build_single_chat_feed()

        # Side-by-Side AI Canvas (Opens when code generated or toggled)
        self._build_ai_canvas_panel()

        from core.gui_extensions import show_gui_failures
        show_gui_failures(self, sys.modules[__name__])

    # ─────────────────────────────────────────────────────
    #  1. SINGLE SLEEK TOP HEADER ROW (WELL-ORGANIZED BUTTONS)
    # ─────────────────────────────────────────────────────
    def _build_single_top_bar(self):
        self.hud_bar = tk.Frame(self.main_container, bg=self.C["bg_hud"])
        self.hud_bar.pack(fill="x", side="top", padx=10, pady=(6, 4))

        # Alias for backward test compatibility
        self.tab_bar = self.hud_bar

        # Left Section: Brand + Speed/Param Badge + Model Selector Dropdown + Workspace Folder
        left_box = tk.Frame(self.hud_bar, bg=self.C["bg_hud"])
        left_box.pack(side="left", padx=4, pady=2)

        from core.app_update_ui import AppUpdateUI
        self._app_update_ui = AppUpdateUI(self)
        self._app_update_ui.create_button(left_box, font=_FONT_TINY_BOLD)

        tk.Label(
            left_box, text="✦ Smart AI", font=_FONT_TITLE,
            bg=self.C["bg_hud"], fg=self.C["accent_cyan"]
        ).pack(side="left", padx=(0, 8))

        curr_info = self.models_config[self.active_tab_id]
        # Estimated Speed & Base Params Badge right before model selector
        self.lbl_model_speed_params = self._make_badge(
            left_box, f"{curr_info.get('est_speed', '⚡ ~28 t/s')} • {curr_info.get('base_params', '27.4B')}"
        )

        # Model Selector Dropdown
        self.model_var = tk.StringVar(value=self.models_config[self.active_tab_id]["short_name"])
        self.btn_model_menu = tk.Menubutton(
            left_box, textvariable=self.model_var, font=_FONT_TAB,
            bg=self.C["btn_bg"], fg=self.C["btn_fg"],
            highlightbackground=self.C["btn_bg"],
            activebackground=self.C["btn_hover"], activeforeground=self.C["btn_fg"],
            relief="flat", bd=0, padx=10, pady=4, cursor="hand2",
            highlightthickness=0
        )
        self.btn_model_menu.pack(side="left", padx=(4, 6))
        self._refresh_model_menu()

        # Tab button aliases for test suite
        self.tab_buttons: Dict[str, tk.Button] = {}
        for tid in self.models_config.keys():
            self.tab_buttons[tid] = self.btn_model_menu

        # ➕ Import Custom Model is inside the model dropdown menu, keeping attribute for test compatibility
        self.btn_import_model = SolidButton(
            left_box, text="➕ Import Model",
            command=self._on_import_custom_model_dialog
        )

        # Workspace folder container with Add / Remove
        self.workspace_box = tk.Frame(left_box, bg=self.C["bg_hud"])
        self.workspace_box.pack(side="left", padx=(0, 4))

        disp_folder = f"📁 {os.path.basename(self.workspace_dir)}" if self.workspace_dir else "📁 + Add Folder"
        self.lbl_workspace = tk.Label(
            self.workspace_box, text=disp_folder, font=_FONT_TINY_BOLD,
            bg=self.C["btn_bg"], fg=self.C["btn_fg"], padx=8, pady=3,
            relief="flat", bd=0, cursor="hand2"
        )
        self.lbl_workspace.pack(side="left")
        self.lbl_workspace.bind("<Button-1>", lambda e: self._on_select_workspace_folder())

        self.btn_remove_folder = tk.Label(
            self.workspace_box, text="✖", font=_FONT_TINY_BOLD,
            bg=self.C["btn_bg"], fg=self.C["accent_red"], padx=5, pady=3,
            relief="flat", bd=0, cursor="hand2"
        )
        if self.workspace_dir:
            self.btn_remove_folder.pack(side="left", padx=(2, 0))
        self.btn_remove_folder.bind("<Button-1>", lambda e: self._on_remove_workspace_folder())
        self.agent_panel.toolbar(left_box)

        # Right Section: Status Chips + Action Buttons
        right_box = tk.Frame(self.hud_bar, bg=self.C["bg_hud"])
        right_box.pack(side="right", padx=4, pady=2)

        raw_params = curr_info.get("raw_params")
        total_p = (raw_params or 0) + self.synapses_learned_count
        param_str = format_parameter_count(total_p) if raw_params else "—"
        self.lbl_params = self._make_badge(right_box, f"🧠 {param_str} Total Params")

        syn_str = format_added_synapses(self.synapses_learned_count)
        self.lbl_synapses = self._make_badge(right_box, f"📈 {syn_str}")

        ctx_pct = (self.total_tokens_used / self.max_context_window) * 100 if self.total_tokens_used > 0 else 0
        self.lbl_context = self._make_badge(
            right_box, f"📊 Context: {self.total_tokens_used:,} / {self.max_context_window:,} ({ctx_pct:.0f}%)"
        )
        self.lbl_vram = self._make_badge(right_box, "💾 App: 0.0G | Model: Off | Sys: 0.0/16G")
        self.lbl_vram.configure(cursor="hand2")
        self.lbl_vram.bind("<Button-1>", lambda e: self._on_show_memory_telemetry_dialog())
        self.lbl_tps = self._make_badge(right_box, "⚡ — tok/s")

        # Always-visible memory-limit control. The value remains visible while disabled;
        # ticking it arms the watcher on the next/current successful model load.
        self.memory_limit_box = tk.Frame(right_box, bg=self.C["bg_hud"])
        self.memory_limit_box.pack(side="left", padx=(4, 2))
        self.memory_limit_var = tk.BooleanVar(value=bool(self._memory_limit_enabled))
        self.chk_memory_limit = tk.Checkbutton(
            self.memory_limit_box,
            text="Mem Limit",
            variable=self.memory_limit_var,
            command=self._on_memory_limit_toggle,
            font=_FONT_TINY_BOLD,
            bg=self.C["bg_hud"],
            fg=self.C["btn_fg"],
            activebackground=self.C["bg_hud"],
            activeforeground=self.C["btn_fg"],
            selectcolor=self.C["btn_bg"],
            highlightthickness=0,
            bd=0,
        )
        self.chk_memory_limit.pack(side="left")
        self.memory_limit_value_var = tk.StringVar(value=f"{float(self._memory_limit_gb):.1f}")
        self.entry_memory_limit = tk.Entry(
            self.memory_limit_box,
            textvariable=self.memory_limit_value_var,
            width=5,
            justify="right",
            font=_FONT_TINY_BOLD,
            bg=self.C["bg_input_inner"],
            fg=self.C["btn_fg"],
            disabledbackground=self.C["bg_input_inner"],
            disabledforeground=self.C["btn_fg"],
            insertbackground=self.C["btn_fg"],
            relief="flat",
            bd=0,
        )
        self.entry_memory_limit.pack(side="left", padx=(2, 1), ipady=2)
        self.entry_memory_limit.bind("<Return>", self._on_memory_limit_entry_commit)
        self.entry_memory_limit.bind("<FocusOut>", self._on_memory_limit_entry_commit)
        tk.Label(
            self.memory_limit_box,
            text="GiB",
            font=_FONT_TINY_BOLD,
            bg=self.C["bg_hud"],
            fg=self.C["btn_fg"],
        ).pack(side="left", padx=(0, 2))
        self._update_memory_limit_widgets()

        # Load / Unload Model Button
        # Primary Load / Install / Unload Model Button
        self.btn_load_unload = tk.Button(
            right_box, text="⚡ Load", font=_FONT_TINY_BOLD,
            bg=self.C["btn_bg"], fg=self.C["btn_fg"],
            highlightbackground=self.C["btn_bg"],
            activebackground=self.C["btn_hover"], activeforeground=self.C["btn_fg"],
            relief="flat", bd=0, padx=8, pady=4, cursor="hand2",
            highlightthickness=0,
            command=self._on_toggle_load_unload
        )
        self.btn_load_unload.pack(side="left", padx=2)

        from core.local_api_ui import LocalAPIUI
        self._local_api_ui = LocalAPIUI(self)
        self._local_api_ui.create_button(right_box, font=_FONT_TINY_BOLD)

        # Reset is available only for an installed model; Install has one button.
        self.btn_reset_reinstall = tk.Button(
            right_box, text="🔄 Reset", font=_FONT_TINY_BOLD,
            bg=self.C["btn_bg"], fg=self.C["btn_fg"],
            highlightbackground=self.C["btn_bg"],
            activebackground=self.C["btn_hover"], activeforeground=self.C["btn_fg"],
            relief="flat", bd=0, padx=8, pady=4, cursor="hand2",
            highlightthickness=0,
            command=self._on_reset_and_reinstall_single_confirm
        )
        self.btn_reset_reinstall.pack(side="left", padx=2)
        self.btn_download_model = self.btn_load_unload
        self.btn_download_reset = self.btn_reset_reinstall

        # Export Chat to Markdown
        self.btn_export_chat = tk.Button(
            right_box, text="💾 Export", font=_FONT_TINY_BOLD,
            bg=self.C["btn_bg"], fg=self.C["btn_fg"],
            highlightbackground=self.C["btn_bg"],
            activebackground=self.C["btn_hover"], activeforeground=self.C["btn_fg"],
            relief="flat", bd=0, padx=8, pady=4, cursor="hand2",
            highlightthickness=0,
            command=self._on_export_chat_button
        )
        self.btn_export_chat.pack(side="left", padx=2)

        # Branches Visualizer Button
        self.btn_branch_vis = tk.Button(
            right_box, text="🌿 Branches", font=_FONT_TINY_BOLD,
            bg=self.C["btn_bg"], fg=self.C["btn_fg"],
            highlightbackground=self.C["btn_bg"],
            activebackground=self.C["btn_hover"], activeforeground=self.C["btn_fg"],
            relief="flat", bd=0, padx=8, pady=4, cursor="hand2",
            highlightthickness=0,
            command=self._on_open_branch_visualizer
        )
        self.btn_branch_vis.pack(side="left", padx=2)

        # Single user control; the original entropy router chooses N=1/8/16.
        self.pro_branches_var = tk.BooleanVar(value=self._session_preferences["pro_branches"])
        self.chk_pro_branches = tk.Checkbutton(
            right_box, text="Pro branches", variable=self.pro_branches_var,
            command=lambda: remember_session_preferences(self, pro_branches=bool(self.pro_branches_var.get())),
            font=_FONT_TINY_BOLD, bg=self.C["bg_hud"], fg=self.C["btn_fg"],
            activebackground=self.C["bg_hud"], activeforeground=self.C["btn_fg"],
            selectcolor=self.C["btn_bg"], highlightthickness=0, bd=0,
        )
        self.chk_pro_branches.pack(side="left", padx=(4, 2))
        self.npu_acceleration_var = tk.BooleanVar(value=self.settings.npu_acceleration)



        # Memory Explorer Button
        self.btn_memory_exp = tk.Button(
            right_box, text="💾 Memory DB", font=_FONT_TINY_BOLD,
            bg=self.C["btn_bg"], fg=self.C["btn_fg"],
            highlightbackground=self.C["btn_bg"],
            activebackground=self.C["btn_hover"], activeforeground=self.C["btn_fg"],
            relief="flat", bd=0, padx=8, pady=4, cursor="hand2",
            highlightthickness=0,
            command=self._on_open_memory_explorer
        )
        self.btn_memory_exp.pack(side="left", padx=2)

        # Sleep Consolidation Button
        self.btn_sleep_panel = tk.Button(
            right_box, text="💤 Sleep EWC", font=_FONT_TINY_BOLD,
            bg=self.C["btn_bg"], fg=self.C["btn_fg"],
            highlightbackground=self.C["btn_bg"],
            activebackground=self.C["btn_hover"], activeforeground=self.C["btn_fg"],
            relief="flat", bd=0, padx=8, pady=4, cursor="hand2",
            highlightthickness=0,
            command=self._on_open_sleep_consolidation_panel
        )
        self.btn_sleep_panel.pack(side="left", padx=2)

        # DSL & Sandbox Button
        self.btn_dsl_play = tk.Button(
            right_box, text="🧪 DSL", font=_FONT_TINY_BOLD,
            bg=self.C["btn_bg"], fg=self.C["btn_fg"],
            highlightbackground=self.C["btn_bg"],
            activebackground=self.C["btn_hover"], activeforeground=self.C["btn_fg"],
            relief="flat", bd=0, padx=8, pady=4, cursor="hand2",
            highlightthickness=0,
            command=self._on_open_dsl_playground
        )
        self.btn_dsl_play.pack(side="left", padx=2)

        # Canvas Toggle Button
        self.btn_toggle_canvas = tk.Button(
            right_box, text="🎨 Canvas ▾", font=_FONT_TINY_BOLD,
            bg=self.C["btn_bg"], fg=self.C["btn_fg"],
            highlightbackground=self.C["btn_bg"],
            activebackground=self.C["btn_hover"], activeforeground=self.C["btn_fg"],
            relief="flat", bd=0, padx=8, pady=4, cursor="hand2",
            highlightthickness=0,
            command=self._on_toggle_canvas_viewer
        )
        self.btn_toggle_canvas.pack(side="left", padx=2)

        # Resources toggle
        self.btn_toggle_resources = tk.Button(
            right_box, text="⚙", font=_FONT_TINY_BOLD,
            bg=self.C["btn_bg"], fg=self.C["btn_fg"],
            highlightbackground=self.C["btn_bg"],
            activebackground=self.C["btn_hover"], activeforeground=self.C["btn_fg"],
            relief="flat", bd=0, padx=6, pady=4, cursor="hand2",
            highlightthickness=0,
            command=self._on_toggle_resource_viewer
        )
        self.btn_toggle_resources.pack(side="left", padx=2)

        # Zoom Controls Button (🔍 100%)
        self.btn_zoom = tk.Button(
            right_box, text="🔍 100%", font=_FONT_TINY_BOLD,
            bg=self.C["btn_bg"], fg=self.C["btn_fg"],
            highlightbackground=self.C["btn_bg"],
            activebackground=self.C["btn_hover"], activeforeground=self.C["btn_fg"],
            relief="flat", bd=0, padx=6, pady=4, cursor="hand2",
            highlightthickness=0,
            command=self._on_show_zoom_menu
        )
        self.btn_zoom.pack(side="left", padx=2)
        self.lbl_zoom = self.btn_zoom

        # Theme Toggle (☀️ Light / 🌙 Dark)
        is_dark = (self.current_theme == "dark")
        self.btn_theme_toggle = tk.Button(
            right_box, text="☀️ Light" if is_dark else "🌙 Dark", font=_FONT_TINY_BOLD,
            bg=self.C["btn_bg"], fg=self.C["btn_fg"],
            highlightbackground=self.C["btn_bg"],
            activebackground=self.C["btn_hover"], activeforeground=self.C["btn_fg"],
            relief="flat", bd=0, padx=8, pady=4, cursor="hand2",
            highlightthickness=0,
            command=self._on_toggle_theme
        )
        self.btn_theme_toggle.pack(side="left", padx=2)

        # Status Label
        cached = self._model_is_cached(curr_info)
        status_txt = f"⚡ Ready ({curr_info['short_name']})" if cached else f"○ Not Downloaded ({curr_info['short_name']})"
        self.lbl_model_status = tk.Label(
            right_box, text=status_txt, font=_FONT_TINY_BOLD,
            bg=self.C["bg_hud"], fg=self.C["btn_fg"], padx=4
        )
        self.lbl_model_status.pack(side="left")
        from core.responsive_toolbar import install_responsive_toolbar
        install_responsive_toolbar(self, left_box, right_box)

    def _refresh_model_menu(self):
        """Rebuild the model dropdown with built-ins, custom models, and HF-fetch removal actions."""
        menu = tk.Menu(
            self.btn_model_menu,
            tearoff=0,
            bg=self.C["btn_bg"],
            fg=self.C["btn_fg"],
            font=_FONT_SMALL,
        )
        for tid, info in self.models_config.items():
            menu.add_command(
                label=f"{info['tag']}  ({info['base_params']})",
                command=lambda t=tid: self._on_switch_model_tab(t),
            )
            if tid.startswith("custom_") and (info.get("source_kind") == "hf_fetch" or info.get("source_origin") == "hf_fetch"):
                menu.add_command(
                    label=f"   ➖ Remove {info.get('short_name', 'fetched model')}",
                    command=lambda t=tid: self._remove_hf_fetched_model(t),
                )

        menu.add_separator()
        menu.add_command(
            label="➕ Import Custom Model...",
            command=self._on_import_custom_model_dialog
        )
        menu.add_command(
            label="⬇️ Fetch Hugging Face Custom...",
            command=self._on_fetch_custom_hf_model_dialog
        )
        menu.add_separator()
        menu.add_command(label="Media tool defaults...", command=self._open_media_defaults_dialog)
        self.btn_model_menu["menu"] = menu

    def _open_media_defaults_dialog(self):
        """Choose installed generator IDs independently of the active chat model."""
        options = self.multimodal.installed_models()
        saved = self._session_preferences.get("media_defaults", {})
        modal = tk.Toplevel(self.root)
        modal.title("Default media models")
        modal.transient(self.root)
        frame = ttk.Frame(modal, padding=12)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="When AI media calls omit model_id, use your selected installed generator.", wraplength=520).pack(anchor="w", pady=(0, 10))
        fields = {}
        auto = "Automatic — first installed compatible model"
        for kind in ("image", "video", "audio"):
            ttk.Label(frame, text=kind.title()).pack(anchor="w")
            choices = {auto: None}
            choices.update({f"{info.get('short_name') or info.get('name') or mid} ({mid})": mid
                            for mid, info in options if info.get("model_type") == kind})
            if len(choices) == 1:
                ttk.Label(frame, text="No installed compatible models").pack(anchor="w", pady=(0, 8))
                fields[kind] = (None, choices)
                continue
            value = next((label for label, mid in choices.items() if mid == saved.get(kind)), auto)
            var = tk.StringVar(modal, value=value)
            ttk.Combobox(frame, textvariable=var, values=list(choices), state="readonly", width=65).pack(fill="x", pady=(0, 8))
            fields[kind] = (var, choices)
        def save():
            selected = {kind: choices[var.get()] for kind, (var, choices) in fields.items()
                        if var is not None and choices.get(var.get()) is not None}
            remember_session_preferences(self, media_defaults=selected)
            modal.destroy()
        ttk.Button(frame, text="Save defaults", command=save).pack(anchor="e", pady=(6, 0))

    def _remove_hf_fetched_model(self, model_id: str):
        """Delete one model added via the Hugging Face Fetch flow, including its local cache."""
        learning = getattr(getattr(self, "engine", None), "awake_consolidator", None)
        if getattr(self, "_sleep_consolidating", False) or getattr(learning, "is_consolidating", False):
            return
        if getattr(getattr(self, "multimodal", None), "busy", False):
            self._append_ai_message("A media tool is using this model session. Finish or cancel it before switching or unloading.", studio_status=True)
            return
        info = self.models_config.get(model_id)
        if (not info or not model_id.startswith("custom_")
                or (info.get("source_kind") != "hf_fetch" and info.get("source_origin") != "hf_fetch")):
            return
        if getattr(self, "_model_load_in_progress", False) or model_id in getattr(self, "_hf_download_in_progress", set()):
            self._append_ai_message("Finish or cancel model setup before removing its downloaded files.", studio_status=True)
            return

        short_name = str(info.get("short_name") or info.get("name") or "Hugging Face model")
        repo_id = str(info.get("source_repo_id") or info.get("repo_id") or "").strip()

        confirm = messagebox.askyesno(
            "Remove Hugging Face Model",
            f"Remove {short_name}?\n\n"
            "This removes its selector entry and deletes its Hugging Face cache if no other saved model uses it.",
        )
        if not confirm:
            return

        was_active = (self.active_tab_id == model_id)

        def _finish_removal():
            cache_note = ""
            if repo_id:
                repo_still_used = any(
                    mid != model_id and str(other.get("source_repo_id") or other.get("repo_id") or "").strip() == repo_id
                    for mid, other in self.models_config.items() if isinstance(other, dict)
                )
                if repo_still_used:
                    cache_note = " Its shared Hugging Face cache was kept for the other saved model."
                else:
                    try:
                        removed = purge_local_model_cache(repo_id)
                        cache_note = (" Its Hugging Face cache was removed." if removed
                                      else " No Hugging Face cache was removed.")
                    except Exception as error:
                        cache_note = f" The cache could not be removed: {error}"
            self.models_config.pop(model_id, None)
            archive = self.chat_history.pop(model_id, None)
            if archive is not None:
                archive.clear()
            self.tab_buttons.pop(model_id, None)
            self.thinking_cache.pop(model_id, None)
            self.thinking_expanded.pop(model_id, None)
            self.thinking_meta.pop(model_id, None)
            self._save_custom_models()
            self._refresh_model_menu()
            if was_active or self.active_tab_id not in self.models_config:
                fallback_id = "model_1" if "model_1" in self.models_config else next(iter(self.models_config), None)
                if fallback_id:
                    self._on_switch_model_tab(fallback_id)
            self._append_ai_message(f"➖ **Removed model entry**: `{short_name}`.{cache_note}", studio_status=True)

        if was_active:
            if self._unload_strata_async(on_complete=_finish_removal):
                return
            try:
                result = self.engine.unload_model()
                if isinstance(result, dict) and result.get("status") not in {None, "unloaded"}:
                    raise RuntimeError(result.get("error") or "Model unload did not complete.")
                self.audio_engine.unload_model()
                self.media_engine.unload_model()
            except Exception as error:
                self._append_ai_message(f"Model files were kept because unload failed: {error}", studio_status=True)
                return
            self.is_model_loaded = False
            self._sync_memory_watchdog(force_stop=True)
        _finish_removal()


    def _on_fetch_custom_hf_model_dialog(self):
        """Fetch an arbitrary Hugging Face model, register it as a custom model, and select it."""
        modal = tk.Toplevel(self.root)
        modal.title("Fetch Hugging Face Custom Model")
        fit_window_to_screen(modal, 640, 430, min_width=640, min_height=375)
        modal.configure(bg=self.C["bg_hud"])
        modal.transient(self.root)
        modal.grab_set()

        body = tk.Frame(modal, bg=self.C["bg_hud"], padx=20, pady=16)
        body.pack(fill="both", expand=True)

        tk.Label(
            body, text="⬇️ Fetch Hugging Face Custom", font=_FONT_H2,
            bg=self.C["bg_hud"], fg=self.C["accent_cyan"]
        ).pack(anchor="w")
        tk.Label(
            body,
            text="Fetch your chosen model. Automatic placement uses a compatible runtime and keeps its quantization.",
            wraplength=590,
            font=_FONT_SMALL, bg=self.C["bg_hud"], fg=self.C["text_muted"]
        ).pack(anchor="w", pady=(3, 10))

        ent_repo = tk.Entry(
            body, font=_FONT_MAIN, bg=self.C["bg_input_inner"], fg=self.C["text_main"],
            insertbackground=self.C["text_main"], bd=0, highlightbackground=self.C["border"], highlightthickness=1
        )
        ent_repo.pack(fill="x", ipady=5)
        ent_repo.focus_set()

        tk.Label(body, text="GGUF file (choose one if the repository has several quantizations):",
                 font=_FONT_SMALL, bg=self.C["bg_hud"], fg=self.C["text_muted"]).pack(anchor="w", pady=(8, 2))
        ent_gguf = ttk.Combobox(body, values=[], state="normal")
        ent_gguf.pack(fill="x")

        tk.Label(body, text="Runtime:", font=_FONT_SMALL, bg=self.C["bg_hud"],
                 fg=self.C["text_muted"]).pack(anchor="w", pady=(8, 2))
        runtimes = import_runtime_choices()
        runtime_choice = ttk.Combobox(body, values=tuple(runtimes), state="readonly")
        runtime_choice.set("Automatic")
        runtime_choice.pack(fill="x")

        lbl_status = tk.Label(
            body, text="Downloads into the normal Hugging Face cache and adds it to this model dropdown.",
            font=_FONT_TINY, bg=self.C["bg_hud"], fg=self.C["text_muted"]
        )
        lbl_status.pack(anchor="w", pady=(7, 10))

        btn_bar = tk.Frame(body, bg=self.C["bg_hud"])
        btn_bar.pack(fill="x")

        def _normalize_repo_id(value: str) -> str:
            value = str(value or "").strip().rstrip("/")
            for prefix in ("https://huggingface.co/", "http://huggingface.co/", "hf://"):
                if value.startswith(prefix):
                    value = value[len(prefix):]
                    break
            return value.strip("/")

        fetch_cancel = threading.Event()
        fetching = {"active": False}

        def _close():
            fetch_cancel.set()
            modal.destroy()

        modal.protocol("WM_DELETE_WINDOW", _close)

        def _post(callback):
            def _dispatch():
                if not fetch_cancel.is_set() and modal.winfo_exists():
                    callback()
            self._event_queue.put(("model_load_complete", _dispatch))

        def _failed(error, choices=()):
            fetching["active"] = False
            if choices:
                ent_gguf.configure(values=list(choices))
            lbl_status.configure(text=str(error), fg=self.C["accent_red"], wraplength=590)
            btn_fetch.configure(state="normal", text="⬇️ Fetch & Add")

        def _register_download(repo_id: str, local_dir: str, verified_policy_meta: dict):
            short_name = str(verified_policy_meta.get("name") or repo_id.rsplit("/", 1)[-1])
            custom_id = f"custom_{time.time_ns()}"
            try:
                entry = make_imported_model_entry(
                    verified_policy_meta, display_name=short_name,
                    local_path=local_dir, repo_id=repo_id, fetched=True,
                    runtime_preference=verified_policy_meta.get("runtime_preference", "auto"),
                )
            except (ValueError, RuntimeError, OSError) as error:
                _failed(str(error))
                return
            entry["accent"] = self.C["accent_cyan"]
            self.models_config[custom_id] = entry
            self.chat_history[custom_id] = self._open_tab_history(custom_id)
            self.tab_buttons[custom_id] = self.btn_model_menu
            self._save_custom_models()
            self._refresh_model_menu()
            _close()
            self._on_switch_model_tab(custom_id)
            self._append_ai_message(
                f"✓ **Hugging Face Custom Model Fetched**: `{repo_id}`\n\n"
                f"• Cached at: `{local_dir}`\n"
                f"• Added to the model dropdown as **{short_name}**\n"
                f"• Click **Load** to initialize it.",
                studio_status=True,
            )
            self._update_model_action_buttons()

        def _fetch():
            if fetching["active"] or fetch_cancel.is_set():
                return
            repo_id = _normalize_repo_id(ent_repo.get())
            if not repo_id or "/" not in repo_id:
                messagebox.showerror("Invalid Hugging Face Repo", "Enter a repo ID like owner/model.")
                return

            selected_file = ent_gguf.get().strip() or None
            selected_runtime = runtimes[runtime_choice.get()]
            fetching["active"] = True
            btn_fetch.configure(state="disabled", text="⏳ Fetching...")
            lbl_status.configure(text=f"Connecting to Hugging Face: {repo_id}", fg=self.C["accent_yellow"])

            def _worker():
                def _progress(msg: str, pct: float):
                    _post(lambda: lbl_status.configure(text=f"{pct:.0f}% — {msg}",
                                                       fg=self.C["accent_yellow"], wraplength=590))
                try:
                    allowed, reason, policy_meta = admit_hf_model(repo_id, gguf_file=selected_file)
                    if not allowed:
                        _post(lambda: _failed(reason, policy_meta.get("gguf_choices", ())))
                        return
                    policy_meta["runtime_preference"] = selected_runtime
                    result = download_imported_model(repo_id, policy_meta, progress_callback=_progress,
                                                     cancel_event=fetch_cancel)
                    if result.get("status") == "success":
                        _post(lambda: _register_download(repo_id, str(result["local_dir"]), result["metadata"]))
                    else:
                        _post(lambda: _failed(result.get("error") or "Hugging Face download failed."))
                except Exception as error:
                    _post(lambda message=str(error): _failed(message))

            threading.Thread(target=_worker, daemon=True).start()

        btn_cancel = tk.Button(
            btn_bar, text="Cancel", font=_FONT_SMALL,
            bg=self.C["btn_bg"], fg=self.C["btn_fg"],
            activebackground=self.C["btn_hover"], activeforeground=self.C["btn_fg"],
            relief="flat", bd=0, padx=12, pady=6, cursor="hand2",
            highlightthickness=0, command=_close
        )
        btn_cancel.pack(side="right")

        btn_fetch = tk.Button(
            btn_bar, text="⬇️ Fetch & Add", font=_FONT_SMALL,
            bg=self.C["btn_primary_bg"], fg=self.C["btn_primary_fg"],
            activebackground=self.C["btn_primary_hover"], activeforeground=self.C["btn_primary_fg"],
            relief="flat", bd=0, padx=12, pady=6, cursor="hand2",
            highlightthickness=0, command=_fetch
        )
        btn_fetch.pack(side="right", padx=(0, 8))
        ent_repo.bind("<Return>", lambda _e: _fetch())

    def _make_badge(self, parent: tk.Frame, text: str, fg_color: Optional[str] = None) -> tk.Label:
        lbl = tk.Label(
            parent, text=text, font=_FONT_TINY_BOLD,
            bg=self.C["badge_bg"],
            fg=self.C["badge_fg"],
            padx=7, pady=3, relief="flat", bd=0,
            highlightthickness=0
        )
        lbl.pack(side="left", padx=2)
        return lbl

    # ─────────────────────────────────────────────────────
    #  CUSTOM MODEL IMPORTER DIALOG (IMPORT YOUR OWN MODEL)
    # ─────────────────────────────────────────────────────
    def _on_import_custom_model_dialog(self):
        """Opens an interactive dialog to import custom local MLX model folders or HuggingFace repositories."""
        modal = tk.Toplevel(self.root)
        modal.title("Import Custom AI Model")
        fit_window_to_screen(modal, 680, 625, min_width=620, min_height=585)
        modal.configure(bg=self.C["bg_hud"])
        modal.transient(self.root)
        modal.grab_set()

        # Header
        hdr = tk.Frame(modal, bg=self.C["bg_hud"])
        hdr.pack(fill="x", padx=20, pady=(16, 8))

        tk.Label(
            hdr, text="➕ Import Custom Model", font=_FONT_H2,
            bg=self.C["bg_hud"], fg=self.C["accent_purple"]
        ).pack(anchor="w")
        tk.Label(
            hdr, text="Add any local MLX model directory, GGUF/SafeTensors weights, or Hugging Face repository.",
            font=_FONT_SMALL, bg=self.C["bg_hud"], fg=self.C["text_muted"]
        ).pack(anchor="w", pady=(2, 0))

        body = tk.Frame(modal, bg=self.C["bg_hud"])
        body.pack(fill="both", expand=True, padx=20, pady=6)

        # Quick Local MLX Folder Button
        top_btn_bar = tk.Frame(body, bg=self.C["bg_hud"])
        top_btn_bar.pack(fill="x", pady=(0, 10))

        lbl_status_inspect = tk.Label(
            body, text="💡 Tip: Select a local MLX folder to auto-detect architecture, parameters, and precision.",
            font=_FONT_TINY, bg=self.C["bg_card"], fg=self.C["accent_cyan"], padx=8, pady=4,
            relief="flat", bd=0, highlightbackground=self.C["border"], highlightthickness=1
        )
        lbl_status_inspect.pack(fill="x", pady=(0, 10))

        # 1. Model Name
        tk.Label(body, text="Model Display Name:", font=_FONT_SMALL, bg=self.C["bg_hud"], fg=self.C["text_main"]).pack(anchor="w")
        ent_name = tk.Entry(body, font=_FONT_MAIN, bg=self.C["bg_input_inner"], fg=self.C["text_main"], insertbackground=self.C["text_main"], bd=0, highlightbackground=self.C["border"], highlightthickness=1)
        ent_name.pack(fill="x", pady=(2, 8), ipady=4)
        ent_name.insert(0, "Custom model")

        # 2. Source Type (HuggingFace vs Local Path)
        source_var = tk.StringVar(value="hf")

        radio_frame = tk.Frame(body, bg=self.C["bg_hud"])
        radio_frame.pack(fill="x", pady=(0, 6))

        tk.Radiobutton(radio_frame, text="HuggingFace Repo ID", variable=source_var, value="hf", bg=self.C["bg_hud"], fg=self.C["text_main"], selectcolor=self.C["bg_card"], activebackground=self.C["bg_hud"]).pack(side="left", padx=(0, 16))
        tk.Radiobutton(radio_frame, text="Local Model Folder / GGUF File", variable=source_var, value="local", bg=self.C["bg_hud"], fg=self.C["text_main"], selectcolor=self.C["bg_card"], activebackground=self.C["bg_hud"]).pack(side="left")

        # 3. Path / Repo ID
        tk.Label(body, text="Repository ID or Local Path:", font=_FONT_SMALL, bg=self.C["bg_hud"], fg=self.C["text_main"]).pack(anchor="w")
        path_frame = tk.Frame(body, bg=self.C["bg_hud"])
        path_frame.pack(fill="x", pady=(2, 8))

        ent_path = tk.Entry(path_frame, font=_FONT_MAIN, bg=self.C["bg_input_inner"], fg=self.C["text_main"], insertbackground=self.C["text_main"], bd=0, highlightbackground=self.C["border"], highlightthickness=1)
        ent_path.pack(side="left", fill="x", expand=True, ipady=4)
        ent_path.insert(0, "")

        tk.Label(body, text="GGUF file within folder/repository (optional; choose if ambiguous):",
                 font=_FONT_SMALL, bg=self.C["bg_hud"], fg=self.C["text_muted"]).pack(anchor="w")
        ent_gguf = ttk.Combobox(body, values=[], state="normal")
        ent_gguf.pack(fill="x", pady=(2, 8))

        tk.Label(body, text="Runtime:", font=_FONT_SMALL, bg=self.C["bg_hud"],
                 fg=self.C["text_muted"]).pack(anchor="w")
        runtimes = import_runtime_choices()
        runtime_choice = ttk.Combobox(body, values=tuple(runtimes), state="readonly")
        runtime_choice.set("Automatic")
        runtime_choice.pack(fill="x", pady=(2, 8))

        # 4. Parameters scale & Precision
        param_frame = tk.Frame(body, bg=self.C["bg_hud"])
        param_frame.pack(fill="x", pady=(0, 8))

        tk.Label(param_frame, text="Parameters:", font=_FONT_SMALL, bg=self.C["bg_hud"], fg=self.C["text_main"]).pack(side="left")
        ent_param = tk.Entry(param_frame, width=8, font=_FONT_MAIN, bg=self.C["bg_input_inner"], fg=self.C["text_main"], insertbackground=self.C["text_main"], bd=0, highlightbackground=self.C["border"], highlightthickness=1)
        ent_param.pack(side="left", padx=(6, 16), ipady=3)
        ent_param.insert(0, "Auto")
        ent_param.configure(state="readonly")

        tk.Label(param_frame, text="Precision:", font=_FONT_SMALL, bg=self.C["bg_hud"], fg=self.C["text_main"]).pack(side="left")
        ent_prec = tk.Entry(param_frame, width=14, font=_FONT_MAIN, bg=self.C["bg_input_inner"], fg=self.C["text_main"], insertbackground=self.C["text_main"], bd=0, highlightbackground=self.C["border"], highlightthickness=1)
        ent_prec.pack(side="left", padx=6, ipady=3)
        ent_prec.insert(0, "From model")
        ent_prec.configure(state="readonly")

        def _on_folder_selected(selected_dir: str):
            if not selected_dir:
                return
            source_var.set("local")
            ent_path.delete(0, "end")
            ent_path.insert(0, selected_dir)
            ent_gguf.set("")
            if os.path.isfile(selected_dir):
                ent_name.delete(0, "end")
                ent_name.insert(0, os.path.basename(selected_dir))
                lbl_status_inspect.configure(text="The selected GGUF will be structurally checked before import.")
                return
            info = inspect_mlx_model_folder(selected_dir)
            if info.get("valid"):
                ent_name.delete(0, "end")
                ent_name.insert(0, info["name"])
                ent_path.delete(0, "end")
                ent_path.insert(0, info["path"])
                ent_param.configure(state="normal")
                ent_param.delete(0, "end")
                ent_param.insert(0, info["param_str"])
                ent_param.configure(state="readonly")
                ent_prec.configure(state="normal")
                ent_prec.delete(0, "end")
                ent_prec.insert(0, info["precision"])
                ent_prec.configure(state="readonly")
                lbl_status_inspect.configure(
                    text=f"✓ Detected {info['model_type']} ({info['param_str']}, {info['precision']}, {info['context_window']:,} max context)",
                    fg=self.C["accent_green"]
                )

        def _browse_local():
            d = filedialog.askdirectory(title="Select Local Model Weights Directory")
            if d:
                _on_folder_selected(d)

        btn_browse = tk.Button(path_frame, text="📁 Browse Folder...", font=_FONT_TINY_BOLD, bg=self.C["btn_bg"], fg=self.C["btn_fg"], activebackground=self.C["btn_hover"], activeforeground=self.C["btn_fg"], relief="flat", bd=0, padx=8, cursor="hand2", highlightthickness=0, command=_browse_local)
        btn_browse.pack(side="right", padx=(6, 0))

        btn_quick_mlx = tk.Button(
            top_btn_bar, text="📁 Select Local Model Folder...", font=_FONT_TINY_BOLD,
            bg=self.C["btn_bg"], fg=self.C["btn_fg"],
            activebackground=self.C["btn_hover"], activeforeground=self.C["btn_fg"],
            relief="flat", bd=0, padx=10, pady=4, cursor="hand2",
            highlightthickness=0,
            command=_browse_local
        )
        btn_quick_mlx.pack(side="left")
        tk.Button(
            top_btn_bar, text="Select GGUF File...", font=_FONT_TINY_BOLD,
            bg=self.C["btn_bg"], fg=self.C["btn_fg"], relief="flat", bd=0,
            padx=10, pady=4,
            command=lambda: _on_folder_selected(filedialog.askopenfilename(
                title="Select the GGUF model to run", filetypes=[("GGUF model", "*.gguf")]
            )),
        ).pack(side="left", padx=(8, 0))

        # Action Buttons
        btn_bar = tk.Frame(modal, bg=self.C["bg_hud"])
        btn_bar.pack(fill="x", padx=20, pady=(4, 16))

        import_closed = threading.Event()
        import_busy = {"active": False}

        def _close_import():
            import_closed.set()
            modal.destroy()

        modal.protocol("WM_DELETE_WINDOW", _close_import)

        def _finish_import(new_model, source):
            custom_id = f"custom_{time.time_ns()}"
            new_model["accent"] = self.C["accent_purple"]
            self.models_config[custom_id] = new_model
            self.chat_history[custom_id] = self._open_tab_history(custom_id)
            self.tab_buttons[custom_id] = self.btn_model_menu
            self._save_custom_models()
            self._refresh_model_menu()
            _close_import()
            self._on_switch_model_tab(custom_id)
            self._append_ai_message(
                f"🧩 **Custom Model Imported**: Registered `{new_model['short_name']}`.\n\n"
                f"• **Source**: `{source}`\n"
                f"• **Precision**: {new_model['precision']}\n"
                f"• Use **Install** or **Load** to initialize the selected model.",
                studio_status=True,
            )

        def _save_imported_model():
            if import_busy["active"] or import_closed.is_set():
                return
            m_name = ent_name.get().strip()
            m_path_or_id = ent_path.get().strip()
            if not m_path_or_id:
                messagebox.showerror("Error", "Please specify a Hugging Face repository or local model path.")
                return
            is_local = source_var.get() == "local" or os.path.exists(os.path.expanduser(m_path_or_id))
            chosen_file = ent_gguf.get().strip() or None
            selected_runtime = runtimes[runtime_choice.get()]
            import_busy["active"] = True
            btn_import.configure(state="disabled", text="Inspecting…")

            def _worker():
                policy_meta = {}
                try:
                    admit = admit_local_model if is_local else admit_hf_model
                    allowed, reason, policy_meta = admit(m_path_or_id, gguf_file=chosen_file)
                    if allowed:
                        name = m_name if m_name and m_name != "Custom model" else str(
                            policy_meta.get("name") or os.path.basename(m_path_or_id.rstrip("/")))
                        new_model = make_imported_model_entry(
                            policy_meta, display_name=name,
                            local_path=str(policy_meta.get("path") or m_path_or_id) if is_local else "",
                            repo_id=None if is_local else str(policy_meta.get("repo_id") or m_path_or_id),
                            runtime_preference=selected_runtime,
                        )
                    else:
                        new_model = None
                except Exception as error:
                    reason, new_model = str(error), None

                def _done():
                    if import_closed.is_set() or not modal.winfo_exists():
                        return
                    import_busy["active"] = False
                    btn_import.configure(state="normal", text="➕ Import & Select")
                    if new_model is not None:
                        _finish_import(new_model, m_path_or_id)
                    else:
                        ent_gguf.configure(values=policy_meta.get("gguf_choices") or [])
                        messagebox.showerror("Model Cannot Be Imported", reason)
                self._event_queue.put(("model_load_complete", _done))
            threading.Thread(target=_worker, name="studio-model-inspection", daemon=True).start()

        btn_cancel = tk.Button(btn_bar, text="Cancel", font=_FONT_SMALL, bg=self.C["btn_bg"], fg=self.C["btn_fg"], activebackground=self.C["btn_hover"], activeforeground=self.C["btn_fg"], relief="flat", bd=0, padx=14, pady=6, cursor="hand2", highlightthickness=0, command=_close_import)
        btn_cancel.pack(side="right", padx=(8, 0))

        btn_import = tk.Button(btn_bar, text="➕ Import & Select", font=_FONT_BOLD, bg=self.C["btn_primary_bg"], fg=self.C["btn_primary_fg"], activebackground=self.C["btn_primary_hover"], activeforeground=self.C["btn_primary_fg"], relief="flat", bd=0, padx=16, pady=6, cursor="hand2", highlightthickness=0, command=_save_imported_model)
        btn_import.pack(side="right")

    # ─────────────────────────────────────────────────────
    #  SLIDE-OUT RESOURCE VIEWER DRAWER
    # ─────────────────────────────────────────────────────
    def _build_resource_viewer(self):
        self.res_drawer = tk.Frame(
            self.main_container, bg=self.C["bg_resources"],
            highlightbackground=self.C["border"], highlightthickness=1
        )

        hdr = tk.Frame(self.res_drawer, bg=self.C["bg_hud"])
        hdr.pack(fill="x", padx=16, pady=6)

        tk.Label(
            hdr, text="📊 Live System Resources & VRAM Telemetry",
            font=_FONT_H3, bg=self.C["bg_hud"], fg=self.C["accent_cyan"]
        ).pack(side="left")

        btn_close = tk.Button(
            hdr, text="✖ Close", font=_FONT_TINY_BOLD, bg=self.C["btn_bg"],
            fg=self.C["btn_fg"], activebackground=self.C["btn_hover"], activeforeground=self.C["btn_fg"],
            relief="flat", bd=0, padx=8, pady=3,
            cursor="hand2", highlightthickness=0, command=self._on_toggle_resource_viewer
        )
        btn_close.pack(side="right")

        body = tk.Frame(self.res_drawer, bg=self.C["bg_resources"])
        body.pack(fill="both", expand=True, padx=20, pady=(0, 10))
        for column in range(2):
            body.columnconfigure(column, weight=1, uniform="resource_columns")

        col1 = tk.Frame(body, bg=self.C["bg_resources"])
        col1.grid(row=0, column=0, sticky="nsew")

        self.lbl_res_model = tk.Label(col1, text="• Model: Ternary Bonsai (1.58-Bit)", font=_FONT_SMALL, bg=self.C["bg_resources"], fg=self.C["text_main"], anchor="w")
        self.lbl_res_model.pack(fill="x", pady=2)

        self.lbl_res_vram = tk.Label(col1, text="• Accelerator: model unloaded", font=_FONT_SMALL, bg=self.C["bg_resources"], fg=self.C["accent_orange"], anchor="w")
        self.lbl_res_vram.pack(fill="x", pady=2)

        self.lbl_res_synapses = tk.Label(col1, text="• Learned Weights: +0 Synapses (EWC Replay Active)", font=_FONT_SMALL, bg=self.C["bg_resources"], fg=self.C["accent_purple"], anchor="w")
        self.lbl_res_synapses.pack(fill="x", pady=2)
        self.lbl_res_adapter_updates = tk.Label(col1, text="• Adapter updates: none this session", font=_FONT_SMALL,
            bg=self.C["bg_resources"], fg=self.C["accent_purple"], anchor="w")
        self.lbl_res_adapter_updates.pack(fill="x", pady=2)

        col2 = tk.Frame(body, bg=self.C["bg_resources"])
        col2.grid(row=0, column=1, sticky="nsew")

        folder_disp = os.path.basename(self.workspace_dir) if self.workspace_dir else "None (No Folder Selected)"
        self.lbl_res_folder = tk.Label(col2, text=f"• Target Folder: {folder_disp}", font=_FONT_SMALL, bg=self.C["bg_resources"], fg=self.C["text_main"], anchor="w")
        self.lbl_res_folder.pack(fill="x", pady=2)

        self.lbl_res_ram = tk.Label(col2, text="• Host Memory: Detecting...", font=_FONT_SMALL, bg=self.C["bg_resources"], fg=self.C["accent_green"], anchor="w")
        self.lbl_res_ram.pack(fill="x", pady=2)

        arch = f"• Platform: {platform.system()} {platform.machine()}"
        if platform.system() == "Darwin":
            arch += " (MLX Native)"
        self.lbl_res_arch = tk.Label(col2, text=arch, font=_FONT_SMALL, bg=self.C["bg_resources"], fg=self.C["text_muted"], anchor="w")
        self.lbl_res_arch.pack(fill="x", pady=2)
        def wrap_column(event):
            for label in event.widget.winfo_children():
                if isinstance(label, tk.Label):
                    label.configure(wraplength=max(100, event.width - 12), justify="left")
        col1.bind("<Configure>", wrap_column)
        col2.bind("<Configure>", wrap_column)

        # LoRA Conditioning & Slider Controls Frame
        lora_box = tk.Frame(self.res_drawer, bg=self.C["bg_hud"], highlightbackground=self.C["border"], highlightthickness=1)
        lora_box.pack(fill="x", padx=20, pady=(0, 10))

        lora_hdr = tk.Frame(lora_box, bg=self.C["bg_hud"])
        lora_hdr.pack(fill="x", padx=10, pady=(6, 2))
        tk.Label(lora_hdr, text="🎛️ Multimodal & Diffusion LoRA Sliders (Anatomy, Motion & Detail)", font=_FONT_TINY_BOLD, bg=self.C["bg_hud"], fg=self.C["accent_purple"]).pack(side="left")

        sliders_bar = tk.Frame(lora_box, bg=self.C["bg_hud"])
        sliders_bar.pack(fill="x", padx=10, pady=(0, 6))
        for column in range(3):
            sliders_bar.columnconfigure(column, weight=1, uniform="resource_sliders")

        # Slider 1: Softer LoRA (Anatomy / Detail)
        s1_frame = tk.Frame(sliders_bar, bg=self.C["bg_hud"])
        s1_frame.grid(row=0, column=0, sticky="ew", padx=4)
        lbl_s1 = tk.Label(s1_frame, text=f"Softer LoRA (Anatomy): {self.softer_lora_str:.2f}x", font=_FONT_TINY, bg=self.C["bg_hud"], fg=self.C["text_main"])
        lbl_s1.pack(anchor="w")
        scale_s1 = tk.Scale(s1_frame, from_=0.0, to=1.5, resolution=0.05, orient="horizontal", bg=self.C["bg_hud"], fg=self.C["accent_cyan"], highlightthickness=0, bd=0, showvalue=False, command=lambda v: [setattr(self, 'softer_lora_str', float(v)), lbl_s1.configure(text=f"Softer LoRA (Anatomy): {float(v):.2f}x")])
        scale_s1.set(self.softer_lora_str)
        scale_s1.pack(fill="x")

        # Slider 2: Harder LoRA (Motion / Dynamics)
        s2_frame = tk.Frame(sliders_bar, bg=self.C["bg_hud"])
        s2_frame.grid(row=0, column=1, sticky="ew", padx=4)
        lbl_s2 = tk.Label(s2_frame, text=f"Harder LoRA (Motion R32): {self.harder_lora_str:.2f}x", font=_FONT_TINY, bg=self.C["bg_hud"], fg=self.C["text_main"])
        lbl_s2.pack(anchor="w")
        scale_s2 = tk.Scale(s2_frame, from_=0.0, to=1.0, resolution=0.05, orient="horizontal", bg=self.C["bg_hud"], fg=self.C["accent_orange"], highlightthickness=0, bd=0, showvalue=False, command=lambda v: [setattr(self, 'harder_lora_str', float(v)), lbl_s2.configure(text=f"Harder LoRA (Motion R32): {float(v):.2f}x")])
        scale_s2.set(self.harder_lora_str)
        scale_s2.pack(fill="x")

        # Slider 3: Custom / Mystic LoRA
        s3_frame = tk.Frame(sliders_bar, bg=self.C["bg_hud"])
        s3_frame.grid(row=0, column=2, sticky="ew", padx=4)
        lbl_s3 = tk.Label(s3_frame, text=f"Mystic / Secondary LoRA: {self.custom_lora_str:.2f}x", font=_FONT_TINY, bg=self.C["bg_hud"], fg=self.C["text_main"])
        lbl_s3.pack(anchor="w")
        scale_s3 = tk.Scale(s3_frame, from_=0.0, to=1.5, resolution=0.05, orient="horizontal", bg=self.C["bg_hud"], fg=self.C["accent_green"], highlightthickness=0, bd=0, showvalue=False, command=lambda v: [setattr(self, 'custom_lora_str', float(v)), lbl_s3.configure(text=f"Mystic / Secondary LoRA: {float(v):.2f}x")])
        scale_s3.set(self.custom_lora_str)
        scale_s3.pack(fill="x")
        for frame, label in ((s1_frame, lbl_s1), (s2_frame, lbl_s2), (s3_frame, lbl_s3)):
            frame.bind("<Configure>", lambda event, label=label: label.configure(
                wraplength=max(100, event.width - 4), justify="left"))
        for scale in (scale_s1, scale_s2, scale_s3):
            scale.configure(troughcolor=self.C["bg_app"], activebackground=self.C["bg_card_hover"])

    def _on_toggle_resource_viewer(self):
        if self.show_resources:
            self.res_drawer.pack_forget()
            self.btn_toggle_resources.configure(fg=self.C["text_muted"])
            self.show_resources = False
        else:
            self.res_drawer.pack(fill="x", after=self.hud_bar)
            self.btn_toggle_resources.configure(fg=self.C["btn_fg"])
            self.show_resources = True
            self._update_resource_view_metrics()

    def _update_resource_view_metrics(self):
        if not hasattr(self, "lbl_res_model"):
            return
        owned_pids = self._owned_runtime_pids()
        mem = (SystemMemoryWatchdog.get_system_memory_status(owned_pids=owned_pids)
               if owned_pids else SystemMemoryWatchdog.get_system_memory_status())
        proc_rss = mem.get("process_rss_gb", 0.0)
        self.lbl_res_ram.configure(
            text=(f"• AI memory: {proc_rss:.1f} GiB | Host RAM: {mem['used_gb']:.1f} / {mem['total_gb']:.1f} GiB ({mem['used_percent']:.0f}%)"
                  if mem.get("system_memory_known", True) else f"• AI memory: {proc_rss:.1f} GiB | Host RAM: unavailable")
        )
        info = self.models_config[self.active_tab_id]
        self.lbl_res_model.configure(text=f"• Model: {info['name']}")
        if info.get("controller_runtime") == "strata":
            self.lbl_res_vram.configure(text="• GPU / RAM / SSD placement: managed by Strata; RAM includes its owned runtime")
            folder_disp = os.path.basename(self.workspace_dir) if self.workspace_dir else "None (No Folder Selected)"
            self.lbl_res_folder.configure(text=f"• Target Folder: {folder_disp}")
            return
        placement = getattr(self, "_active_memory_placement", {}) if self.is_model_loaded else {}
        placement_text = placement.get("message") or ("Accelerator allocation is not reported by this runtime." if self.is_model_loaded else "Model unloaded.")
        self.lbl_res_vram.configure(text=f"• {placement_text}", wraplength=650, justify="left")
        folder_disp = os.path.basename(self.workspace_dir) if self.workspace_dir else "None (No Folder Selected)"
        self.lbl_res_folder.configure(text=f"• Target Folder: {folder_disp}")

    # ─────────────────────────────────────────────────────
    #  2. SINGLE UNIFIED CHAT FEED
    # ─────────────────────────────────────────────────────
    def _build_single_chat_feed(self):
        self.chat_container_frame = tk.Frame(self.content_paned, bg=self.C["bg_chat"])
        self.content_paned.add(self.chat_container_frame, stretch="always", minsize=460)

        self.chat_frames: Dict[str, tk.Frame] = {}
        self.chat_streams: Dict[str, tk.Text] = {}
        self.chat_scrolls: Dict[str, tk.Scrollbar] = {}

        cf = tk.Frame(self.chat_container_frame, bg=self.C["bg_chat"])
        cf.pack(fill="both", expand=True)

        self.history_pager = tk.Frame(cf, bg=self.C["bg_chat"])
        self.history_pager.pack(fill="x")
        self.history_page_label = tk.Label(self.history_pager, text="", bg=self.C["bg_chat"],
                                          fg=self.C["text_muted"], font=_FONT_TINY)
        self.history_page_label.pack(side="left", padx=12)
        self.history_older_button = tk.Button(self.history_pager, text="Earlier", relief="flat",
            command=lambda: self._show_transcript_page(getattr(self, "_transcript_page_start", 0)))
        self.history_older_button.pack(side="right", padx=3)
        self.history_latest_button = tk.Button(self.history_pager, text="Latest", relief="flat",
                                              command=self._show_transcript_page)
        self.history_latest_button.pack(side="right", padx=3)
        self.history_newer_button = tk.Button(self.history_pager, text="Later", relief="flat",
            command=lambda: self._show_transcript_page(start=getattr(self, "_transcript_page_end", 0)))
        self.history_newer_button.pack(side="right", padx=3)

        scroll = tk.Scrollbar(
            cf, orient="vertical", bg=self.C["bg_card"],
            troughcolor=self.C["bg_chat"], bd=0, highlightthickness=0
        )
        scroll.pack(side="right", fill="y")

        is_dark = (self.current_theme == "dark")
        self.chat_stream = tk.Text(
            cf, bg=self.C["bg_chat"], fg=self.C["text_main"],
            font=_chat_font(_FONT_MAIN), wrap="word", bd=0, padx=28, pady=16,
            highlightthickness=0, spacing1=6, spacing3=6,
            yscrollcommand=scroll.set, cursor="xterm",
            exportselection=True,
            selectbackground=self.C.get("accent_cyan", "#38bdf8"),
            selectforeground="#000000" if not is_dark else "#ffffff",
            inactiveselectbackground=self.C.get("bg_card", "#27272a")
        )
        self.chat_stream.pack(fill="both", expand=True)
        from core.gui_chat_scroll import install_chat_scroll
        install_chat_scroll(self, scroll)

        # Selection & Copy Key Bindings
        self.chat_stream.bind("<Command-c>", lambda e: self._on_copy_chat_selection(e))
        self.chat_stream.bind("<Control-c>", lambda e: self._on_copy_chat_selection(e))
        self.chat_stream.bind("<Command-a>", lambda e: self._on_select_all_chat(e))
        self.chat_stream.bind("<Control-a>", lambda e: self._on_select_all_chat(e))
        self.chat_stream.bind("<Button-2>", lambda e: self._show_chat_context_menu(e))
        self.chat_stream.bind("<Button-3>", lambda e: self._show_chat_context_menu(e))

        self._configure_stream_tags(self.chat_stream)

        for tid in self.models_config.keys():
            self.chat_frames[tid] = cf
            self.chat_streams[tid] = self.chat_stream
            self.chat_scrolls[tid] = scroll

    def _on_copy_chat_selection(self, event=None):
        try:
            sel = self.chat_stream.get("sel.first", "sel.last")
            if sel:
                self.root.clipboard_clear()
                self.root.clipboard_append(sel)
                return "break"
        except Exception:
            pass

    def _on_select_all_chat(self, event=None):
        try:
            self.chat_stream.tag_add("sel", "1.0", "end")
            return "break"
        except Exception:
            pass

    def _show_chat_context_menu(self, event):
        menu = tk.Menu(self.root, tearoff=0, bg=self.C["btn_bg"], fg=self.C["btn_fg"], font=_FONT_SMALL)
        menu.add_command(label="📋 Copy Selection", command=self._on_copy_chat_selection)
        menu.add_command(label="🔍 Select All", command=self._on_select_all_chat)
        menu.add_separator()
        menu.add_command(label="💾 Export Chat to Markdown", command=self._on_export_chat_button)
        menu.add_command(label="Export complete transcript as…", command=self._on_export_full_transcript)
        try:
            menu.tk_popup(event.x_root, event.y_root)
        finally:
            menu.grab_release()

    def _configure_stream_tags(self, stream: tk.Text):
        is_dark = (self.current_theme == "dark")
        fg_main = self.C["text_main"]
        fg_muted = self.C["text_muted"]

        # Crisp Text Selection Tag (Highlights typed text only)
        sel_bg = self.C.get("accent_cyan", "#38bdf8")
        sel_fg = "#000000" if not is_dark else "#ffffff"
        stream.tag_configure("sel", background=sel_bg, foreground=sel_fg)

        # Turn Divider Tag
        stream.tag_configure("turn_divider", foreground=self.C.get("border", "#3f3f46"), font=_chat_font(_FONT_TINY))

        stream.tag_configure("user_header", foreground=self.C["accent_cyan"], font=_chat_font(_FONT_H3))
        stream.tag_configure("user_msg", foreground=fg_main, font=_chat_font(_FONT_MAIN), spacing3=2)
        stream.tag_configure("ai_header", foreground=self.C["accent_green"], font=_chat_font(_FONT_H3), spacing1=2)
        stream.tag_configure("ai_msg", foreground=fg_main, font=_chat_font(_FONT_MAIN))

        # Live Steer & Queue Tags
        stream.tag_configure("steer_header", foreground=self.C["accent_purple"], font=_chat_font(_FONT_H3))
        stream.tag_configure("steer_msg", foreground=self.C["accent_purple"], font=_chat_font(_FONT_MAIN))
        stream.tag_configure("queue_header", foreground=self.C["accent_yellow"], font=_chat_font(_FONT_H3))
        stream.tag_configure("queue_msg", foreground=self.C["accent_yellow"], font=_chat_font(_FONT_MAIN))

        # Markdown Tags
        stream.tag_configure("md_h1", foreground=self.C["accent_cyan"], font=_chat_font(_FONT_H1))
        stream.tag_configure("md_h2", foreground=self.C["accent_purple"], font=_chat_font(_FONT_H2))
        stream.tag_configure("md_h3", foreground=fg_main, font=_chat_font(_FONT_H3))
        stream.tag_configure("md_bold", foreground=fg_main, font=_chat_font(_FONT_BOLD))
        stream.tag_configure("md_bold_italic", foreground=fg_main, font=_chat_font(_FONT_BOLD_ITALIC))
        stream.tag_configure("md_italic", foreground=fg_muted, font=_chat_font(_FONT_ITALIC))
        stream.tag_configure("md_quote", foreground=self.C["accent_yellow"], font=_chat_font(_FONT_ITALIC))
        stream.tag_configure("md_bullet", foreground=self.C["accent_cyan"], font=_chat_font(_FONT_MAIN))
        stream.tag_configure("md_inline_code", foreground=self.C["accent_cyan"], font=_chat_font(_FONT_INLINE_MONO))

        # Code Block Tags & Actions (Pure B&W Action Buttons)
        stream.tag_configure("code_block", foreground=self.C["code_fg"], background=self.C["code_bg"], font=_chat_font(_FONT_MONO))
        stream.tag_configure("code_hdr", foreground=self.C["accent_cyan"], font=_chat_font(_FONT_TINY_BOLD), background=self.C["code_bg"])
        stream.tag_configure("code_action_copy", foreground=self.C["btn_fg"], font=_chat_font(_FONT_TINY_BOLD), background=self.C["btn_bg"])
        stream.tag_configure("code_action_canvas", foreground=self.C["btn_fg"], font=_chat_font(_FONT_TINY_BOLD), background=self.C["btn_bg"])

        # Interactive Thinking Dropdown Tags (Pure B&W Pill)
        stream.tag_configure("think_dropdown_btn", foreground=self.C["btn_fg"], font=_chat_font(_FONT_TINY_BOLD), background=self.C["btn_bg"])
        stream.tag_configure("think_body", foreground=fg_main, font=_chat_font(_FONT_SMALL), background=self.C["bg_thinking"])
        stream.tag_configure("reply_stats", foreground=fg_muted, font=_chat_font(_FONT_TINY))

        # Tool Pill Tags (Pure B&W Pill)
        stream.tag_configure("tool_pill", foreground=self.C["btn_fg"], font=_chat_font(_FONT_TINY_BOLD), background=self.C["btn_bg"])
        stream.tag_configure("tool_output", foreground=fg_main, font=_chat_font(_FONT_SMALL), background=self.C["bg_tool"])
        stream.tag_configure("separator", foreground=self.C["border"], font=_chat_font(_FONT_TINY))

    # ─────────────────────────────────────────────────────
    #  3. CHATGPT-STYLE SIDE-BY-SIDE AI CANVAS
    # ─────────────────────────────────────────────────────
    def _build_ai_canvas_panel(self):
        self.canvas_panel = tk.Frame(self.content_paned, bg=self.C["canvas_bg"])

        hdr = tk.Frame(self.canvas_panel, bg=self.C["canvas_hdr"], height=42)
        self.canvas_toolbar = hdr
        hdr.pack(fill="x", side="top")
        hdr.pack_propagate(False)

        tk.Label(
            hdr, text="🎨 AI Canvas Studio",
            font=_FONT_H3, bg=self.C["canvas_hdr"], fg=self.C["accent_purple"]
        ).pack(side="left", padx=12, pady=6)

        btn_run = tk.Button(
            hdr, text="▶ Run", font=_FONT_TINY_BOLD,
            bg=self.C["btn_primary_bg"], fg=self.C["btn_primary_fg"],
            highlightbackground=self.C["btn_primary_bg"],
            activebackground=self.C["btn_primary_hover"], activeforeground=self.C["btn_primary_fg"],
            relief="flat", bd=0, padx=8, pady=3, cursor="hand2",
            highlightthickness=0,
            command=self._on_canvas_run_code
        )
        btn_run.pack(side="left", padx=3)

        btn_preview = tk.Button(
            hdr, text="👁️ Preview", font=_FONT_TINY_BOLD,
            bg=self.C["btn_bg"], fg=self.C["btn_fg"],
            highlightbackground=self.C["btn_bg"],
            activebackground=self.C["btn_hover"], activeforeground=self.C["btn_fg"],
            relief="flat", bd=0, padx=8, pady=3, cursor="hand2",
            highlightthickness=0,
            command=self._on_canvas_toggle_preview
        )
        btn_preview.pack(side="left", padx=3)
        self.btn_canvas_preview = btn_preview

        btn_browser = tk.Button(
            hdr, text="🌐 Browser", font=_FONT_TINY_BOLD,
            bg=self.C["btn_bg"], fg=self.C["btn_fg"],
            highlightbackground=self.C["btn_bg"],
            activebackground=self.C["btn_hover"], activeforeground=self.C["btn_fg"],
            relief="flat", bd=0, padx=8, pady=3, cursor="hand2",
            highlightthickness=0,
            command=self._on_canvas_open_browser
        )
        btn_browser.pack(side="left", padx=3)

        btn_visual = tk.Button(
            hdr, text="📊 Visualizer", font=_FONT_TINY_BOLD,
            bg=self.C["btn_bg"], fg=self.C["btn_fg"],
            highlightbackground=self.C["btn_bg"],
            activebackground=self.C["btn_hover"], activeforeground=self.C["btn_fg"],
            relief="flat", bd=0, padx=8, pady=3, cursor="hand2",
            highlightthickness=0,
            command=self._on_canvas_make_visual
        )
        btn_visual.pack(side="left", padx=3)

        btn_dsl_c = tk.Button(
            hdr, text="🧪 DSL Sandbox", font=_FONT_TINY_BOLD,
            bg=self.C["btn_bg"], fg=self.C["btn_fg"],
            highlightbackground=self.C["btn_bg"],
            activebackground=self.C["btn_hover"], activeforeground=self.C["btn_fg"],
            relief="flat", bd=0, padx=8, pady=3, cursor="hand2",
            highlightthickness=0,
            command=self._on_canvas_load_dsl_template
        )
        btn_dsl_c.pack(side="left", padx=3)

        btn_copy = tk.Button(
            hdr, text="📋 Copy", font=_FONT_TINY_BOLD,
            bg=self.C["btn_bg"], fg=self.C["btn_fg"],
            highlightbackground=self.C["btn_bg"],
            activebackground=self.C["btn_hover"], activeforeground=self.C["btn_fg"],
            relief="flat", bd=0, padx=8, pady=3, cursor="hand2",
            highlightthickness=0,
            command=self._on_canvas_copy
        )
        btn_copy.pack(side="left", padx=3)

        btn_save = tk.Button(
            hdr, text="💾 Save", font=_FONT_TINY_BOLD,
            bg=self.C["btn_bg"], fg=self.C["btn_fg"],
            highlightbackground=self.C["btn_bg"],
            activebackground=self.C["btn_hover"], activeforeground=self.C["btn_fg"],
            relief="flat", bd=0, padx=8, pady=3, cursor="hand2",
            highlightthickness=0,
            command=self._on_canvas_save_file
        )
        btn_save.pack(side="left", padx=3)

        btn_close = tk.Button(
            hdr, text="✖ Close", font=_FONT_TINY_BOLD,
            bg=self.C["btn_bg"], fg=self.C["btn_fg"],
            highlightbackground=self.C["btn_bg"],
            activebackground=self.C["btn_hover"], activeforeground=self.C["btn_fg"],
            relief="flat", bd=0, padx=8, pady=3, cursor="hand2",
            highlightthickness=0,
            command=self._on_toggle_canvas_viewer
        )
        btn_close.pack(side="right", padx=8)
        from core.responsive_toolbar import install_wrapping_controls
        install_wrapping_controls(hdr)

        def fit_panes(event=None):
            if not self.show_canvas:
                return
            half = max(180, (self.content_paned.winfo_width() - 12) // 2)
            self.content_paned.paneconfigure(self.chat_container_frame, minsize=min(460, half))
            self.content_paned.paneconfigure(self.canvas_panel, minsize=min(380, half))
        self.content_paned.bind("<Configure>", fit_panes, add="+")
        self._fit_canvas_panes = fit_panes

        editor_frame = tk.Frame(self.canvas_panel, bg=self.C["canvas_bg"])
        editor_frame.pack(fill="both", expand=True)

        scroll_y = tk.Scrollbar(editor_frame, orient="vertical", bg=self.C["bg_card"])
        scroll_y.pack(side="right", fill="y")

        self.txt_canvas = tk.Text(
            editor_frame, bg=self.C["code_bg"], fg=self.C["code_fg"],
            insertbackground=self.C["code_fg"], font=_FONT_MONO, wrap="none",
            bd=0, padx=16, pady=16, highlightthickness=0,
            spacing1=3, spacing3=3, yscrollcommand=scroll_y.set
        )
        self.txt_canvas.pack(fill="both", expand=True)
        scroll_y.configure(command=self.txt_canvas.yview)

        self.txt_canvas.insert("1.0", "# ✦ Smart AI Canvas\n# Code, documents, and artifacts generated by the AI will appear here.\n# You can edit, run, or save them directly.\n\ndef solve():\n    print('Hello from Smart AI Canvas!')\n")

    def _on_toggle_canvas_viewer(self):
        if self.show_canvas:
            self.content_paned.forget(self.canvas_panel)
            self.btn_toggle_canvas.configure(text="🎨 Canvas ▾", fg=self.C["accent_purple"])
            self.show_canvas = False
        else:
            self.content_paned.add(self.canvas_panel, stretch="always", minsize=380)
            self.btn_toggle_canvas.configure(text="🎨 Canvas ▴", fg=self.C["btn_fg"])
            self.show_canvas = True
            self._fit_canvas_panes()

    def _open_in_canvas(self, content: str):
        """Opens or updates the AI Canvas with generated code or document text."""
        if not self.show_canvas:
            self._on_toggle_canvas_viewer()
        self.txt_canvas.delete("1.0", "end")
        self.txt_canvas.insert("1.0", content)

    def _on_canvas_toggle_preview(self):
        self.canvas_preview_mode = not self.canvas_preview_mode
        if self.canvas_preview_mode:
            self.btn_canvas_preview.configure(text="💻 Raw Code", fg=self.C["accent_green"])
            self.txt_canvas.configure(font=_FONT_MAIN, wrap="word", bg=self.C["bg_card"])
        else:
            self.btn_canvas_preview.configure(text="👁️ Preview", fg=self.C["accent_cyan"])
            self.txt_canvas.configure(font=_FONT_MONO, wrap="none", bg=self.C["code_bg"])

    @staticmethod
    def _canvas_web_source(content):
        """Recognize web artifacts without treating ordinary Python strings as HTML."""
        from pathlib import Path
        stripped = content.lstrip("\ufeff \t\r\n")
        fenced = re.fullmatch(r"```(?:html|htm|svg)\s*\n([\s\S]*?)\n```\s*", stripped, re.I)
        if fenced:
            stripped = fenced.group(1)
        # Leading HTML comments and XML declarations are legal in a web artifact.
        probe = re.sub(r"^(?:\s*(?:<!--[\s\S]*?-->|<\?xml[^>]*\?>))*\s*", "", stripped, flags=re.I)
        if re.match(r"(?i)^(?:<!doctype\s+html\b|<(?:html|head|body|svg|style|script|div|section|main|canvas|p|h[1-6]|article|form|button|table|meta|link)\b)", probe):
            return stripped
        if len(stripped) < 4096 and "\n" not in stripped and stripped.lower().endswith((".html", ".htm", ".svg")):
            try:
                if Path(stripped.strip()).is_file():
                    return stripped.strip()
            except OSError:
                pass
        return None

    def _on_canvas_run_code(self):
        # Preserve source positions so Python's traceback matches the editor.
        code = self.txt_canvas.get("1.0", "end-1c")
        if not code.strip():
            return
        if self._canvas_web_source(code) is not None:
            self._on_canvas_open_browser()
            return
        ok, res = self.tools.execute_tool("python_sandbox", {"code": code})
        self._append_tool_call("python_sandbox", "Canvas Code Execution", res)

    def _on_canvas_open_browser(self):
        """Open web artifacts in the browser; show other content as escaped text."""
        from pathlib import Path
        import html
        import tempfile
        content = self.txt_canvas.get("1.0", "end-1c")
        if not content.strip():
            messagebox.showinfo("Canvas Empty", "Please generate or load an interactive visualizer or HTML/SVG content first.")
            return
        web_source = self._canvas_web_source(content)
        if web_source is not None and "\n" not in web_source and len(web_source) < 4096:
            try:
                artifact = Path(web_source)
                if artifact.suffix.lower() in {".html", ".htm", ".svg"} and artifact.is_file():
                    webbrowser.open(artifact.resolve().as_uri())
                    return
            except OSError:
                pass

        # The workspace is optional. Use a private temporary preview directory
        # when no workspace is set, rather than joining a path with None.
        workspace = getattr(self, "workspace_dir", None)
        if workspace:
            directory = Path(workspace)
        else:
            directory = Path(getattr(self, "_canvas_preview_directory", "") or tempfile.mkdtemp(prefix="smartai-canvas-"))
            self._canvas_preview_directory = str(directory)
        preview_file = directory / "canvas_interactive_preview.html"
        if web_source is not None:
            content = web_source
        else:
            content = html.escape(content)
            # Wrap standard code / text into styled HTML document
            html_wrapped = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Smart AI Canvas Preview</title>
    <style>
        body {{ background: #080c14; color: #f8fafc; font-family: system-ui, sans-serif; padding: 30px; }}
        pre {{ background: #0f172a; border: 1px solid #1e293b; padding: 20px; border-radius: 12px; font-family: monospace; overflow: auto; }}
    </style>
</head>
<body>
    <h2>✦ Smart AI Canvas Live Artifact</h2>
    <pre>{content}</pre>
</body>
</html>"""
            content = html_wrapped

        try:
            preview_file.write_text(content, encoding="utf-8")
            uri = preview_file.resolve().as_uri()
            if not webbrowser.open(uri):
                messagebox.showwarning("Canvas Browser", f"Could not open the default browser. Preview saved at {preview_file}.")
                return
            self._append_ai_message(f"🌐 **Browser Preview Opened**: Interactive visualizer launched at [`{preview_file}`]({uri}).", studio_status=True)
        except (OSError, webbrowser.Error) as error:
            messagebox.showerror("Canvas Browser", str(error))

    def _on_canvas_make_visual(self):
        """Triggers the Interactive Visual Maker to generate a rich chart or simulation on Canvas."""
        ok, res = self.tools.execute_tool("interactive_visual_maker", {
            "visual_type": "chart",
            "title": "Smart AI Studio • Real-Time Metrics & Neural Performance",
            "description": "Interactive Multi-Series Telemetry & Reasoning Accuracy Dashboard",
            "theme": "obsidian",
            "filename": f"interactive_dashboard_{int(time.time())}.html"
        })
        self._append_tool_call("interactive_visual_maker", "Interactive Visual Maker", res)
        # Extract HTML file path if present
        match = re.search(r'file://([^\s\)]+\.html)', res)
        if match:
            html_path = match.group(1)
            if os.path.exists(html_path):
                with open(html_path, "r", encoding="utf-8") as f:
                    self._open_in_canvas(f.read())
                webbrowser.open(f"file://{html_path}")

    def _on_canvas_copy(self):
        code = self.txt_canvas.get("1.0", "end").strip()
        self.root.clipboard_clear()
        self.root.clipboard_append(code)
        messagebox.showinfo("Copied", "Canvas content copied to clipboard.")

    def _on_canvas_save_file(self):
        content = self.txt_canvas.get("1.0", "end").strip()
        path = filedialog.asksaveasfilename(
            initialdir=self.workspace_dir,
            title="Save Canvas Content as File",
            defaultextension=".py",
            filetypes=[("Python Script", "*.py"), ("HTML Document", "*.html"), ("Markdown Document", "*.md"), ("SVG Vector", "*.svg"), ("All Files", "*.*")]
        )
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
            self._append_ai_message(f"💾 **Canvas Saved**: File written to `{path}`.", studio_status=True)

    # ─────────────────────────────────────────────────────
    #  4. ROCK-SOLID BOTTOM INPUT AREA (BEAUTIFUL CARD LAYOUT)
    # ─────────────────────────────────────────────────────
    def _build_bottom_input_area(self):
        self.input_container = tk.Frame(
            self.chat_workspace, bg=self.C["bg_input"],
            bd=0, highlightthickness=0
        )
        self.input_container.pack(fill="x", side="bottom", padx=20, pady=(0, 10))

        # Slash Commands Auto-Popup Bar (Appears when typing '/')
        self.slash_bar = tk.Frame(self.input_container, bg=self.C["bg_input"], bd=0)

        self.slash_commands = [
            {"cmd": "/learn", "label": "🎓 /learn", "desc": "Autonomous self-directed research & consolidation", "template": "/learn "},
            {"cmd": "/steer", "label": "🎯 /steer", "desc": "Live steering of model generation", "template": "/steer "},
            {"cmd": "/canvas", "label": "🎨 /canvas", "desc": "Open AI Canvas Studio & live coding artifact", "action": self._on_toggle_canvas_viewer},
            {"cmd": "/search", "label": "🌐 /search", "desc": "Web search and documentation fetch", "template": "/search "},
            {"cmd": "/calc", "label": "📐 /calc", "desc": "SymPy calculus and math evaluation", "template": "/calc "},
            {"cmd": "/branches", "label": "🌿 /branches", "desc": "View speculative reasoning branches", "action": self._on_open_branch_visualizer},
            {"cmd": "/memory", "label": "💾 /memory", "desc": "Inspect SQLite episodic memory DB", "action": self._on_open_memory_explorer},
            {"cmd": "/sleep", "label": "💤 /sleep", "desc": "Trigger Slow-LoRA EWC sleep consolidation", "action": self._on_open_sleep_consolidation_panel},
            {"cmd": "/dsl", "label": "🧪 /dsl", "desc": "Open TensorGraph DSL playground", "action": self._on_open_dsl_playground},
            {"cmd": "/clear", "label": "🗑️ /clear", "desc": "Reset conversation and context", "action": self._on_clear_chat},
            {"cmd": "/export", "label": "📥 /export", "desc": "Export chat history to Markdown", "action": self._on_export_chat_button},
        ]

        # Row Container: [📎] [Text Box Card] [ [▶ Send] \n [↵ Send • ⌘↵ Steer] ]
        self.input_top_row = tk.Frame(self.input_container, bg=self.C["bg_input"])
        self.input_top_row.pack(fill="x", padx=16, pady=(6, 6))

        # Left Attach Button (Vertically centered with input row)
        self.btn_attach = tk.Button(
            self.input_top_row, text="📎", font=(_FONT_FAMILY, 15),
            bg=self.C["btn_bg"], fg=self.C["btn_fg"],
            highlightbackground=self.C["btn_bg"],
            activebackground=self.C["btn_hover"], activeforeground=self.C["btn_fg"],
            relief="flat", bd=0, padx=10, pady=5, cursor="hand2",
            highlightthickness=0,
            command=self._show_attach_menu
        )
        self.btn_attach.pack(side="left", padx=(0, 10), anchor="center")

        # Center Text Input Card (Symmetrical start/end padding, centered text)
        self.text_wrapper = tk.Frame(
            self.input_top_row, bg=self.C["bg_input_inner"],
            bd=1, highlightbackground=self.C["border"], highlightthickness=1
        )
        self.text_wrapper.pack(side="left", fill="both", expand=True)
        self.input_card = self.text_wrapper  # Compatibility alias

        self.txt_input = tk.Text(
            self.text_wrapper, width=1, height=1, bg=self.C["bg_input_inner"], fg=self.C["text_main"],
            insertbackground=self.C["text_main"], font=_FONT_INPUT, bd=0,
            padx=0, pady=0, spacing1=3, spacing3=3, highlightthickness=0, wrap="word"
        )
        self.txt_input.pack(fill="both", expand=True, padx=14, pady=5)

        self._placeholder_active = True
        placeholder_color = self.C.get("text_placeholder", "#71717a")
        self.txt_input.insert("1.0", "Ask anything, paste code, or type / for commands... (⇧⏎ for newline)")
        self.txt_input.configure(fg=placeholder_color)

        self._ctrl_or_cmd_held = False

        def _on_mod_press(event=None):
            self._ctrl_or_cmd_held = True
            self._update_send_button_state()

        def _on_mod_release(event=None):
            self._ctrl_or_cmd_held = False
            self._update_send_button_state()

        for key in ("<KeyPress-Control_L>", "<KeyPress-Control_R>", "<KeyPress-Meta_L>", "<KeyPress-Meta_R>", "<KeyPress-Alt_L>", "<KeyPress-Alt_R>"):
            try:
                self.root.bind(key, _on_mod_press, add="+")
                self.txt_input.bind(key, _on_mod_press, add="+")
            except Exception:
                pass

        for key in ("<KeyRelease-Control_L>", "<KeyRelease-Control_R>", "<KeyRelease-Meta_L>", "<KeyRelease-Meta_R>", "<KeyRelease-Alt_L>", "<KeyRelease-Alt_R>"):
            try:
                self.root.bind(key, _on_mod_release, add="+")
                self.txt_input.bind(key, _on_mod_release, add="+")
            except Exception:
                pass

        try:
            self.txt_input.bind("<FocusIn>", self._on_input_focus_in)
            self.txt_input.bind("<FocusOut>", self._on_input_focus_out)
            self.txt_input.bind("<Return>", self._on_enter_pressed)
            self.txt_input.bind("<Shift-Return>", lambda e: None)
            self.txt_input.bind("<Command-Return>", self._on_steer_shortcut)
            self.txt_input.bind("<Control-Return>", self._on_steer_shortcut)
            self.txt_input.bind("<KeyRelease>", self._on_input_key_release)
            self.txt_input.bind("<KeyPress>", lambda e: self.root.after(10, self._update_send_button_state))
        except Exception:
            pass

        # Right Send Column (Shifted down to align horizontally with the text box)
        send_col = tk.Frame(self.input_top_row, bg=self.C["bg_input"])
        # Reserve the action column before the flexible editor consumes space.
        send_col.pack(side="right", before=self.text_wrapper, padx=(10, 0), anchor="center", pady=(4, 0))

        # Dynamic Action Button (▶ Send / 📋 Queue / 🎯 Steer / ⏹ Stop)
        self.btn_send = tk.Button(
            send_col, text="  ▶ Send  ", font=_FONT_TAB,
            bg=self.C["btn_primary_bg"], fg=self.C["btn_primary_fg"],
            highlightbackground=self.C["btn_primary_bg"],
            activebackground=self.C["btn_primary_hover"], activeforeground=self.C["btn_primary_fg"],
            relief="flat", bd=0, padx=12, pady=4, cursor="hand2",
            highlightthickness=0,
            command=self._on_send_button_clicked
        )
        self.btn_send.pack(side="top", fill="x")

        # Tooltip directly below Send button
        steer_key = "⌘↵" if platform.system() == "Darwin" else "Ctrl+↵"
        lbl_hint = tk.Label(
            send_col, text=f"↵ Send • {steer_key} Steer", font=_FONT_TINY,
            bg=self.C["bg_input"], fg=placeholder_color
        )
        lbl_hint.pack(side="top", pady=(1, 0))

        # Attribute references for backward compatibility with test suites
        self.btn_stop = self.btn_send
        self.btn_reset_chat = SolidButton(
            self.root, text="🗑️ Clear Chat", command=self._on_reset_chat_confirm
        )
        self.btn_steer = SolidButton(
            self.root, text=f"🎯 Steer ({steer_key})", command=self._on_steer_button_pressed
        )
        self.btn_learn = SolidButton(
            self.root, text="🎓 Learn Mode", command=self._on_prompt_learn
        )

    def _update_send_button_state(self):
        """Dynamically updates button state: Queue while generating, Steer when holding Ctrl/Cmd, Stop when empty."""
        if not hasattr(self, "btn_send") or not hasattr(self, "txt_input"):
            return

        if not self.is_model_loaded:
            self.btn_send.configure(
                state="disabled", text="🔒 Unloaded",
                bg=self.C.get("btn_bg", "#27272a"), fg=self.C.get("text_muted", "#71717a")
            )
            return

        text = self.txt_input.get("1.0", "end-1c").strip()
        has_text = bool(text and not getattr(self, "_placeholder_active", False) and "Ask anything" not in text and "Model is unloaded" not in text)

        if self.is_generating:
            self.btn_send.configure(state="normal")
            if has_text:
                if getattr(self, "_ctrl_or_cmd_held", False):
                    self.btn_send.configure(
                        text="🎯 Steer",
                        bg=self.C.get("accent_purple", "#c084fc"),
                        fg="#ffffff"
                    )
                else:
                    self.btn_send.configure(
                        text="📋 Queue",
                        bg=self.C.get("accent_yellow", "#facc15"),
                        fg="#000000"
                    )
            else:
                self.btn_send.configure(
                    text="⏹ Stop",
                    bg=self.C.get("accent_red", "#ef4444"),
                    fg="#ffffff"
                )
        else:
            self.btn_send.configure(
                state="normal",
                text="  ▶ Send  ",
                bg=self.C["btn_primary_bg"],
                fg=self.C["btn_primary_fg"]
            )

    def _on_send_button_clicked(self):
        text = self.txt_input.get("1.0", "end-1c").strip()
        has_text = bool(text and not getattr(self, "_placeholder_active", False) and "Ask anything" not in text and "Model is unloaded" not in text)

        if self.is_generating:
            if has_text:
                if getattr(self, "_ctrl_or_cmd_held", False):
                    self._on_steer_button_pressed()
                else:
                    self._on_send_message()
            else:
                self._on_stop_generation()
        else:
            self._on_send_message()

    def _recompute_input_height(self, is_focused: Optional[bool] = None):
        if is_focused is None:
            is_focused = (self.root.focus_get() == self.txt_input)

        if getattr(self, "_placeholder_active", False):
            if self.txt_input.cget("height") != 1:
                self.txt_input.configure(height=1)
            return

        content = self.txt_input.get("1.0", "end-1c")
        if not content:
            if self.txt_input.cget("height") != 1:
                self.txt_input.configure(height=1)
            return

        try:
            res = self.txt_input.count("1.0", "end-1c", "displaylines")
            display_lines = res[0] if res else len(content.splitlines())
        except Exception:
            display_lines = len(content.splitlines())

        display_lines = max(1, display_lines)

        if is_focused:
            target_height = min(6, display_lines)
        else:
            target_height = min(3, display_lines)

        if self.txt_input.cget("height") != target_height:
            self.txt_input.configure(height=target_height)

    def _on_input_key_release(self, event=None):
        if self._placeholder_active:
            self._hide_slash_bar()
            self._recompute_input_height(is_focused=True)
            return

        self._recompute_input_height(is_focused=True)
        self._update_send_button_state()

        current_text = self.txt_input.get("1.0", "end-1c").strip()
        if current_text.startswith("/"):
            self._show_slash_bar(current_text)
        else:
            self._hide_slash_bar()

    def _show_slash_bar(self, filter_prefix: str = "/"):
        for child in self.slash_bar.winfo_children():
            child.destroy()

        matching = [
            item for item in self.slash_commands
            if item["cmd"].startswith(filter_prefix.lower()) or filter_prefix == "/"
        ]
        if not matching:
            self._hide_slash_bar()
            return

        lbl_hint = tk.Label(
            self.slash_bar, text="⚡ Quick Commands:", font=_FONT_TINY_BOLD,
            bg=self.C["bg_input"], fg=self.C["accent_cyan"]
        )
        lbl_hint.pack(side="left", padx=(8, 6), pady=4)

        for item in matching[:6]:
            btn = SolidButton(
                self.slash_bar, text=item["label"], font=_FONT_TINY_BOLD,
                bg=self.C["btn_bg"], fg=self.C["btn_fg"],
                padx=8, pady=3, cursor="hand2",
                command=lambda it=item: self._select_slash_command(it)
            )
            btn.pack(side="left", padx=3, pady=4)

        if not self.slash_bar.winfo_ismapped():
            self.slash_bar.pack(fill="x", side="top", padx=12, pady=(4, 0), before=self.input_top_row)

    def _hide_slash_bar(self):
        if hasattr(self, "slash_bar") and self.slash_bar.winfo_ismapped():
            self.slash_bar.pack_forget()

    def _select_slash_command(self, item: Dict[str, Any]):
        self._hide_slash_bar()
        if "action" in item:
            self.txt_input.delete("1.0", "end")
            self._placeholder_active = True
            placeholder_color = self.C.get("text_placeholder", "#71717a")
            self.txt_input.insert("1.0", "Ask anything, paste code, or type / for commands... (⇧⏎ for newline)")
            self.txt_input.configure(fg=placeholder_color)
            self._recompute_input_height(is_focused=False)
            item["action"]()
        elif "template" in item:
            self.txt_input.delete("1.0", "end")
            self._placeholder_active = False
            self.txt_input.insert("1.0", item["template"])
            self.txt_input.configure(fg=self.C["text_main"])
            self.txt_input.focus_set()
            self.txt_input.mark_set("insert", "end")
            self._recompute_input_height(is_focused=True)

    def _on_input_focus_in(self, event):
        if self._placeholder_active:
            self.txt_input.delete("1.0", "end")
            self.txt_input.configure(fg=self.C["text_main"])
            self._placeholder_active = False
        self._recompute_input_height(is_focused=True)
        self._update_send_button_state()

    def _on_input_focus_out(self, event):
        if not self.txt_input.get("1.0", "end").strip():
            self._placeholder_active = True
            placeholder_color = self.C.get("text_placeholder", "#71717a")
            self.txt_input.delete("1.0", "end")
            self.txt_input.insert("1.0", "Ask anything, paste code, or type / for commands... (⇧⏎ for newline)")
            self.txt_input.configure(fg=placeholder_color)
            self._hide_slash_bar()
        self._recompute_input_height(is_focused=False)
        self._update_send_button_state()

    # ─────────────────────────────────────────────────────
    #  ATTACHMENT & QUEUE BARS
    # ─────────────────────────────────────────────────────
    def _build_attachment_bar(self):
        self.attachment_bar = tk.Frame(self.chat_workspace, bg=self.C["bg_card"], height=30)
        self.lbl_attached_file = tk.Label(
            self.attachment_bar, text="📎 Attached File: None", font=_FONT_SMALL,
            bg=self.C["bg_card"], fg=self.C["accent_cyan"], padx=10, pady=2,
            highlightbackground=self.C["border"], highlightthickness=1
        )
        self.lbl_attached_file.pack(side="left", padx=20, pady=2)

        btn_remove_attach = tk.Button(
            self.attachment_bar, text="✕", font=_FONT_TINY_BOLD,
            bg=self.C["bg_card"], fg=self.C["accent_red"],
            relief="flat", bd=0, padx=6, pady=2, cursor="hand2",
            command=self._on_remove_attachment
        )
        btn_remove_attach.pack(side="left", padx=(0, 20))

    def _build_queue_bar(self):
        self.queue_bar = tk.Frame(self.chat_workspace, bg=self.C["bg_hud"], height=32)

        self.lbl_queue_indicator = tk.Label(
            self.queue_bar, text="📋 Pending Tasks: None", font=_FONT_TINY_BOLD,
            bg=self.C["bg_hud"], fg=self.C["accent_yellow"], padx=10
        )
        self.lbl_queue_indicator.pack(side="left", padx=(14, 4), pady=3)

        # Dynamic Steer Action Pill (Positioned right next to Queued indicator above text box)
        steer_key = "⌘↵" if platform.system() == "Darwin" else "Ctrl+↵"
        self.btn_live_steer = tk.Button(
            self.queue_bar, text=f"🎯 Steer ({steer_key})", font=_FONT_TINY_BOLD,
            bg=self.C["btn_bg"], fg=self.C["accent_purple"],
            highlightbackground=self.C["btn_bg"],
            activebackground=self.C["btn_hover"], activeforeground=self.C["accent_purple"],
            relief="flat", bd=0, padx=8, pady=2, cursor="hand2",
            highlightthickness=0,
            command=self._on_steer_shortcut
        )
        self.btn_live_steer.pack(side="left", padx=4, pady=3)
        self.btn_steer = self.btn_live_steer

        self.btn_clear_queue = tk.Button(
            self.queue_bar, text="✕ Clear All", font=_FONT_TINY,
            bg=self.C["btn_bg"], fg=self.C["accent_red"],
            relief="flat", bd=0, padx=6, pady=2, cursor="hand2",
            highlightthickness=0,
            command=self._on_clear_queue
        )

    def _update_queue_ui(self):
        q_len = len(self.prompt_queue)
        if q_len > 0:
            if not self.queue_bar.winfo_ismapped():
                self.queue_bar.pack(fill="x", side="bottom", before=self.input_container, pady=(0, 2))
            self.lbl_queue_indicator.configure(
                text=f"📋 Queued Tasks: {q_len}",
                fg=self.C["accent_yellow"]
            )
            if not self.btn_clear_queue.winfo_ismapped():
                self.btn_clear_queue.pack(side="left", padx=4)
        else:
            if self.queue_bar.winfo_ismapped():
                self.queue_bar.pack_forget()

    def _on_clear_queue(self):
        self.prompt_queue.clear()
        self._update_queue_ui()

    def _show_attach_menu(self):
        menu = tk.Menu(
            self.btn_attach,
            tearoff=0,
            bg=self.C["btn_bg"],
            fg=self.C["btn_fg"],
            font=_FONT_SMALL,
        )
        menu.add_command(label="📄 Attach File", command=self._on_upload_file)
        menu.add_command(label="📁 Attach Folder", command=self._on_upload_folder)
        try:
            menu.tk_popup(
                self.btn_attach.winfo_rootx(),
                self.btn_attach.winfo_rooty() + self.btn_attach.winfo_height(),
            )
        finally:
            menu.grab_release()

    def _set_attachment_path(self, path: str):
        if not path or not os.path.exists(path):
            return
        self.attached_file_path = os.path.abspath(path)
        name = os.path.basename(self.attached_file_path.rstrip(os.sep)) or self.attached_file_path
        kind = "Folder" if os.path.isdir(self.attached_file_path) else "File"
        self.lbl_attached_file.configure(text=f"📎 Attached {kind}: {name}")
        self.attachment_bar.pack(fill="x", side="bottom", padx=20, pady=(0, 4), before=self.input_container)
        self._append_ai_message(
            f"📎 **{kind} attached**: `{name}`. "
            "Use /learn to train from supported text/structured content; media files can be routed to a generator Learn target.",
            studio_status=True,
        )

    def _on_upload_file(self):
        file_path = filedialog.askopenfilename(
            initialdir=self.workspace_dir,
            title="Select File to Attach"
        )
        self._set_attachment_path(file_path)

    def _on_upload_folder(self):
        folder = filedialog.askdirectory(
            initialdir=self.workspace_dir,
            title="Select Folder to Attach"
        )
        self._set_attachment_path(folder)

    def _media_learn_candidates(self, media_kinds):
        kinds = {str(kind).lower() for kind in media_kinds}
        rows = []
        for mid, info in self.models_config.items():
            kind = str(info.get("model_type", "")).lower()
            if kind not in kinds:
                continue
            rows.append((mid, info))
        return rows

    def _resolve_media_learn_target_from_prompt(self, prompt: str, media_kinds):
        text = str(prompt or "").casefold()
        if re.search(r"\b(?:no|none|skip)\s+(?:media|image|video|audio)\s+(?:train|training|learn)", text):
            return ""
        candidates = self._media_learn_candidates(media_kinds)
        for mid, info in candidates:
            names = [
                mid,
                str(info.get("name") or ""),
                str(info.get("short_name") or ""),
            ]
            if any(name and name.casefold() in text for name in names):
                return mid
        mentioned = [
            kind for kind in media_kinds
            if re.search(rf"\b(?:train|learn|fine[- ]?tune)\b[\s\S]{{0,40}}\b{re.escape(kind)}\b|\b{re.escape(kind)}\b[\s\S]{{0,40}}\b(?:train|learn|fine[- ]?tune)\b", text)
        ]
        if len(mentioned) == 1:
            same_kind = [(mid, info) for mid, info in candidates if info.get("model_type") == mentioned[0]]
            if len(same_kind) == 1:
                return same_kind[0][0]
        return None

    def _ask_media_learn_target(self, media_kinds):
        candidates = self._media_learn_candidates(media_kinds)
        if not candidates:
            return ""
        dialog = tk.Toplevel(self.root)
        dialog.title("Train media generator?")
        dialog.configure(bg=self.C["bg_card"])
        dialog.transient(self.root)
        dialog.grab_set()
        tk.Label(
            dialog,
            text="This /learn source contains media. Train which generator?\nChoose None to learn only the text/structured contents.",
            font=_FONT_SMALL,
            bg=self.C["bg_card"],
            fg=self.C["text_main"],
            justify="left",
            padx=16,
            pady=12,
        ).pack(fill="x")
        labels = ["None"] + [
            f"{mid} — {info.get('short_name', info.get('name', mid))} [{info.get('model_type')}]"
            for mid, info in candidates
        ]
        lookup = {"None": ""}
        for label, (mid, _info) in zip(labels[1:], candidates):
            lookup[label] = mid
        value = tk.StringVar(value="None")
        ttk.Combobox(dialog, textvariable=value, values=labels, state="readonly", width=58).pack(padx=16, pady=(0, 12))
        result = {"value": ""}
        def accept():
            result["value"] = lookup.get(value.get(), "")
            dialog.destroy()
        def cancel():
            result["value"] = ""
            dialog.destroy()
        row = tk.Frame(dialog, bg=self.C["bg_card"])
        row.pack(fill="x", padx=16, pady=(0, 14))
        tk.Button(row, text="Continue", command=accept).pack(side="right")
        tk.Button(row, text="None", command=cancel).pack(side="right", padx=(0, 8))
        dialog.protocol("WM_DELETE_WINDOW", cancel)
        self.root.wait_window(dialog)
        return result["value"]

    def _on_remove_attachment(self):
        self.attached_file_path = None
        self.attachment_bar.pack_forget()

    def _on_npu_acceleration_toggle(self):
        if self.is_model_loaded or getattr(self, "_model_load_in_progress", False):
            self.npu_acceleration_var.set(bool(self.settings.npu_acceleration))
            from tkinter import messagebox
            messagebox.showinfo("NPU acceleration", "Unload the model before changing NPU acceleration.")
            return
        value = bool(self.npu_acceleration_var.get())
        self.settings.npu_acceleration = value
        self.engine.settings.npu_acceleration = value
        remember_session_preferences(self, npu_acceleration=value)
        if not value:
            self._append_ai_message("NPU acceleration off. Existing native model paths are unchanged.", studio_status=True)
            return
        self._append_ai_message("NPU acceleration requested. Checking installed vendor runtimes; existing unsupported models retain their usual backend.", studio_status=True)
        def detect():
            import subprocess, sys, json
            from accelerator_runtime import gui_child_options
            try:
                result = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "core", "npu_worker.py"), "--probe"],
                    capture_output=True, text=True, timeout=25, **gui_child_options(redirect=False))
                rows = [json.loads(line.removeprefix("SMARTAI_NPU:")) for line in result.stdout.splitlines()
                        if line.startswith("SMARTAI_NPU:")]
                providers = rows[-1]["providers"]
                found = [f"{name}: {row['detail']}" for name, row in providers.items() if row["available"]]
                message = ("NPU runtime detection: " + "; ".join(found) if found else
                           "No vendor NPU runtime detected. See docs/npu-acceleration.md for installation.")
                message += " Detection alone does not verify model execution."
            except Exception as exc:
                message = f"NPU detection unavailable: {exc}"
            self._event_queue.put(("model_load_complete", lambda: self._append_ai_message(message, studio_status=True)
                                   if self.npu_acceleration_var.get() else None))
        threading.Thread(target=detect, name="studio-npu-detection", daemon=True).start()

    def _on_prompt_learn(self):
        if self._placeholder_active:
            self.txt_input.delete("1.0", "end")
            self.txt_input.configure(fg=self.C["text_main"])
            self._placeholder_active = False
        self.txt_input.delete("1.0", "end")
        self.txt_input.insert("1.0", "/learn Quantum Algorithms & BitLinear Architectures")
        self.txt_input.focus_set()

    # ─────────────────────────────────────────────────────
    #  SINGLE RESET & REINSTALL
    # ─────────────────────────────────────────────────────
    def _on_reset_and_reinstall_single_confirm(self):
        if getattr(getattr(self, "agent_runtime", None), "busy", False):
            return
        if getattr(getattr(self, "multimodal", None), "busy", False):
            self._append_ai_message("A media tool is using this model session. Finish or cancel it before switching or unloading.", studio_status=True)
            return
        worker = getattr(self, "_generation_worker", None)
        learning = getattr(getattr(self, "engine", None), "awake_consolidator", None)
        if (getattr(self, "is_generating", False) or (worker is not None and worker.is_alive())
                or getattr(self, "_sleep_consolidating", False) or getattr(learning, "is_consolidating", False)):
            self._append_ai_message("Finish the current generation or learning session before resetting.", studio_status=True)
            return
        target_info = self.models_config[self.active_tab_id]
        if getattr(self, "_model_load_in_progress", False) or self.active_tab_id in getattr(self, "_hf_download_in_progress", set()):
            self._append_ai_message("Finish or cancel model setup before resetting its files.", studio_status=True)
            return
        if target_info.get("controller_runtime") == "strata":
            self._show_strata_model_info()
            return
        repo_id = target_info.get("repo_id")

        if not repo_id:
            messagebox.showinfo("Reset", f"{target_info['name']} is a local model. No HuggingFace cache to purge.")
            return

        shared = any(
            mid != self.active_tab_id and str(other.get("source_repo_id") or other.get("repo_id") or "") == repo_id
            for mid, other in self.models_config.items() if isinstance(other, dict)
        )

        confirm = messagebox.askyesno(
            "Reset & Reinstall Model",
            f"Are you sure you want to reset and reinstall {target_info['name']}?\n\n"
            f"• Repository: {repo_id}\n"
            + ("• Shared cached files will be verified and reused.\n\n" if shared
               else "• The selected model cache will be removed and downloaded again.\n\n")
            + "• All messages, tool history and media references in this model's current chat will be cleared. "
              "System prompts and other models' chats are retained.\n\nProceed with reinstall?"
        )
        if not confirm:
            return

        if self.is_model_loaded:
            model_type = str(target_info.get("model_type", "text") or "text").lower()
            try:
                if model_type == "text":
                    result = self.engine.unload_model()
                    if isinstance(result, dict) and result.get("status") not in {None, "unloaded"}:
                        raise RuntimeError(result.get("error") or "Model unload did not complete.")
                elif model_type == "audio":
                    result = self.audio_engine.unload_model()
                else:
                    result = self.media_engine.unload_model()
                if isinstance(result, dict) and result.get("status") not in {None, "unloaded"}:
                    raise RuntimeError(result.get("error") or "Model unload did not complete.")
            except Exception as error:
                self._append_ai_message(f"Model files were kept because unload failed: {error}", studio_status=True)
                return
            self.is_model_loaded = False
            self._sync_memory_watchdog(force_stop=True)

        if not shared and not purge_local_model_cache(repo_id):
            self._append_ai_message("Model reset stopped: the model cache could not be verified as removed. Chat kept.", studio_status=True)
            return
        # Purge (or protect a shared repository) before clearing this chat.
        self._on_clear_chat(preserve_system=True)
        self._on_download_hf_model()

    def _on_download_hf_model(self):
        target_id = self.active_tab_id
        if target_id in getattr(self, "_hf_download_in_progress", set()):
            return
        target_info = self.models_config[self.active_tab_id]
        if target_info.get("download_unavailable_reason"):
            self._on_download_hf_failed(target_info, target_info["download_unavailable_reason"])
            return
        if target_info.get("controller_runtime") == "strata":
            self._on_toggle_load_unload()
            return
        repo_id = target_info.get("repo_id", "")

        if not repo_id:
            return

        size = target_info.get("download_bytes")
        size_note = f"\n\nSelected files: **{int(size) / 1_000_000_000:.1f} GB**, including required components." if size else ""
        memory_note = f"\n\n{target_info['memory_note']}" if target_info.get("memory_note") else ""
        self._append_ai_message(f"⬇️ **HuggingFace Downloader**: Initializing download for `{repo_id}` ({target_info['name']})...{size_note}{memory_note}", studio_status=True)
        self.lbl_model_status.configure(text=f"⬇️ Connecting to HF: {target_info['short_name']}...", fg=self.C["accent_yellow"])

        if target_info.get("requires_local_validation") or (
            target_info.get("download_required_files")
            and (target_info.get("repo_revision") or target_info.get("source_revision"))
            and not (target_info.get("bonsai25_mtp") or target_info.get("builtin_media_preset"))
        ):
            pending = getattr(self, "_hf_download_in_progress", set())
            self._hf_download_in_progress = pending
            if target_id in pending:
                return
            pending.add(target_id)
            selected_info = dict(target_info)
            download_cancel = threading.Event()
            events = getattr(self, "_hf_download_events", {})
            self._hf_download_events = events
            events[target_id] = download_cancel
            self._update_model_action_buttons()

            def _selected_worker():
                def _progress(message, percent):
                    def _show():
                        if self.active_tab_id == target_id:
                            self.lbl_model_status.configure(
                                text=f"⬇️ {percent:.0f}% {selected_info['short_name']}",
                                fg=self.C["accent_yellow"],
                            )
                    self._event_queue.put(("model_load_complete", _show))
                try:
                    result = download_imported_model(repo_id, selected_info, progress_callback=_progress,
                                                     cancel_event=download_cancel)
                    if result.get("status") == "success":
                        entry = make_imported_model_entry(
                            result["metadata"], display_name=selected_info["short_name"],
                            local_path=str(result["local_dir"]), repo_id=repo_id, fetched=True,
                            runtime_preference=selected_info.get("runtime_preference", "auto"),
                        )
                        entry["accent"] = selected_info.get("accent", self.C["accent_purple"])
                    else:
                        entry = None
                except Exception as error:
                    result, entry = {"status": "error", "error": str(error)}, None

                def _finish():
                    pending.discard(target_id)
                    events.pop(target_id, None)
                    # A removed/replaced selector entry must not be resurrected.
                    if self.models_config.get(target_id) is not target_info:
                        if self.active_tab_id in self.models_config:
                            self._update_model_action_buttons()
                        return
                    if download_cancel.is_set():
                        if self.active_tab_id == target_id:
                            self._append_ai_message("Model import cancelled. Completed cache files were kept; no new selection was registered.", studio_status=True)
                            self.lbl_model_status.configure(text="○ Import cancelled", fg=self.C["accent_yellow"])
                            self._update_model_action_buttons()
                        return
                    if entry is not None:
                        target_info.clear()
                        target_info.update(entry)
                        self._save_custom_models()
                        self._refresh_model_menu()
                        if self.active_tab_id == target_id:
                            self._on_download_hf_completed(target_info)
                    elif self.active_tab_id == target_id:
                        self._on_download_hf_failed(target_info, str(result.get("error") or "Download failed."))
                self._event_queue.put(("model_load_complete", _finish))

            threading.Thread(target=_selected_worker, name="studio-model-download", daemon=True).start()
            return

        pending = getattr(self, "_hf_download_in_progress", set())
        self._hf_download_in_progress = pending
        pending.add(target_id)
        download_cancel = threading.Event()
        events = getattr(self, "_hf_download_events", {})
        self._hf_download_events = events
        events[target_id] = download_cancel
        self._update_model_action_buttons()

        def _finish(result):
            pending.discard(target_id)
            events.pop(target_id, None)
            if self.models_config.get(target_id) is not target_info:
                if self.active_tab_id in self.models_config:
                    self._update_model_action_buttons()
                return
            if result.get("status") == "success" and not download_cancel.is_set() and result.get("local_dir"):
                # Keep the exact snapshot returned by the completed transfer.
                # A pinned download need not create the Hub's refs/main entry.
                target_info["path"] = str(result["local_dir"])
                for key in ("component_paths", "component_files"):
                    if key in result:
                        target_info[key] = result[key]
            if self.active_tab_id != target_id:
                if self.active_tab_id in self.models_config:
                    self._update_model_action_buttons()
                return
            if download_cancel.is_set() or result.get("status") == "cancelled":
                self._append_ai_message("Model download cancelled. Completed cache files were kept for retry.", studio_status=True)
                self.lbl_model_status.configure(text="○ Download cancelled", fg=self.C["accent_yellow"])
                self._update_model_action_buttons()
            elif result.get("status") == "success":
                self._on_download_hf_completed(target_info)
            else:
                self._on_download_hf_failed(target_info, str(result.get("error") or "Download failed."))

        def _worker():
            def _progress(msg: str, pct: float):
                def _show():
                    if self.active_tab_id == target_id and self.models_config.get(target_id) is target_info:
                        self.lbl_model_status.configure(
                            text=f"⬇️ {pct:.0f}% {target_info['short_name']}", fg=self.C["accent_yellow"])
                self._event_queue.put(("model_load_complete", _show))

            def _download():
                if target_info.get("download_components"):
                    from core.media_assets import download_media_model_assets
                    return download_media_model_assets(target_info, progress_callback=_progress,
                                                       cancel_event=download_cancel)
                if target_info.get("platform_requirement"):
                    from core.media_assets import validate_media_platform
                    validate_media_platform(target_info)
                gguf_file = str(target_info.get("gguf_file") or "").strip()
                mmproj_file = str(target_info.get("mmproj_file") or "").strip()
                mmproj_repo_id = str(target_info.get("mmproj_repo_id") or "").strip()

                # Keep every built-in selection on its pinned source and files.
                if gguf_file:
                    primary_patterns = [gguf_file]
                    if mmproj_file and (not mmproj_repo_id or mmproj_repo_id == repo_id):
                        primary_patterns.append(mmproj_file)
                    result = download_model_from_hf(
                        repo_id,
                        progress_callback=lambda msg, pct: _progress(msg, pct * 0.80),
                        cancel_event=download_cancel,
                        allow_patterns=primary_patterns,
                        required_files=primary_patterns,
                        revision=target_info.get("repo_revision"),
                    )
                    if result.get("status") != "success":
                        return result
                    if mmproj_file and mmproj_repo_id and mmproj_repo_id != repo_id:
                        projector_result = download_model_from_hf(
                            mmproj_repo_id,
                            progress_callback=lambda msg, pct: _progress(msg, 80.0 + pct * 0.20),
                            cancel_event=download_cancel,
                            allow_patterns=[mmproj_file],
                            required_files=[mmproj_file],
                            revision=target_info.get("mmproj_repo_revision"),
                        )
                        if projector_result.get("status") != "success":
                            return projector_result
                    return result
                return download_model_from_hf(
                    repo_id,
                    progress_callback=_progress,
                    cancel_event=download_cancel,
                    revision=target_info.get("repo_revision"),
                    required_files=target_info.get("download_required_files"),
                    allow_patterns=target_info.get("download_allow_patterns"),
                )

            try:
                result = _download()
            except Exception as error:
                result = {"status": "error", "error": str(error)}
            self._event_queue.put(("model_load_complete", lambda: _finish(result)))

        threading.Thread(target=_worker, name="studio-preset-download", daemon=True).start()

    def _on_download_hf_completed(self, target_info: Dict[str, Any]):
        if not self._model_is_cached(target_info):
            location = target_info.get("path") or target_info.get("model_path") or target_info.get("repo_id")
            self._on_download_hf_failed(
                target_info,
                f"The transfer finished, but the selected model files could not be verified at `{location}`. "
                "Downloaded cache files were kept.",
            )
            return
        self._append_ai_message(
            f"✓ **Download Complete**: `{target_info['name']}` is ready.\n\n"
            f"• Click **'⚡ Load'** to initialize the selected model with its compatible runtime.",
            studio_status=True,
        )
        self.lbl_model_status.configure(text=f"⚡ Ready to Load ({target_info['short_name']})", fg=self.C["accent_cyan"])
        self._update_model_action_buttons()

    def _on_download_hf_failed(self, target_info: Dict[str, Any], error: str):
        self._append_ai_message(f"⚠️ **Download Failed** for `{target_info['name']}`: {error}", studio_status=True)
        self.lbl_model_status.configure(text=f"✗ Download Failed ({target_info['short_name']})", fg=self.C["accent_red"])
        self._update_model_action_buttons()

    def _show_model_loading_popup(self, model_name: str, vram_str: str, *, details: Optional[str] = None) -> Tuple[Optional[tk.Toplevel], Callable[[float, str], None]]:
        if not self.root.winfo_viewable():
            return None, lambda v, m: None

        popup = tk.Toplevel(self.root)
        popup.title("Loading Model")
        popup.configure(bg=self.C.get("bg_card", "#18181b"))
        popup.resizable(False, False)
        popup.transient(self.root)

        card = tk.Frame(popup, bg=self.C.get("bg_card", "#18181b"), padx=24, pady=18)
        card.pack(fill="both", expand=True)

        tk.Label(
            card, text="⚡ Loading Neural Weights", font=_FONT_H2,
            bg=self.C.get("bg_card", "#18181b"), fg=self.C.get("accent_cyan", "#38bdf8")
        ).pack(anchor="w", pady=(0, 4))

        tk.Label(
            card, text=details or f"Allocating '{model_name}' ({vram_str}) into Unified Memory...",
            font=_FONT_MAIN, bg=self.C.get("bg_card", "#18181b"), fg=self.C.get("text_main", "#ffffff"),
            wraplength=560 if details else 0, justify="left",
        ).pack(anchor="w", pady=(0, 10))

        try:
            import tkinter.ttk as ttk
            progress = ttk.Progressbar(card, orient="horizontal", mode="indeterminate", length=400)
            progress.pack(fill="x", pady=(0, 8))
            progress.start(15)
        except Exception:
            pass

        lbl_step = tk.Label(
            card, text="• Initializing weight matrices & KV cache tensors...",
            font=_FONT_TINY, bg=self.C.get("bg_card", "#18181b"), fg=self.C.get("text_muted", "#a1a1aa"),
            wraplength=560 if details else 0, justify="left",
        )
        lbl_step.pack(anchor="w")

        # Auto-size popup to exact dimensions of its content and center over root
        popup.update_idletasks()
        pw = max(400, popup.winfo_reqwidth())
        ph = popup.winfo_reqheight()

        try:
            rx, ry = self.root.winfo_x(), self.root.winfo_y()
            rw, rh = self.root.winfo_width(), self.root.winfo_height()
            px = rx + max(0, (rw - pw) // 2)
            py = ry + max(0, (rh - ph) // 2)
            popup.geometry(f"{pw}x{ph}+{px}+{py}")
        except Exception:
            popup.geometry(f"{pw}x{ph}")

        def _update_status(val: float, msg: str):
            try:
                if popup.winfo_exists():
                    lbl_step.configure(text=f"• {msg}")
            except Exception:
                pass

        return popup, _update_status

    def _model_is_cached(self, info):
        if info.get("eagle4_server") or info.get("qwen4_server"):
            # This is a connection, never installed weights. Do not let tab switches
            # or agents implicitly attach a server as if it were a cached local model.
            return False
        if info.get("requires_local_validation"):
            # A different cached revision/quantization does not validate this selection.
            return False
        if info.get("download_components"):
            from core.media_assets import resolve_media_model_assets
            try:
                return resolve_media_model_assets(info) is not None
            except (OSError, TypeError, ValueError):
                return False
        if info.get("controller_runtime") == "strata":
            from core.strata_runtime import StrataRuntime, StrataRuntimeError
            try:
                return StrataRuntime(info["model_key"], info).is_prepared()
            except (StrataRuntimeError, ValueError):
                # A cache hint must not crash Tk on an unsupported platform.
                # The background Load action reports the actual reason.
                return False
        if info.get("gguf_file") and not info.get("download_required_files"):
            from core.controller_runtime import resolve_gguf_artifacts
            try:
                weights, projector = resolve_gguf_artifacts(
                    info.get("path") or info.get("model_path") or info.get("repo_id"), info)
                return all(os.path.isfile(path) and os.path.getsize(path) > 0
                           for path in (weights, projector) if path)
            except (OSError, RuntimeError, TypeError, ValueError):
                return False
        if info.get("download_required_files") and (info.get("repo_revision") or info.get("source_revision")):
            from core.hf_downloader import resolve_cached_model_path
            return resolve_cached_model_path(info) is not None
        path = info.get("model_path") or info.get("repo_id")
        return (is_model_cached_locally(info["repo_id"]) if info.get("repo_id")
                else bool(path and os.path.exists(path)))

    def _show_strata_model_info(self):
        info = self.models_config[self.active_tab_id]
        messagebox.showinfo(
            info["short_name"],
            f"{info['storage_note']}\n\n{info['memory_note']}\n\n"
            "Install & Load prepares the official Strata runtime and this model. "
            "Use Cancel to stop setup. Downloads are kept for the next attempt.\n\n"
            "Text inference only; weight training is unavailable for this model.",
        )

    def _update_model_action_buttons(self):
        """One primary Install / Cancel / Load / Unload action, plus installed Reset."""
        if not hasattr(self, "btn_load_unload") or not hasattr(self, "btn_reset_reinstall"):
            return

        def show_reset(visible):
            layout = getattr(self, "_responsive_toolbar_set_visible", None)
            if callable(layout):
                layout(self.btn_reset_reinstall, visible, before=getattr(self, "btn_export_chat", None))
            elif visible:
                self.btn_reset_reinstall.pack(side="left", padx=2, after=self.btn_load_unload)
            else:
                self.btn_reset_reinstall.pack_forget()

        target_info = self.models_config[self.active_tab_id]
        setup_cancel = getattr(self, "_model_load_cancel_event", None)
        setup_active = (getattr(self, "_model_load_in_progress", False)
                        and getattr(self, "_model_loading_tab_id", None) == self.active_tab_id
                        and setup_cancel is not None)
        previous_setup_state = getattr(self, "_model_setup_button_state", None)
        if previous_setup_state is not None and not setup_active:
            self.btn_load_unload.configure(state=previous_setup_state)
            self._model_setup_button_state = None
        if setup_active:
            if previous_setup_state is None:
                self._model_setup_button_state = self.btn_load_unload.cget("state")
            def cancel_setup():
                setup_cancel.set()
                self._update_model_action_buttons()
            show_reset(False)
            self.btn_load_unload.configure(text="Cancelling…" if setup_cancel.is_set() else "Cancel setup",
                                            state="disabled" if setup_cancel.is_set() else "normal",
                                            command=cancel_setup)
            return
        download_cancel = getattr(self, "_hf_download_events", {}).get(self.active_tab_id)
        previous = getattr(self, "_hf_download_button_state", None)
        if previous is not None and (previous[0] != self.active_tab_id or download_cancel is None):
            previous[1].configure(state=previous[2])
            self._hf_download_button_state = None
        if download_cancel is not None:
            if getattr(self, "_hf_download_button_state", None) is None:
                self._hf_download_button_state = (self.active_tab_id, self.btn_load_unload,
                                                  self.btn_load_unload.cget("state"))
            def _cancel_download():
                download_cancel.set()
                self.btn_load_unload.configure(state="disabled", text="Cancelling…")
                self.lbl_model_status.configure(text="Cancelling download; the current file may finish into cache.",
                                                fg=self.C["accent_yellow"])
            show_reset(False)
            self.btn_load_unload.configure(state="normal" if not download_cancel.is_set() else "disabled",
                                              text="Cancel download" if not download_cancel.is_set() else "Cancelling…",
                                              command=_cancel_download)
            return
        if target_info.get("download_unavailable_reason") and not self.is_model_loaded:
            show_reset(False)
            self.btn_load_unload.configure(text="Setup required", command=lambda: messagebox.showinfo(
                target_info["short_name"], target_info["download_unavailable_reason"]))
            return
        cached = self._model_is_cached(target_info)

        if (getattr(self, "_native_unload_pending", False)
                or getattr(self, "_model_unload_pending", False)
                or (getattr(self, "_strata_unload_pending", False)
                    and getattr(getattr(self.engine, "controller_backend", None), "runtime", None) == "tensorfold_mlx"
                    and tensorfold_platform())):
            self.btn_load_unload.configure(text="Retry unload", command=self._on_toggle_load_unload)
            return

        if target_info.get("eagle4_server"):
            from core.gui_eagle4 import open_eagle4_settings
            self.btn_load_unload.configure(text="Disconnect" if self.is_model_loaded else "Connect",
                                           command=self._on_toggle_load_unload)
            self.btn_reset_reinstall.configure(text="Configure EAGLE-4 server…",
                                               command=lambda: open_eagle4_settings(self, APP_PREFS_FILE))
            show_reset(True)
            return
        if target_info.get("qwen4_server"):
            from core.gui_qwen4 import open_qwen4_settings
            self.btn_load_unload.configure(text="Disconnect" if self.is_model_loaded else "Connect",
                                           command=self._on_toggle_load_unload)
            self.btn_reset_reinstall.configure(text="Configure server…",
                                               command=lambda: open_qwen4_settings(self, target_info, APP_PREFS_FILE))
            show_reset(True)
            return
        if target_info.get("controller_runtime") == "strata":
            unload_pending = bool(getattr(self, "_strata_unload_pending", False))
            self.btn_load_unload.configure(
                text="Retry unload" if unload_pending else "⏏ Unload" if self.is_model_loaded else "⚡ Load" if cached else "⬇ Install & Load",
                fg=self.C.get("accent_orange" if self.is_model_loaded else "accent_cyan", "#38bdf8"),
                command=self._on_toggle_load_unload,
            )
            self.btn_reset_reinstall.configure(text="Model info", command=self._show_strata_model_info)
            show_reset(True)
            return

        if not cached and not self.is_model_loaded:
            self.btn_load_unload.configure(
                text="⬇️ Install",
                fg=self.C.get("accent_cyan", "#38bdf8"),
                command=self._on_download_hf_model
            )
            show_reset(False)
        elif not self.is_model_loaded:
            self.btn_load_unload.configure(
                text="⚡ Load",
                fg=self.C.get("accent_cyan", "#38bdf8"),
                command=self._on_toggle_load_unload
            )
            self.btn_reset_reinstall.configure(
                text="🔄 Reset",
                fg=self.C.get("btn_fg", "#ffffff"),
                command=self._on_reset_and_reinstall_single_confirm
            )
            show_reset(True)
        else:
            self.btn_load_unload.configure(
                text="⏏ Unload",
                fg=self.C.get("accent_orange", "#fb923c"),
                command=self._on_toggle_load_unload
            )
            self.btn_reset_reinstall.configure(
                text="🔄 Reset",
                fg=self.C.get("btn_fg", "#ffffff"),
                command=self._on_reset_and_reinstall_single_confirm
            )
            show_reset(True)

    def _update_input_lock_state(self):
        """Enforces input lock-out when the neural model is unloaded."""
        if not hasattr(self, "txt_input") or not hasattr(self, "btn_send"):
            return

    def _update_input_lock_state(self):
        """Enforces input lock-out when the neural model is unloaded without polluting the text box."""
        if not hasattr(self, "txt_input") or not hasattr(self, "btn_send"):
            return

        if not self.is_model_loaded:
            self.txt_input.delete("1.0", "end")
            self.txt_input.configure(state="disabled")
            self.btn_send.configure(state="disabled", text="🔒 Unloaded")
        else:
            self.txt_input.configure(state="normal")
            self.txt_input.delete("1.0", "end")
            self.txt_input.configure(fg=self.C.get("text_main", "#ffffff"))
            self.btn_send.configure(state="normal", text="  ▶ Send  ")
            try:
                self.txt_input.focus_set()
            except Exception:
                pass

    def _reload_legacy_mlx(self, info, model_path, selected, load_cancel):
        """Scope an explicit legacy seed to this reload of its original base."""
        if not os.path.isfile(selected):
            raise ValueError("Select an existing MLX adapter file.")
        options = dict(info, legacy_adapter_path=os.path.abspath(selected))
        try:
            result = self.engine.load_model(info["name"], model_path=model_path, backend="mlx", model_info=options)
            if result.get("status") == "loaded":
                restored = getattr(self.engine.mlx_backend, "last_restored_adapter_path", None)
                if not restored or os.path.realpath(restored) != os.path.realpath(selected):
                    raise RuntimeError("The loaded model could not verify the selected adapter.")
                return {**result, "legacy_import_note": f"Loaded the selected adapter from {selected}. "
                        "The next validated learning update saves a model-specific checkpoint."}
            reason = str(result.get("error") or "Adapter validation failed.")
        except Exception as error:
            reason = str(error)
        if load_cancel.is_set():
            stopped = self.engine.unload_model()
            return {"status": "cancelled"} if stopped.get("status") == "unloaded" else stopped
        restored = self.engine.load_model(info["name"], model_path=model_path, backend="mlx", model_info=info)
        if restored.get("status") == "loaded":
            return {**restored, "legacy_import_note": f"Adapter import failed: {reason}. Restored the original model."}
        return {"status": "error", "error": f"Adapter import failed: {reason}. Base reload failed: {restored.get('error')}"}

    def _pending_legacy_learning(self):
        """Return a loader-discovered legacy state only on the same model and scope."""
        pending = getattr(self, "_legacy_learning_migrations", {}).get(self.active_tab_id)
        info = self.models_config.get(self.active_tab_id, {})
        scope = getattr(self.engine, "learning_scope", None)
        if (not pending or pending.get("model_name") != info.get("name")
                or pending.get("model_path") != str(info.get("model_path") or info.get("repo_id"))
                or getattr(scope, "kind", "model") != "model"
                or pending.get("format") not in {"gguf", "bitnet", "peft"}
                or not pending.get("path")):
            return None
        return pending

    def _reload_legacy_learning(self, info, model_path, selected, adapter_format, load_cancel):
        """Retry the original loader with an explicitly selected existing learned state."""
        if load_cancel.is_set():
            return {"status": "cancelled"}
        if adapter_format not in {"gguf", "bitnet", "peft"}:
            raise ValueError("Unsupported legacy learned-state format.")
        if getattr(getattr(self.engine, "learning_scope", None), "kind", "model") != "model":
            raise ValueError("Restore the previous learned state in its model-wide scope first.")
        selected = os.path.abspath(selected)
        exists = (os.path.isdir(selected) and os.path.isfile(os.path.join(selected, "adapter_config.json"))
                  if adapter_format == "peft" else os.path.isfile(selected))
        if not exists:
            raise ValueError("The previous learned state is no longer available at the selected path.")
        options = dict(info, legacy_adapter_path=selected)
        try:
            result = self.engine.load_model(info["name"], model_path=model_path, model_info=options)
            if load_cancel.is_set():
                stopped = self.engine.unload_model()
                return {"status": "cancelled"} if stopped.get("status") == "unloaded" else stopped
            backend_name = {"gguf": "gguf_backend", "bitnet": "bitnet_backend", "peft": "controller_backend"}[adapter_format]
            backend = getattr(self.engine, backend_name, None)
            restored = getattr(backend, "adapter_path", None)
            if (result.get("status") == "loaded" and restored
                    and os.path.realpath(restored) == os.path.realpath(selected)
                    and (getattr(backend, "model", None) is not None or getattr(backend, "is_loaded", False))):
                return {**result, "legacy_import_note": f"Loaded the previous learned state from {selected}. "
                        "The source remains unchanged. The next validated learning update saves a model-specific checkpoint."}
            reason = str(result.get("error") or "The loader did not restore the selected learned state.")
        except Exception as error:
            reason = str(error)
        stopped = self.engine.unload_model()
        if stopped.get("status") != "unloaded":
            reason += " Runtime cleanup is incomplete; use Retry unload."
        return {"status": "error", "error": reason,
                "learning_migration": {"status": "legacy_adapter_required", "format": adapter_format, "path": selected}}

    def _on_toggle_load_unload(self, *, _skip_download: bool = False, _legacy_adapter_path=None,
                               _legacy_adapter_format=None):
        if getattr(getattr(self, "agent_runtime", None), "busy", False):
            return
        worker = getattr(self, "_generation_worker", None)
        if getattr(self, "is_generating", False) or (worker is not None and worker.is_alive()):
            return
        learning = getattr(getattr(self, "engine", None), "awake_consolidator", None)
        if getattr(self, "_sleep_consolidating", False) or getattr(learning, "is_consolidating", False):
            return
        if getattr(self, "_model_load_in_progress", False) or self.active_tab_id in getattr(self, "_hf_download_in_progress", set()):
            return
        if getattr(getattr(self, "multimodal", None), "busy", False):
            self._append_ai_message("A media tool is using this model session. Finish or cancel it before switching or unloading.", studio_status=True)
            return
        target_info = self.models_config[self.active_tab_id]
        load_tab_id = self.active_tab_id
        model_type = str(target_info.get("model_type", "text") or "text").lower()
        m_path = target_info.get("model_path") or target_info.get("repo_id")
        repo_id = str(target_info.get("repo_id") or "")
        is_strata = target_info.get("controller_runtime") == "strata"
        controller_runtime = getattr(getattr(self.engine, "controller_backend", None), "runtime", None)
        tensorfold_owner = controller_runtime == "tensorfold_mlx" and tensorfold_platform()
        is_sidecar = is_strata or tensorfold_owner or (target_info.get("mlx_runtime") == "tensorfold" and tensorfold_platform())
        cached = self._model_is_cached(target_info)

        is_native = getattr(getattr(self.engine, "gguf_backend", None), "runtime", None) == "prism_speculative"
        if (((is_strata or tensorfold_owner) and (self.is_model_loaded or getattr(self, "_strata_unload_pending", False)))
                or (is_native and (self.is_model_loaded or getattr(self, "_native_unload_pending", False)))):
            self._unload_strata_async()
            return

        if (self.is_model_loaded or getattr(self, "_model_unload_pending", False)) and not _legacy_adapter_path:
            try:
                owner = self.engine if model_type == "text" else self.audio_engine if model_type == "audio" else self.media_engine
                result = owner.unload_model()
                if isinstance(result, dict) and result.get("status") != "unloaded":
                    raise RuntimeError(result.get("error") or "The model runtime has not unloaded.")
            except Exception as error:
                self._model_unload_pending = True
                self.is_model_loaded = False
                self.lbl_model_status.configure(text="⚠ Cleanup incomplete — Retry unload", fg=self.C["accent_red"])
                self._update_model_action_buttons()
                self._update_input_lock_state()
                self._append_ai_message(f"⚠️ **Unload incomplete**: {error}. Retry unload before starting another model.", studio_status=True)
                return
            self._model_unload_pending = False
            self.is_model_loaded = False
            self._sync_memory_watchdog(force_stop=True)
            self.lbl_model_status.configure(
                text=f"○ Unloaded ({target_info['short_name']})", fg=self.C["accent_yellow"]
            )
            self._update_memory_hud_badge()
            self._update_model_action_buttons()
            self._update_resource_view_metrics()
            self._update_input_lock_state()
            self._append_ai_message(f"⏏ **Model Unloaded**: `{target_info['name']}`.", studio_status=True)
            return

        if target_info.get("download_unavailable_reason"):
            self._on_download_hf_failed(target_info, target_info["download_unavailable_reason"])
            return

        if target_info.get("eagle4_server"):
            from core.gui_eagle4 import eagle4_load_info, open_eagle4_settings
            try:
                target_info = eagle4_load_info(target_info, APP_PREFS_FILE)
            except (ValueError, OSError) as error:
                self.lbl_model_status.configure(text=str(error), fg=self.C["accent_yellow"])
                open_eagle4_settings(self, APP_PREFS_FILE)
                return
        if target_info.get("qwen4_server"):
            from core.gui_qwen4 import open_qwen4_settings, qwen4_load_info
            try:
                target_info = qwen4_load_info(target_info, APP_PREFS_FILE)
            except (ValueError, OSError) as error:
                self.lbl_model_status.configure(text=str(error), fg=self.C["accent_yellow"])
                open_qwen4_settings(self, target_info, APP_PREFS_FILE)
                return
        if not cached and repo_id and not _skip_download and not is_strata:
            self._on_download_hf_model()
            return

        if getattr(self, "_memory_limit_enabled", False):
            self._prepare_memory_limit_for_model(target_info)
            self.engine.speed_memory_limit_gb = float(self._memory_limit_gb)
        else:
            self.engine.speed_memory_limit_gb = None
        details = ({"details": f"Preparing Strata GPU / RAM / SSD placement.\n{target_info['storage_note']}"}
                   if is_strata else {})
        popup, _update_cb = self._show_model_loading_popup(
            target_info["name"], target_info.get("vram", "Auto"), **details,
        )
        self._model_load_in_progress = True
        self._model_loading_tab_id = load_tab_id
        self._model_loading_update = _update_cb
        load_cancel = threading.Event()
        self._model_load_cancel_event = load_cancel
        self.engine._model_load_cancelled = load_cancel.is_set
        asynchronous = is_sidecar or model_type == "audio" or bool(self.root.winfo_viewable())
        self._update_model_action_buttons()

        def load_progress(value, message):
            if load_cancel.is_set():
                return
            def show():
                if self.active_tab_id == load_tab_id and getattr(self, "_model_load_in_progress", False):
                    _update_cb(value, message)
                    self.lbl_model_status.configure(text=message, fg=self.C["accent_yellow"])
            self._event_queue.put(("model_load_complete", show))

        def _do_load():
            try:
                if model_type == "text":
                    # Import-time policy already decided whether custom text models may enter
                    # the catalog; runtime loading itself does not re-apply that restriction.
                    if _legacy_adapter_path:
                        if _legacy_adapter_format:
                            load_res = self._reload_legacy_learning(target_info, m_path, _legacy_adapter_path,
                                                                    _legacy_adapter_format, load_cancel)
                        else:
                            load_res = self._reload_legacy_mlx(target_info, m_path, _legacy_adapter_path, load_cancel)
                    else:
                        load_res = self.engine.load_model(target_info["name"], model_path=m_path, model_info=target_info)
                    if load_cancel.is_set() and load_res.get("status") == "loaded":
                        stopped = self.engine.unload_model()
                        load_res = ({"status": "cancelled"} if stopped.get("status") == "unloaded"
                                    else {"status": "error", "error": stopped.get("error") or "Runtime cleanup is incomplete. Use Retry unload."})
                elif model_type == "audio":
                    load_res = self.audio_engine.load_model(target_info, progress_callback=load_progress,
                                                           cancel_event=load_cancel)
                    if load_cancel.is_set() and load_res.get("status") == "loaded":
                        self.audio_engine.unload_model()
                        load_res = {"status": "cancelled"}
                else:
                    # Native dependencies are prepared on Load. Heavy image/video
                    # tensors remain lazy so only the current request owns them.
                    load_res = self.media_engine.prepare_model(target_info, progress_callback=load_progress,
                                                              cancel_event=load_cancel)
            except Exception as exc:
                load_res = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

            def _done():
                self._model_load_in_progress = False
                self._model_loading_tab_id = None
                self._model_loading_update = None
                self.engine._model_load_cancelled = None
                migrations = getattr(self, "_legacy_learning_migrations", None)
                if migrations is None:
                    migrations = self._legacy_learning_migrations = {}
                migration = load_res.get("learning_migration") or {}
                if migration.get("status") == "legacy_adapter_required":
                    migrations[load_tab_id] = {**migration, "model_name": target_info["name"], "model_path": str(m_path)}
                elif load_res.get("status") == "loaded":
                    migrations.pop(load_tab_id, None)
                if popup:
                    try:
                        popup.destroy()
                    except Exception:
                        pass

                if load_res.get("status") == "loaded":
                    prepared = load_res.get("model_info") or {}
                    for key in ("path", "model_path", "component_paths", "component_files"):
                        if key in prepared:
                            target_info[key] = prepared[key]
                    self.is_model_loaded = True
                    self._loaded_text_can_train = model_type == "text" and load_res.get("trainable") is True
                    self._active_memory_placement = dict(load_res.get("memory_placement") or {})
                    qwen4_vision = False
                    if target_info.get("qwen4_server"):
                        from core.gui_qwen4 import qwen4_image_available
                        qwen4_vision = qwen4_image_available(self.engine)
                        self.engine.active_input_modalities = {"text", "image"} if qwen4_vision else {"text"}
                    elif model_type == "text":
                        self.engine.active_input_modalities = set(
                            target_info.get("input_modalities") or ["text"]
                        )
                    self._sync_memory_watchdog(target_info)
                    label = "Audio Loaded" if model_type == "audio" else "Media Ready" if model_type != "text" else "Loaded"
                    if target_info.get("eagle4_server") or target_info.get("qwen4_server"):
                        label = "Connected"
                    self.lbl_model_status.configure(
                        text=f"● {label}: {target_info['short_name']}", fg=self.C["accent_green"]
                    )
                    migration = load_res.get("learning_migration") or {}
                    migration_note = load_res.get("legacy_import_note") or (
                        "An existing shared MLX adapter is available. Open Memory Explorer to select its original base and import it."
                        if migration.get("status") == "legacy_adapter_available" else ""
                    )
                    self._append_ai_message(
                        f"⚡ **{label}**: `{target_info['name']}` is ready."
                        + (f" Target: {target_info['eagle4_config'].target_model}. "
                           "Standard text inference only; Pro branches and training stay off for this connection."
                           if target_info.get("eagle4_server") else "")
                        + ((" Image input verified. Attach a JPEG, PNG or WebP."
                            if qwen4_vision else " Image input not verified; text only.")
                           + " This connection does not run Pro branches or weight training."
                           if target_info.get("qwen4_server") else "")
                        + (f"\n\n{migration_note}" if migration_note else "")
                        + (f"\n\n{self._active_memory_placement['message']}" if self._active_memory_placement.get("message") else ""),
                        studio_status=True,
                    )
                elif load_res.get("status") == "cancelled":
                    self.is_model_loaded = False
                    self._sync_memory_watchdog(force_stop=True)
                    self.lbl_model_status.configure(text=f"○ Setup cancelled ({target_info['short_name']})", fg=self.C["accent_yellow"])
                    self._append_ai_message("Model setup cancelled. Prepared files are kept for the next load.", studio_status=True)
                else:
                    self.is_model_loaded = False
                    self._sync_memory_watchdog(force_stop=True)
                    error = str(load_res.get("error") or load_res.get("message") or "Model could not be loaded.")
                    self.lbl_model_status.configure(
                        text=f"⚠ Load Failed ({target_info['short_name']})", fg=self.C["accent_red"]
                    )
                    self._append_ai_message(f"⚠️ **Load failed**: {error}", studio_status=True)
                    if migration.get("status") == "legacy_adapter_required":
                        self._append_ai_message("Your previous learned state is still saved. Open **Memory Explorer** "
                                                "and choose **Restore learned state…** on its original base model.", studio_status=True)

                backend = getattr(self.engine, "controller_backend", None)
                self._strata_unload_pending = bool(
                    not self.is_model_loaded
                    and ((is_strata and getattr(backend, "runtime", None) == "strata"
                          and getattr(backend, "_manager", None) is not None)
                         or (getattr(backend, "runtime", None) == "tensorfold_mlx" and tensorfold_platform()
                             and getattr(backend, "_process", None) is not None))
                )
                native = getattr(self.engine, "gguf_backend", None)
                self._native_unload_pending = bool(
                    not self.is_model_loaded and getattr(native, "runtime", None) == "prism_speculative"
                    and getattr(native, "_process", None) is not None
                )
                self._update_memory_hud_badge()
                self._update_model_action_buttons()
                self._update_resource_view_metrics()
                self._update_input_lock_state()
                refresh_context = getattr(self, "_refresh_context_model_note", None)
                if callable(refresh_context):
                    refresh_context()
                if is_sidecar:
                    self._update_telemetry()

            if asynchronous:
                self._event_queue.put(("model_load_complete", _done))
            else:
                _done()

        if asynchronous:
            threading.Thread(target=_do_load, daemon=True).start()
        else:
            _do_load()

    def _unload_strata_async(self, on_complete=None):
        """Drain the active owned native server without blocking Tk."""
        backend = getattr(self.engine, "controller_backend", None)
        backend_attribute = "controller_backend"
        pending_attribute = "_strata_unload_pending"
        runtime = getattr(backend, "runtime", None)
        is_tensorfold = runtime == "tensorfold_mlx" and tensorfold_platform()
        runtime_label = "TensorFold" if is_tensorfold else "Strata"
        if runtime != "strata" and not is_tensorfold:
            backend = getattr(self.engine, "gguf_backend", None)
            if getattr(backend, "runtime", None) != "prism_speculative":
                return False
            backend_attribute = "gguf_backend"
            pending_attribute = "_native_unload_pending"
            runtime_label = "Native"
        if getattr(self, "_model_load_in_progress", False):
            return True
        target_info = self.models_config[self.active_tab_id]
        self._model_load_in_progress = True
        self._model_unload_in_progress = True
        self._model_loading_update = None
        self._sync_memory_watchdog(force_stop=True)
        self.cancel_event.set()
        restart_archive = getattr(self, "chat_history", {}).get(self.active_tab_id)
        generation = getattr(self, "_generation_worker", None)
        save_before_cancel = (backend_attribute == "gguf_backend" and restart_archive is not None
            and getattr(backend, "_native_disk_prompt_cache_enabled", False)
            and not getattr(self, "is_generating", False)
            and not (generation is not None and generation.is_alive()))
        cancel_request = getattr(backend, "cancel_current_request", None) or getattr(backend, "cancel_generation", None)
        if callable(cancel_request) and not save_before_cancel:
            try:
                cancel_request()
            except Exception:
                # Owned unload still retries transport cancellation and cleanup.
                pass
        self.lbl_model_status.configure(
            text=f"⏳ Unloading {target_info['short_name']}…", fg=self.C["accent_yellow"],
        )

        def worker():
            try:
                # The UI guards model changes while this request is pending.
                # A replaced backend must never be unloaded by an older request.
                if save_before_cancel and getattr(self.engine, backend_attribute, None) is backend:
                    from core.native_restart_cache import save as save_restart_prefix
                    save_restart_prefix(backend, restart_archive)
                result = (self.engine.unload_model() if getattr(self.engine, backend_attribute, None) is backend
                          else {"status": "stale"})
            except Exception as exc:
                result = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

            def finish():
                self._model_load_in_progress = False
                self._model_unload_in_progress = False
                if result.get("status") == "stale":
                    return
                unloaded = result.get("status") == "unloaded"
                setattr(self, pending_attribute, not unloaded)
                # A partial stop cannot remain available for chat. Keep the
                # cleanup action visible until the owned runtime is gone.
                self.is_model_loaded = False
                self._sync_memory_watchdog(force_stop=True)
                if unloaded:
                    self.lbl_model_status.configure(
                        text=f"○ Unloaded ({target_info['short_name']})", fg=self.C["accent_yellow"],
                    )
                    self._append_ai_message(f"⏏ **Model Unloaded**: `{target_info['name']}`.", studio_status=True)
                else:
                    self.lbl_model_status.configure(text=f"⚠ {runtime_label} cleanup incomplete — Retry unload", fg=self.C["accent_red"])
                    error = str(result.get("error") or "The owned native runtime has not stopped.")
                    self._append_ai_message(f"⚠️ **Unload incomplete**: {error}\nUse **Retry unload** before loading another model.", studio_status=True)
                self._update_memory_hud_badge()
                self._update_model_action_buttons()
                self._update_resource_view_metrics()
                self._update_input_lock_state()
                self._update_telemetry()
                if unloaded and callable(on_complete) and not getattr(self, "_speed_close_requested", False):
                    on_complete()

            self._event_queue.put(("model_load_complete", finish))

        threading.Thread(target=worker, name="studio-native-unload", daemon=True).start()
        return True

    def _append_rendered_user_turn(self, text: str):
        self.chat_stream.insert("end", f"\n👤 You\n", "user_header")
        self.chat_stream.insert("end", text.strip(), "user_msg")

    def _append_rendered_ai_turn(self, text: str, display_thoughts=None, *, thought_durations=None, studio_status=False):
        from core.gui_thinking import render_segments, transcript_segments
        info = self.models_config[self.active_tab_id]
        self.chat_stream.insert("end", f"\n✦ {'Studio' if studio_status else info['short_name']}\n", "ai_header")
        durations = thought_durations if thought_durations is not None else [t.get("duration_s") for t in (display_thoughts or ())]
        render_segments(self, transcript_segments({"content": text, "display_thoughts": display_thoughts}), thought_durations=durations)

    def _learning_implementation_changed(self, previous):
        selected = getattr(self.settings, "learning_implementation", "legacy")
        self._bind_model_memory()
        histories = getattr(self, "_implementation_histories", {})
        histories[previous] = self.chat_history
        self._implementation_histories = histories
        cached = histories.get(selected, {})
        self.chat_history = {tab: self._open_tab_history(tab, cached.get(tab)) for tab in self.models_config}
        self._saved_context_snapshot = self.chat_history[self.active_tab_id].saved_context()
        self._show_transcript_page()

    def _open_tab_history(self, tab, cached=None):
        """Persist the complete visible history independently of the active prompt."""
        from core.context_memory import LegacyChatArchive
        implementation = getattr(self.settings, "learning_implementation", "legacy")
        archive_cls = ChatArchive
        if self.models_config[tab].get("model_type", "text") != "text":
            # Media conversations belong to the model, not a text learning mode.
            key = f"media:{tab}"
        elif implementation == "legacy":
            key = f"legacy:{tab}"
            archive_cls = LegacyChatArchive
        else:
            scope = getattr(self.engine, "learning_scope", None)
            key = tab if scope is None or scope.kind == "model" else f"{tab}:scope:{scope.scope_id}"
            if implementation == "hybrid":
                key = f"hybrid:{key}"
        if isinstance(cached, archive_cls) and cached.path == self.settings.database_path and cached.tab == key:
            return cached
        archive = archive_cls(self.settings.database_path, key)
        archive.recover_stream()
        # Migrate any still-live old list without duplicating an existing archive.
        if isinstance(cached, list) and cached and not archive:
            for turn in cached:
                archive.append(turn)
        return archive

    def _clear_media_previews(self):
        for state in getattr(self, "_generation_visuals", {}).values():
            state["active"] = False
            try:
                state["progress"].stop()
                state["frame"].destroy()
            except tk.TclError:
                pass
        self._generation_visuals = {}
        for state in getattr(self, "_tool_visuals", {}).values():
            try:
                state["frame"].destroy()
            except tk.TclError:
                pass
        self._tool_visuals = {}

    def _show_transcript_page(self, end=None, *, start=None):
        if getattr(self, "is_generating", False):
            return
        from core.gui_thinking import clear_display_state
        clear_display_state(self)
        self._clear_media_previews()
        self.chat_stream.configure(state="normal")
        self.chat_stream.delete("1.0", "end")
        self._chat_follow_tail = True
        self._render_tab_transcript(end=end, start=start)

    def _limit_rendered_transcript(self):
        if getattr(self.settings, "learning_implementation", "legacy") == "legacy":
            return
        if getattr(self, "is_generating", False) or not hasattr(self, "chat_history"):
            return
        history = self.chat_history.get(self.active_tab_id, [])
        if getattr(self, "_transcript_browsing", False) or not getattr(self, "_chat_follow_tail", True):
            return
        visible = len(history) - getattr(self, "_transcript_page_start", 0)
        count = self.chat_stream.count("1.0", "end", "chars")
        if visible > 100 or (count and count[0] > 240_000):
            self._show_transcript_page()
        elif hasattr(self, "history_page_label"):
            self._transcript_page_end = len(history)
            self.history_page_label.configure(text=(f"Messages {getattr(self, '_transcript_page_start', 0) + 1}–{len(history)} of {len(history)}"
                                                   if history else ""))
            self.history_newer_button.configure(state="disabled")

    def _render_tab_transcript(self, end=None, *, start=None):
        from core.chat_paging import transcript_page
        from core.context_memory import is_routine_studio_status
        history = self.chat_history[self.active_tab_id]
        if getattr(self.settings, "learning_implementation", "legacy") == "legacy":
            from types import SimpleNamespace
            page = SimpleNamespace(start=0, end=len(history), total=len(history), turns=history, previewed=False)
            if hasattr(self, "history_pager"):
                self.history_pager.pack_forget()
        else:
            page = transcript_page(history, end=end, start=start)
            if hasattr(self, "history_pager"):
                self.history_pager.pack(fill="x", before=self.chat_stream)
        self._transcript_page_start, self._transcript_page_end = page.start, page.end
        self._transcript_browsing = page.end < page.total
        if hasattr(self, "history_page_label"):
            self.history_page_label.configure(text=(f"Messages {page.start + 1}–{page.end} of {page.total}"
                + (" · Long messages previewed" if page.previewed else "")) if page.total else "")
            self.history_older_button.configure(state="normal" if page.start else "disabled")
            self.history_newer_button.configure(state="normal" if page.end < page.total else "disabled")
        if not history:
            self._send_welcome_messages()
        else:
            self.chat_stream.configure(state="normal")
            for item in page.turns:
                if item.get("media_context_only") or item.get("tool_context_only") or is_routine_studio_status(item):
                    continue  # Perception, tool data and routine lifecycle notices are not chat bubbles.
                if isinstance(item.get("tool_exchange"), dict):
                    exchange = item["tool_exchange"]
                    display = exchange.get("display") or {}
                    if display.get("content") or display.get("display_thoughts"):
                        self._append_rendered_ai_turn(display.get("content", ""), display.get("display_thoughts"))
                    self._append_tool_exchange(exchange)
                    self.chat_stream.configure(state="normal")
                    continue
                role = item.get("role")
                content = item.get("content", "")
                if role == "user":
                    self._append_rendered_user_turn(content)
                elif role == "assistant":
                    media = item.get("media")
                    if isinstance(media, dict) and media.get("kind") in {"image", "video", "audio"} and media.get("path"):
                        self._append_media_result(media["kind"], media["path"], media.get("title", ""), record=False)
                    else:
                        from core.tool_transcript import unexecuted_historical_call
                        unexecuted = unexecuted_historical_call(item)
                        if unexecuted:
                            before, exchange = unexecuted
                            self._append_rendered_ai_turn(before, item.get("display_thoughts"), thought_durations=item.get("display_thought_durations"))
                            self._append_tool_exchange(exchange)
                            self.chat_stream.configure(state="normal")
                        else:
                            self._append_rendered_ai_turn(content, item.get("display_thoughts"), thought_durations=item.get("display_thought_durations"), studio_status=item.get("studio_status", False))
            self.chat_stream.configure(state="disabled")
            self._scroll_chat_to_bottom()

    def _on_switch_model_tab(self, target_tab_id: str):
        if getattr(getattr(self, "agent_runtime", None), "busy", False):
            return
        worker = getattr(self, "_generation_worker", None)
        if (getattr(self, "is_generating", False) or (worker is not None and worker.is_alive())
                or getattr(self, "_model_load_in_progress", False)):
            # This is a core ownership rule, even if an optional toolbar fails
            # to install. The old worker cannot own a newly selected model.
            return
        learning = getattr(getattr(self, "engine", None), "awake_consolidator", None)
        if getattr(self, "_sleep_consolidating", False) or getattr(learning, "is_consolidating", False):
            return
        if getattr(getattr(self, "multimodal", None), "busy", False):
            self._append_ai_message("A media tool is using this model session. Finish or cancel it before switching or unloading.", studio_status=True)
            return
        if target_tab_id not in self.models_config:
            return
        runtime = getattr(getattr(self.engine, "controller_backend", None), "runtime", None)
        if ((runtime == "strata" or (runtime == "tensorfold_mlx" and tensorfold_platform()))
                and (self.is_model_loaded or getattr(self, "_strata_unload_pending", False))):
            self._unload_strata_async(on_complete=lambda: self._on_switch_model_tab(target_tab_id))
            return
        if (getattr(getattr(self.engine, "gguf_backend", None), "runtime", None) == "prism_speculative"
                and (self.is_model_loaded or getattr(self, "_native_unload_pending", False))):
            self._unload_strata_async(on_complete=lambda: self._on_switch_model_tab(target_tab_id))
            return
        # Do not rebind the tab, transcript or memory until the old owner has
        # actually released its model. A failed stop retains the original owner
        # and exposes a retry instead of hiding resident weights behind a new tab.
        self._sync_memory_watchdog(force_stop=True)
        try:
            for name in ("engine", "audio_engine", "media_engine"):
                owner = getattr(self, name, None)
                unload = getattr(owner, "unload_model", None)
                if not callable(unload):
                    continue
                result = unload()
                if isinstance(result, dict) and result.get("status") != "unloaded":
                    raise RuntimeError(result.get("error") or f"{name} has not released the previous model")
        except Exception as error:
            self._model_unload_pending = True
            self.is_model_loaded = False
            self.lbl_model_status.configure(text="⚠ Switch stopped — Retry unload", fg=self.C["accent_red"])
            self._update_model_action_buttons()
            self._update_input_lock_state()
            self._append_ai_message(f"⚠️ **Model switch stopped**: {error}. The original model and memory remain selected.", studio_status=True)
            return
        self._model_unload_pending = False
        self.is_model_loaded = False
        bind_memory = getattr(self, "_bind_model_memory", None)
        if callable(bind_memory):
            try:
                bind_memory(target_tab_id)
            except (OSError, ValueError, sqlite3.Error) as error:
                messagebox.showerror("Model memory", f"Could not open this model's memory: {error}", parent=self.root)
                self._update_model_action_buttons()
                self._update_input_lock_state()
                return
        queues = getattr(self, "_model_prompt_queues", {})
        queues[self.active_tab_id] = getattr(self, "prompt_queue", [])
        self._model_prompt_queues = queues
        self.prompt_queue = queues.setdefault(target_tab_id, [])
        if getattr(self, "agent_panel", None):
            self.agent_panel.reset()
        self.active_tab_id = target_tab_id
        remember_session_preferences(self, active_model=target_tab_id)
        self._generation_epoch = getattr(self, "_generation_epoch", 0) + 1
        self._chat_follow_tail = True
        update_queue = getattr(self, "_update_queue_ui", None)
        if callable(update_queue):
            update_queue()
        self._last_context_snapshot = None
        selected_archive = self.chat_history.get(target_tab_id)
        self._saved_context_snapshot = selected_archive.saved_context() if hasattr(selected_archive, "saved_context") else None
        target_info = self.models_config[target_tab_id]
        self._live_context_snapshot = None
        self._live_generation_snapshot = None
        model_type = str(target_info.get("model_type", "text") or "text").lower()
        m_path = target_info.get("model_path") or target_info.get("repo_id")

        if hasattr(self, "model_var"):
            self.model_var.set(target_info["short_name"])

        self._clear_media_previews()
        self.chat_stream.configure(state="normal")
        self.chat_stream.delete("1.0", "end")
        from core.gui_thinking import clear_display_state
        if hasattr(self.chat_stream, "winfo_children"):
            clear_display_state(self)

        if self.active_tab_id not in self.chat_history:
            self.chat_history[self.active_tab_id] = self._open_tab_history(self.active_tab_id)

        self._render_tab_transcript()

        self.chat_stream.configure(state="disabled")
        self._scroll_chat_to_bottom()

        repo_id = str(target_info.get("repo_id") or "")
        cached = self._model_is_cached(target_info)

        load_text_after_switch = False
        load_audio_after_switch = False
        if target_info.get("eagle4_server"):
            self.is_model_loaded = False
            self.lbl_model_status.configure(text="EAGLE-4 server disconnected. Configure, then Connect.",
                                            fg=self.C["accent_cyan"])
        elif target_info.get("qwen4_server"):
            self.is_model_loaded = False
            self.lbl_model_status.configure(text="Qwen4 server disconnected. Configure, then Connect.",
                                            fg=self.C["accent_cyan"])
        elif model_type == "text":
            # Custom model format and exact source are inspected during import.
            # Reuse the loader's worker thread so automatic calibration cannot
            # block Tk, progress updates, or cancellation when switching tabs.
            self.is_model_loaded = False
            load_text_after_switch = bool(cached or (m_path and os.path.exists(m_path)))
            self.lbl_model_status.configure(
                text=(f"⚡ Ready to Load ({target_info['short_name']})" if load_text_after_switch
                      else f"○ Not Downloaded ({target_info['short_name']})"),
                fg=self.C["accent_cyan"] if load_text_after_switch else self.C["accent_yellow"],
            )
        elif model_type == "audio":
            self.is_model_loaded = False
            load_audio_after_switch = bool(cached)
            self.lbl_model_status.configure(
                text=(f"⚡ Ready to Load ({target_info['short_name']})" if cached
                      else f"○ Not Downloaded ({target_info['short_name']})"),
                fg=self.C["accent_cyan"] if cached else self.C["accent_yellow"],
            )
        else:
            # Image/video runtimes load lazily at generation time. Cached means ready,
            # never "loaded into Pro".
            self.is_model_loaded = bool(cached)
            self.lbl_model_status.configure(
                text=(
                    f"● Media Ready: {target_info['short_name']}"
                    if cached else f"○ Not Downloaded ({target_info['short_name']})"
                ),
                fg=self.C["accent_green"] if cached else self.C["accent_yellow"],
            )

        self._sync_memory_watchdog(target_info)
        self._update_memory_hud_badge()
        self._update_model_action_buttons()
        total_p = (target_info.get("raw_params") or 0) + (
            self.synapses_learned_count if model_type == "text" else 0
        )
        param_str = format_parameter_count(total_p) if target_info.get("raw_params") else "—"
        self.lbl_params.configure(text=f"🧠 {param_str} Total Params")
        if hasattr(self, "lbl_model_speed_params"):
            self.lbl_model_speed_params.configure(
                text=f"{target_info.get('est_speed', '⚡ Auto')} • {target_info.get('base_params', '—')}"
            )
        self._update_resource_view_metrics()
        self._update_input_lock_state()
        refresh_context = getattr(self, "_refresh_context_model_note", None)
        if callable(refresh_context):
            refresh_context()
        refresh_telemetry = getattr(self, "_update_telemetry", None)
        if callable(refresh_telemetry):
            refresh_telemetry()

        if load_text_after_switch or load_audio_after_switch:
            # A registered local artifact can be present without a matching HF
            # cache entry. Switching never starts a new download implicitly.
            self._on_toggle_load_unload(_skip_download=True)

    def _on_reset_chat_confirm(self):
        confirm = messagebox.askyesno("Clear Chat", "Are you sure you want to clear this conversation stream?\n\nThis cannot be undone.")
        if confirm:
            self._on_clear_chat()

    def _on_export_chat_button(self):
        ok, res = self.tools.execute_tool("export_chat_history", {"filename": "chat_history_export.md"})
        if ok:
            self._append_ai_message(f"💾 **Chat History Exported**: Saved to `{os.path.abspath('chat_history_export.md')}`.")
            messagebox.showinfo("Chat Exported", f"Chat history saved to:\n{os.path.abspath('chat_history_export.md')}")
        else:
            self._append_ai_message("⚠️ Could not export chat history.")

    def _on_export_full_transcript(self):
        from core.chat_paging import export_transcript
        path = filedialog.asksaveasfilename(title="Export complete conversation", defaultextension=".md",
                                           initialfile="chat_history_export.md", filetypes=[("Markdown", "*.md")])
        if path:
            try:
                export_transcript(self.chat_history.get(self.active_tab_id, []), path)
                messagebox.showinfo("Chat Exported", f"Complete conversation saved to:\n{path}")
            except OSError as error:
                messagebox.showerror("Chat Export", str(error))

    def _on_memory_pressure_emergency(self, status: Dict[str, Any]):
        if not self._memory_limit_enabled or not self.is_model_loaded:
            return
        process_gb = float(status.get("process_rss_gb", 0.0) or 0.0)
        cap = float(self._memory_limit_gb)
        model = getattr(self, "models_config", {}).get(getattr(self, "active_tab_id", None), {})
        cap_reached = process_gb >= cap and model.get("model_type", "text") == "text"
        critical = status.get("used_percent", 0.0) >= 99.0 and status.get("free_gb", 1.0) < 0.10
        # While a Bonsai SYCL guard is active, it owns cap-based routing and
        # the separate hard 25 MiB emergency stop. The GUI must not impose
        # another free-RAM threshold or race the native worker replacement.
        native = getattr(self.engine, "gguf_backend", None)
        native_guard = getattr(native, "_sycl_guard_thread", None)
        if (cap_reached or critical) and getattr(native, "publisher_chat_template", False) is True:
            from core.bonsai_native_runtime import is_managed_auto_sycl_server
            if (getattr(native, "_compact_text_only", False) or is_managed_auto_sycl_server(native.server_path)) and (
                    getattr(native, "_sycl_memory_pressure", False) or (native_guard and native_guard.is_alive())):
                return
        if cap_reached or critical:
            from core.memory_watchdog import cancel_generation_contexts
            stopping = cancel_generation_contexts()
            agents = getattr(self, "agent_runtime", None)
            if agents is not None:
                agents.stop()
            if getattr(self, "is_generating", False):
                self.cancel_event.set()
        runtime = getattr(getattr(self.engine, "controller_backend", None), "runtime", None)
        if ((runtime == "strata" or (runtime == "tensorfold_mlx" and tensorfold_platform()))
                or getattr(getattr(self.engine, "gguf_backend", None), "runtime", None) == "prism_speculative"):
            # The external native process is counted by the owned-PID provider.
            # Honor the user's enabled cap while allowing cancellation to unblock
            # an active HTTP request before the background unload takes its lock.
            if cap_reached or critical:
                if not getattr(self, "_model_unload_in_progress", False):
                    reason = (f"Studio and its native runtime reached the {cap:.1f} GiB RAM limit ({process_gb:.1f} GiB)."
                              if cap_reached else "The system reached critical RAM pressure.")
                    self._append_ai_message(f"🛡️ {reason} Stopping the owned native runtime; prepared model files are kept.", studio_status=True)
                self._unload_strata_async()
            return
        # Proactively trim transient caches without unloading active model
        SystemMemoryWatchdog.reclaim_process_memory()
        self._update_memory_hud_badge()

        # Allow native iterators to release private KV before unloading shared weights.
        if cap_reached or critical:
            worker = getattr(self, "_generation_worker", None)
            if (stopping or getattr(agents, "busy", False) or getattr(self, "is_generating", False)
                    or (worker and worker.is_alive())):
                return
            active_type = str(model.get("model_type", "text") or "text").lower()
            try:
                if active_type == "text":
                    self.engine.unload_model()
                elif active_type == "audio":
                    self.audio_engine.unload_model()
                else:
                    self.media_engine.unload_model()
            except Exception:
                pass
            self.is_model_loaded = False
            self._sync_memory_watchdog(force_stop=True)
            self.lbl_model_status.configure(text="⚠️ Standby (Memory Pressure)", fg=self.C["accent_yellow"])
            self._update_memory_hud_badge()
            self._update_model_action_buttons()
            self._update_input_lock_state()
            self._update_resource_view_metrics()
            reason = (f"AI RAM reached the {cap:.1f} GiB limit ({process_gb:.1f} GiB)."
                      if cap_reached else "The system reached critical RAM pressure.")
            self._append_ai_message(f"🛡️ {reason} Model placed on standby.", studio_status=True)

    def _on_remove_workspace_folder(self):
        self.workspace_dir = None
        self.tools.set_workspace_dir(None)
        self.lbl_workspace.configure(text="📁 + Add Folder")
        if hasattr(self, "btn_remove_folder") and self.btn_remove_folder.winfo_ismapped():
            self.btn_remove_folder.pack_forget()
        self._update_resource_view_metrics()
        self._append_ai_message("✓ Workspace folder removed (no local folder selected).", studio_status=True)

    def _on_select_workspace_folder(self):
        chosen = filedialog.askdirectory(
            initialdir=self.workspace_dir or os.getcwd(),
            title="Select Workspace Folder for AI Coding & Tool Access"
        )
        if chosen:
            self.workspace_dir = os.path.abspath(chosen)
            self.tools.set_workspace_dir(self.workspace_dir)
            disp = os.path.basename(self.workspace_dir) or self.workspace_dir
            self.lbl_workspace.configure(text=f"📁 {disp}")
            if hasattr(self, "btn_remove_folder") and not self.btn_remove_folder.winfo_ismapped():
                self.btn_remove_folder.pack(side="left", padx=(2, 0))
            self._update_resource_view_metrics()
            self._append_ai_message(f"✓ Workspace folder set to: `{self.workspace_dir}`", studio_status=True)

    # ─────────────────────────────────────────────────────
    #  RICH TEXT & MARKDOWN FORMATTING RENDERER
    # ─────────────────────────────────────────────────────
    def _scroll_chat_to_bottom(self, *, force=False):
        from core.gui_chat_scroll import follow_chat_tail
        follow_chat_tail(self, force=force)

    def _render_styled_markdown(self, raw_text: str):
        lines = raw_text.splitlines()

        for line in lines:
            trimmed = line.strip()

            if trimmed in ("---", "***", "___", "------", "===="):
                self.chat_stream.insert("end", "  " + "─" * 40 + "\n\n", "separator")
                continue

            if trimmed.startswith("#### "):
                self._insert_inline_tokens(trimmed[5:], base_tag="md_h3")
                self.chat_stream.insert("end", "\n")
            elif trimmed.startswith("### "):
                self._insert_inline_tokens(trimmed[4:], base_tag="md_h3")
                self.chat_stream.insert("end", "\n")
            elif trimmed.startswith("## "):
                self._insert_inline_tokens(trimmed[3:], base_tag="md_h2")
                self.chat_stream.insert("end", "\n")
            elif trimmed.startswith("# "):
                self._insert_inline_tokens(trimmed[2:], base_tag="md_h1")
                self.chat_stream.insert("end", "\n")
            elif trimmed.startswith("> "):
                self.chat_stream.insert("end", "  ▎ ", "md_bullet")
                self._insert_inline_tokens(trimmed[2:], base_tag="md_quote")
                self.chat_stream.insert("end", "\n")
            elif trimmed.startswith(("- ", "* ", "+ ", "• ")):
                bullet_content = trimmed[2:]
                self.chat_stream.insert("end", "  • ", "md_bullet")
                self._insert_inline_tokens(bullet_content, base_tag="ai_msg")
                self.chat_stream.insert("end", "\n")
            elif trimmed.startswith("  - ") or trimmed.startswith("  * ") or trimmed.startswith("  + ") or trimmed.startswith("  • "):
                bullet_content = trimmed.lstrip(" -+*•")
                self.chat_stream.insert("end", "    ◦ ", "md_bullet")
                self._insert_inline_tokens(bullet_content, base_tag="ai_msg")
                self.chat_stream.insert("end", "\n")
            elif re.match(r"^\d+\.\s", trimmed):
                match = re.match(r"^(\d+)\.\s(.*)", trimmed)
                if match:
                    num, content = match.group(1), match.group(2)
                    self.chat_stream.insert("end", f"  {num}. ", "md_bullet")
                    self._insert_inline_tokens(content, base_tag="ai_msg")
                    self.chat_stream.insert("end", "\n")
            else:
                if trimmed:
                    self._insert_inline_tokens(line, base_tag="ai_msg")
                    self.chat_stream.insert("end", "\n")
                else:
                    self.chat_stream.insert("end", "\n")

    def _insert_inline_tokens(self, text: str, base_tag: str = "ai_msg"):
        token_pattern = re.compile(
            r"(\*\*\*(?:[^*]|\*(?!\*\*))+\*\*\*|"
            r"___(?:[^_]|_(?!__))___|"
            r"\*\*(?:[^*]|\*(?!\*))+\*\*|"
            r"__(?:[^_]|_(?!_))+__|"
            r"`[^`]+`|"
            r"~~[^~]+~~|"
            r"\*(?:[^*]|\*(?!\*))+\*|"
            r"_(?:[^_]|_(?!_))+_)"
        )
        parts = token_pattern.split(text)

        for part in parts:
            if not part:
                continue
            if part.startswith("`") and part.endswith("`") and len(part) >= 2:
                self.chat_stream.insert("end", f" {part[1:-1]} ", "md_inline_code")
            elif (part.startswith("***") and part.endswith("***") and len(part) >= 6) or (part.startswith("___") and part.endswith("___") and len(part) >= 6):
                self.chat_stream.insert("end", part[3:-3], "md_bold_italic")
            elif (part.startswith("**") and part.endswith("**") and len(part) >= 4) or (part.startswith("__") and part.endswith("__") and len(part) >= 4):
                self.chat_stream.insert("end", part[2:-2], "md_bold")
            elif (part.startswith("*") and part.endswith("*") and len(part) >= 2) or (part.startswith("_") and part.endswith("_") and len(part) >= 2):
                self.chat_stream.insert("end", part[1:-1], "md_italic")
            elif part.startswith("~~") and part.endswith("~~") and len(part) >= 4:
                self.chat_stream.insert("end", part[2:-2], "md_italic")
            else:
                self.chat_stream.insert("end", part, base_tag)

    # ─────────────────────────────────────────────────────
    #  MESSAGING & INFERENCE PIPELINE
    # ─────────────────────────────────────────────────────
    def _send_welcome_messages(self):
        self.chat_stream.configure(state="normal")
        info = self.models_config[self.active_tab_id]
        self.chat_stream.insert("end", f"✦ {info['name']}  •  {datetime.now().strftime('%H:%M')}\n\n", "ai_header")
        raw_params = info.get("raw_params")
        parameter_note = f" ({format_parameter_count(raw_params)} Parameters)" if raw_params else ""
        welcome_text = (
            f"Smart AI Studio ready to assist with autonomous reasoning, coding, and tool execution.\n\n"
            f"• **Active Model**: {info['name']}{parameter_note}\n"
            f"• **Custom Models**: Click **'➕ Import Model'** in the top bar to add your own local or HuggingFace models.\n"
            f"• **Live Steer**: Press `⌘+Enter` (or `Ctrl+Enter`) to steer the model while typing.\n"
        )
        if info.get("controller_runtime") == "strata":
            welcome_text += (
                f"\n• **Strata setup**: {info['storage_note']}\n"
                f"• **Memory**: {info['memory_note']}\n"
                "• **Capabilities**: Text inference only. Learn, weight consolidation and the training evaluation suite "
                "require a trainable model. Use **Install & Load** to prepare this model.\n"
            )
        self._render_styled_markdown(welcome_text)
        self.chat_stream.configure(state="disabled")
        self._scroll_chat_to_bottom()

    def _append_user_message(self, text: str):
        self._chat_follow_tail = True
        if getattr(self, "_transcript_browsing", False):
            self._show_transcript_page()
        if hasattr(self, "chat_history") and self.active_tab_id in self.chat_history:
            self.chat_history[self.active_tab_id].append({"role": "user", "content": text})
        self.chat_stream.configure(state="normal")
        # Add stylish turn divider between turns
        self.chat_stream.insert("end", "\n" + "─" * 72 + "\n\n", "turn_divider")
        self.chat_stream.insert("end", f"👤 You  •  {datetime.now().strftime('%H:%M')}\n", "user_header")
        self.chat_stream.insert("end", text.strip(), "user_msg")
        self.chat_stream.configure(state="disabled")
        self._scroll_chat_to_bottom()

        self._limit_rendered_transcript()

    def _append_steer_directive(self, steer_text: str):
        self.chat_stream.configure(state="normal")
        self.chat_stream.insert("end", f"\n🎯 Live Steer Directive  •  {datetime.now().strftime('%H:%M')}\n", "steer_header")
        self.chat_stream.insert("end", f"Steered: \"{steer_text.strip()}\"", "steer_msg")
        self.chat_stream.insert("end", "\n\n")
        self.chat_stream.configure(state="disabled")
        self._scroll_chat_to_bottom()

    def _append_queued_message(self, text: str, pos: int):
        self.chat_stream.configure(state="normal")
        self.chat_stream.insert("end", f"\n📋 Queued Task (#{pos})  •  {datetime.now().strftime('%H:%M')}\n", "queue_header")
        self.chat_stream.insert("end", f"\"{text.strip()}\" (will execute automatically after current task)", "queue_msg")
        self.chat_stream.insert("end", "\n\n")
        self.chat_stream.configure(state="disabled")
        self._scroll_chat_to_bottom()

    def _create_generation_visual(self, visual_id: str, kind: str, title: str):
        """Show actual backend progress until a real media preview is available."""
        if visual_id in self._generation_visuals:
            return
        self.chat_stream.configure(state="normal")
        self.chat_stream.insert("end", f"\n✦ {title}  •  {datetime.now().strftime('%H:%M')}\n", "ai_header")
        frame = tk.Frame(self.chat_stream, bg=self.C["bg_card"], padx=12, pady=10)
        status = tk.Label(frame, text="Loading model…", font=_chat_font(_FONT_TINY_BOLD),
                          bg=self.C["bg_card"], fg=self.C["text_muted"], anchor="w")
        status.pack(fill="x")
        progress = ttk.Progressbar(frame, mode="indeterminate", length=520)
        progress.pack(fill="x", pady=(8, 0))
        progress.start(18)
        self.chat_stream.window_create("end", window=frame)
        self.chat_stream.insert("end", "\n\n")
        self.chat_stream.configure(state="disabled")
        self._generation_visuals[visual_id] = {
            "kind": kind, "frame": frame, "status": status, "progress": progress,
            "active": True, "title": title, "preview": None, "preview_label": None,
        }
        self._scroll_chat_to_bottom()

    def _update_generation_visual(self, visual_id: str, progress: float, status_text: str = ""):
        state = self._generation_visuals.get(visual_id)
        if not state or not state.get("active"):
            return
        if status_text:
            state["status"].configure(text=status_text, fg=self.C["text_muted"])
        # Loading has no honest percentage. Denoising callbacks provide real steps.
        if any(word in status_text.casefold() for word in ("denois", "step", "generating image", "generating video", "encoding")):
            bar = state["progress"]
            bar.stop()
            bar.configure(mode="determinate", value=100 * max(0.0, min(1.0, float(progress))))

    def _update_generation_preview(self, visual_id: str, payload):
        state = self._generation_visuals.get(visual_id)
        if not state or not state.get("active") or not isinstance(payload, dict):
            return
        from core.gui_media import fit_size, waveform_points
        from PIL import Image, ImageTk
        preview = state.get("preview")
        if payload.get("image") is not None:
            picture = payload["image"]
            if not isinstance(picture, Image.Image):
                return
            if preview is None or not isinstance(preview, tk.Label):
                if preview is not None:
                    preview.destroy()
                preview = tk.Label(state["frame"], bg=self.C["bg_chat"])
                preview.pack(fill="both", before=state["status"], pady=(0, 8))
                state["preview"] = preview
            bounds = (min(880, max(320, self.chat_stream.winfo_width() - 60)), 560)
            state["preview_photo"] = ImageTk.PhotoImage(
                picture.resize(fit_size(picture.size, bounds, allow_upscale=True), Image.Resampling.LANCZOS), master=preview)
            preview.configure(image=state["preview_photo"])
        elif payload.get("samples") is not None:
            if preview is None or not isinstance(preview, tk.Canvas):
                if preview is not None:
                    preview.destroy()
                preview = tk.Canvas(state["frame"], width=700, height=150,
                                    bg=self.C["bg_chat"], highlightthickness=0)
                preview.pack(fill="x", before=state["status"], pady=(0, 8))
                state["preview"] = preview
            preview.delete("all")
            for points in waveform_points(payload["samples"], 700, 150):
                preview.create_line(*points, fill=self.C["accent_cyan"], width=2)
        if payload.get("label"):
            preview_label = state.get("preview_label")
            if preview_label is None:
                preview_label = tk.Label(state["frame"], bg=self.C["bg_card"], fg=self.C["text_muted"],
                                         font=_chat_font(_FONT_TINY_BOLD), anchor="w")
                preview_label.pack(fill="x", before=state["status"], pady=(0, 6))
                state["preview_label"] = preview_label
            preview_label.configure(text=payload["label"])
        self._scroll_chat_to_bottom()

    def _finish_generation_visual(self, visual_id: str, success: bool, status_text: str):
        state = self._generation_visuals.get(visual_id)
        if not state:
            return
        state["active"] = False
        state["progress"].stop()
        state["progress"].pack_forget()
        if success and state.get("preview_label") is not None:
            state["preview_label"].destroy()
            state["preview_label"] = None
        state["status"].configure(text=status_text,
                                  fg=self.C["accent_green"] if success else self.C["accent_red"])
        self._scroll_chat_to_bottom()

    def _append_media_result(self, kind: str, path: str, title: str = "", *, visual_id=None, record=True):
        from core.gui_media import MediaPreview
        from pathlib import Path
        source = Path(path).expanduser().resolve()
        if not source.is_file() or not source.stat().st_size:
            message = "The media file is no longer available. Generate it again or restore the original file."
            if visual_id:
                self._finish_generation_visual(visual_id, False, message)
            elif record:
                self._append_ai_message(message, studio_status=True)
            else:
                self._append_rendered_ai_turn(message)
            return
        title = title or kind.title()
        state = self._generation_visuals.get(visual_id) if visual_id else None
        if state is None:
            visual_id = visual_id or f"media_{time.time_ns()}"
            self._create_generation_visual(visual_id, kind, title)
            state = self._generation_visuals[visual_id]
        if record and state.get("completed_path") == str(source):
            return  # Early delivery and final tool acknowledgement share one card.
        self._finish_generation_visual(visual_id, True, f"✓ {kind.title()} complete")
        if state.get("preview") is not None:
            state["preview"].destroy()
            state["preview"] = None
        try:
            width = min(768, max(256, round(0.8 * (self.chat_stream.winfo_width() - 60))))
            preview = MediaPreview(state["frame"], source, kind, self.C, bounds=(width, 512), waveform_height=120)
            preview.pack(fill="both", before=state["status"], pady=(0, 8))
            state["preview"] = preview
        except Exception as error:
            state["status"].configure(text=f"Preview could not open: {error}", fg=self.C["accent_red"])
            from core.gui_media import open_media_file
            tk.Button(state["frame"], text="Open original", command=lambda: open_media_file(source)).pack(anchor="w")
        state["completed_path"] = str(source)
        if record and hasattr(self, "chat_history"):
            self.chat_history[self.active_tab_id].append({
                "role": "assistant", "content": f"Generated {kind}: {source}",
                "media": {"kind": kind, "path": str(source), "title": title},
            })
        self._scroll_chat_to_bottom()

    def _append_ai_message(
        self,
        text: str,
        thinking_text: Optional[str] = None,
        thinking_tokens: int = 0,
        duration_s: Optional[float] = None,
        tok_per_sec: float = 0.0,
        *, studio_status: bool = False,
    ):
        from core.context_memory import is_routine_studio_status
        if studio_status and is_routine_studio_status(
                {"role": "assistant", "content": text, "studio_status": True}):
            return  # Toolbar/generation card already displays real lifecycle state.
        from core.gui_thinking import reasoning_segments, render_segments, transcript_payload
        segments = reasoning_segments(text)
        if thinking_text:
            segments.insert(0, (True, thinking_text))
        is_warning = "weights are not currently loaded" in text or "Click '⬇️ Download" in text
        if not is_warning and hasattr(self, "chat_history") and self.active_tab_id in self.chat_history:
            payload = transcript_payload(segments, thought_durations=[duration_s for is_thought, _ in segments if is_thought])
            if studio_status:
                payload["studio_status"] = True
            self.chat_history[self.active_tab_id].append(payload)

        self.chat_stream.configure(state="normal")
        info = self.models_config[self.active_tab_id]
        self.chat_stream.insert("end", f"\n✦ {'Studio' if studio_status else info['short_name']}  •  {datetime.now().strftime('%H:%M')}\n", "ai_header")

        first_thought = f"think_{self._think_counter + 1}"
        render_segments(self, segments, duration_s=duration_s, open_canvas=True)
        if thinking_text and first_thought in self.thinking_meta:
            from core.gui_thinking import update_thought
            self.thinking_meta[first_thought].update(
                tokens=thinking_tokens if type(thinking_tokens) is int and thinking_tokens > 0 else None,
                speed_str=f" • {tok_per_sec:.1f} tok/s" if tok_per_sec > 0 else "",
            )
            update_thought(self, first_thought)

        self.chat_stream.configure(state="disabled")
        self._scroll_chat_to_bottom()

    def _on_copy_code_snippet(self, code_id: str):
        if code_id in self.code_snippets:
            self.root.clipboard_clear()
            self.root.clipboard_append(self.code_snippets[code_id])
            messagebox.showinfo("Copied", "Code snippet copied to clipboard.")

    def _on_open_snippet_in_canvas(self, code_id: str):
        if code_id in self.code_snippets:
            self._open_in_canvas(self.code_snippets[code_id])

    def _collapse_completed_stream_thinking(self, stream_mark, live_ids, elapsed_s):
        """Close finished reasoning immediately; retain a clickable full transcript.

        Called on the Tk thread after inserting streamed text. A complete
        </think> is necessary: split tags or unfinished thought stay visible
        until the producer actually closes the reasoning section.
        """
        stream = self.chat_stream
        cursor = stream_mark
        while True:
            start = stream.search("<think>", cursor, stopindex="end-1c", exact=True)
            if not start:
                return
            stop = stream.search("</think>", f"{start}+7c", stopindex="end-1c", exact=True)
            if not stop:
                return
            content = stream.get(f"{start}+7c", stop).strip()
            end = stream.index(f"{stop}+8c")
            stream.delete(start, end)
            if not content:
                cursor = start
                continue
            self._think_counter += 1
            tid = f"think_{self._think_counter}"
            self.thinking_cache[tid] = content
            self.thinking_expanded[tid] = False
            self.thinking_meta[tid] = {"duration_s": float(elapsed_s), "tokens": None, "speed_str": ""}
            live_ids.append(tid)
            tag = f"tag_btn_{tid}"
            pill = f"  ▶ 💭 Thought for {elapsed_s:.1f}s [Click to Expand]  "
            # Insert both pieces at the original boundary, newline first. Tk's
            # character indexing of emoji can run into the following answer.
            stream.insert(start, "\n")
            stream.insert(start, pill, ("think_dropdown_btn", tag))
            stream.tag_bind(tag, "<Button-1>", lambda event, thought_id=tid: self._on_toggle_thinking_dropdown(thought_id))
            cursor = stream.index(stream.tag_ranges(tag)[1])

    def _on_toggle_thinking_dropdown(self, think_id: str):
        if think_id not in self.thinking_cache:
            return

        if "stream" in self.thinking_meta.get(think_id, {}):
            from core.gui_thinking import update_thought
            stream = self.thinking_meta[think_id]["stream"]
            stream.configure(state="normal")
            self.thinking_expanded[think_id] = not self.thinking_expanded.get(think_id, False)
            update_thought(self, think_id)
            stream.configure(state="disabled")
            return

        is_exp = self.thinking_expanded.get(think_id, False)
        self.thinking_expanded[think_id] = not is_exp
        content = self.thinking_cache[think_id]
        meta = self.thinking_meta.get(think_id, {})
        duration_s = meta.get("duration_s")
        t_toks = meta.get("tokens")
        token_hint = f" ({t_toks} tokens)" if type(t_toks) is int and t_toks >= 0 else ""
        speed_str = meta.get("speed_str", "")

        self.chat_stream.configure(state="normal")
        btn_tag = f"tag_btn_{think_id}"
        body_tag = f"tag_body_{think_id}"

        # 1. Update button arrow and label
        btn_ranges = self.chat_stream.tag_ranges(btn_tag)
        if btn_ranges:
            arrow = "▼" if not is_exp else "▶"
            action_lbl = "[Click to Collapse]" if not is_exp else "[Click to Expand]"
            from core.gui_thinking import thought_title
            title = "Thinking…" if meta.get("live") else thought_title(duration_s)
            new_btn_text = f"  {arrow} 💭 {title}{token_hint}{speed_str} {action_lbl}  "
            start_pos = btn_ranges[0]
            self.chat_stream.delete(btn_ranges[0], btn_ranges[1])
            self.chat_stream.insert(start_pos, new_btn_text, ("think_dropdown_btn", btn_tag))

        # 2. Toggle reasoning body
        if not is_exp:
            btn_ranges = self.chat_stream.tag_ranges(btn_tag)
            if btn_ranges:
                insert_idx = self.chat_stream.index(f"{btn_ranges[1]}+1c")
            else:
                insert_idx = "end"
            body_text = f"\n💭 Chain-of-Thought Reasoning:\n{content.strip()}\n"
            self.chat_stream.insert(insert_idx, body_text, ("think_body", body_tag))
        else:
            body_ranges = self.chat_stream.tag_ranges(body_tag)
            if body_ranges:
                self.chat_stream.delete(body_ranges[0], body_ranges[1])

        self.chat_stream.configure(state="disabled")

    def _append_media_tool_result(self, result):
        from core.gui_media import media_artifacts
        if isinstance(result, str):
            try:
                result = json.loads(result)
            except (TypeError, ValueError):
                self._append_ai_message(result)
                return
        if not isinstance(result, dict):
            self._append_ai_message("⚠️ Media generation returned an invalid result.", studio_status=True)
            return
        records = media_artifacts(result)
        for record in records:
            self._append_media_result(record["kind"], record["path"],
                                      str(record.get("title") or record.get("model_id") or ""),
                                      visual_id=record.get("visual_id"),
                                      record=not record.get("_archive_recorded", False))
        if not records or result.get("status") not in {"success", None}:
            message = result.get("error") or result.get("reason") or "Media generation did not produce an output file."
            self._append_ai_message("⚠️ " + str(message), studio_status=True)

    def _append_tool_exchange(self, exchange):
        from core.gui_tool_calls import append_tool_card
        if not hasattr(self, "_tool_visuals"):
            self._tool_visuals = {}
        self.chat_stream.configure(state="normal")
        button = append_tool_card(self.chat_stream, exchange)
        self._tool_visuals[str(button)] = {"frame": button}
        self.chat_stream.configure(state="disabled")
        self._scroll_chat_to_bottom()

    def _append_tool_call(self, tool_name: str, args_str: str, result_str: str):
        from core.gui_media import MEDIA_GENERATION_TOOLS
        if tool_name in MEDIA_GENERATION_TOOLS:
            self._append_media_tool_result(result_str)
            return
        self.chat_stream.configure(state="normal")
        self.chat_stream.insert("end", f"  ⚙️ Tool Execution: {tool_name}({args_str})  ", "tool_pill")
        self.chat_stream.insert("end", "\n")
        if len(result_str) <= 1200:
            out_display = result_str
        elif tool_name in {"python_sandbox", "python_exec", "python"}:
            # Python appends stderr/tracebacks after stdout. Keep their tail
            # visible even when the script printed more than the preview budget.
            notice = "\n... [Output truncated; showing start and final diagnostics] ...\n"
            tail_size = 1200 - 400 - len(notice)
            out_display = result_str[:400] + notice + result_str[-tail_size:]
        else:
            out_display = result_str[:1200] + "... [Output Truncated]"
        self.chat_stream.insert("end", out_display.strip(), "tool_output")
        self.chat_stream.insert("end", "\n\n")
        self.chat_stream.configure(state="disabled")
        self._scroll_chat_to_bottom()

    # ─────────────────────────────────────────────────────
    #  STEER & QUEUE PIPELINE
    # ─────────────────────────────────────────────────────
    def _on_steer_shortcut(self, event=None):
        self._on_steer_button_pressed()
        return "break"

    def _on_steer_button_pressed(self):
        steer_text = self.txt_input.get("1.0", "end").strip()
        if self._placeholder_active or not steer_text:
            return

        self.txt_input.delete("1.0", "end")
        self._recompute_input_height(is_focused=True)

        if getattr(getattr(self, "agent_runtime", None), "main_running", False):
            self.agent_runtime.steer("main", steer_text)
            return
        self._pending_steer = steer_text
        if self.is_generating:
            self._append_steer_directive(steer_text)
            self.cancel_event.set()
            self.root.after(150, lambda: self._execute_steered_generation(steer_text))
        else:
            self._append_user_message(f"🎯 [Steer Directive]: {steer_text}")
            self._execute_steered_generation(steer_text)

    def _execute_steered_generation(self, steer_directive: str):
        if getattr(self, "_pending_steer", None) != steer_directive:
            return  # A newer steer superseded this scheduled handoff.
        worker = getattr(self, "_generation_worker", None)
        if worker is not None and worker.is_alive():
            # Do not clear the old request's cancel flag after an arbitrary
            # delay. Wait for its owned generation/tool cleanup to finish.
            self.root.after(50, lambda: self._execute_steered_generation(steer_directive))
            return
        self._pending_steer = None
        self._set_generating_state(True)
        steered_prompt = f"[Live Steering Directive: {steer_directive}]\nPlease follow this directive directly."
        use_pro = bool(getattr(self, "pro_branches_var", None) and self.pro_branches_var.get())
        self._generation_worker = threading.Thread(target=self._process_message_thread,
                         args=(steered_prompt, steer_directive, None, None, use_pro, True),
                         daemon=True)
        self._generation_worker.start()

    def _on_enter_pressed(self, event):
        if not (event.state & 0x1):  # Shift not held
            if self.is_generating and getattr(self, "_ctrl_or_cmd_held", False):
                self._on_steer_button_pressed()
            else:
                self._on_send_message()
            return "break"

    def _on_send_message(self):
        if (getattr(self, "_sleep_consolidating", False)
                or getattr(self, "_model_unload_pending", False)
                or getattr(self, "_native_unload_pending", False)
                or getattr(self, "_strata_unload_pending", False)
                or getattr(self, "_model_load_in_progress", False)):
            return
        raw_text = self.txt_input.get("1.0", "end").strip()
        if self._placeholder_active or not raw_text:
            return

        user_msg = raw_text
        learn_source_path: Optional[str] = None
        learn_media_target: Optional[str] = None
        image_source_path: Optional[str] = None
        attached = (
            os.path.abspath(self.attached_file_path)
            if self.attached_file_path and os.path.exists(self.attached_file_path)
            else None
        )
        from core.gui_command_routing import is_learning_command, split_command
        is_learn = is_learning_command(raw_text)
        _command, _arguments = split_command(raw_text)
        explicit_media_learn = is_learn and _arguments.casefold().startswith("media ")

        if attached and not is_learn and self.models_config.get(self.active_tab_id, {}).get("qwen4_server"):
            from core.gui_qwen4 import QWEN4_IMAGE_EXTENSIONS, qwen4_image_available
            if os.path.splitext(attached)[1].lower() in QWEN4_IMAGE_EXTENSIONS:
                if not qwen4_image_available(self.engine):
                    self._append_ai_message("Image input is not verified for this Qwen4 connection.", studio_status=True)
                    return
                image_source_path = attached
                self._on_remove_attachment()
                attached = None

        if attached and is_learn and not explicit_media_learn:
            # Do not flatten Learn attachments into prompt text. Pass the real file/folder
            # path to the existing source readers so PDF/DOCX/Parquet/media remain typed.
            try:
                inspection = inspect_learning_source(attached, implementation=getattr(self.settings, "learning_implementation", "legacy"))
                media_kinds = list(inspection.get("media_kinds") or [])
                learn_source_path = attached
                if media_kinds:
                    learn_media_target = self._resolve_media_learn_target_from_prompt(
                        raw_text, media_kinds
                    )
                    if learn_media_target is None:
                        learn_media_target = self._ask_media_learn_target(media_kinds)
                else:
                    learn_media_target = ""
                self._on_remove_attachment()
            except Exception as exc:
                self._append_ai_message(
                    f"⚠️ Could not inspect the attached Learn source: {type(exc).__name__}: {exc}",
                    studio_status=True,
                )
                return
        elif attached and self.models_config.get(self.active_tab_id, {}).get("supports_image_edit"):
            try:
                from PIL import Image
                with Image.open(attached) as reference:
                    reference.verify()
                image_source_path = attached
                self._on_remove_attachment()
            except Exception as exc:
                self._append_ai_message(f"Could not open the attached image: {exc}", studio_status=True)
                return
        elif attached and not is_learn and getattr(self, "multimodal", None) is not None and self.multimodal.media_kind(attached):
            from core.media_inputs import reference_media_capabilities
            selected = self.models_config.get(self.active_tab_id, {})
            kind = self.multimodal.media_kind(attached)
            if selected.get("model_type", "text") != "text" and kind not in reference_media_capabilities(selected):
                self._append_ai_message(f"The selected media model cannot accept {kind} references.", studio_status=True)
                return
            # A text-only controller can still pass an explicitly attached file
            # to a compatible generator without pretending to perceive it.
            image_source_path = attached
            self._on_remove_attachment()
        elif attached:
            # Preserve the old ordinary-chat attachment behavior for normal text files.
            # Folders/binary documents are left attached rather than being mis-decoded.
            if os.path.isfile(attached):
                try:
                    with open(attached, "r", encoding="utf-8", errors="replace") as f:
                        fcontent = f.read()
                    fname = os.path.basename(attached)
                    user_msg = f"[Context File: {fname}]\n```\n{fcontent}\n```\n\n{raw_text}"
                    self._on_remove_attachment()
                except Exception:
                    pass

        worker = getattr(self, "_generation_worker", None)
        if self.is_generating or (worker is not None and worker.is_alive()):
            queued = (user_msg, raw_text, learn_source_path, learn_media_target)
            self.prompt_queue.append(queued + (image_source_path,) if image_source_path else queued)
            self._update_queue_ui()
            self._append_queued_message(raw_text, len(self.prompt_queue))
            self.txt_input.delete("1.0", "end")
            self._recompute_input_height(is_focused=True)
            if not self.is_generating:
                # The completion callback may already have checked an empty
                # queue while the old worker was still finalizing telemetry.
                self._check_and_run_next_queue()
            return

        self.txt_input.delete("1.0", "end")
        self._recompute_input_height(is_focused=True)
        self._append_user_message(raw_text)

        # Do not invent token usage from word counts: native tokenizer or real
        # server usage reports will supply the actual prompt count.
        self._last_context_snapshot = None
        self._telemetry_request_pending = True
        self._live_generation_snapshot = None
        self._update_telemetry()

        self._set_generating_state(True)
        self._generation_worker = threading.Thread(
            target=self._process_message_thread,
            args=(user_msg, raw_text, learn_source_path, learn_media_target,
                  bool(getattr(self, "pro_branches_var", None) and self.pro_branches_var.get())),
            kwargs={"image_source_path": image_source_path},
            daemon=True,
        )
        self._generation_worker.start()

    def _process_message_thread(
        self,
        full_msg: str,
        user_prompt: str,
        learn_source_path: Optional[str] = None,
        learn_media_target: Optional[str] = None,
        use_pro_branches: bool = False,
        route_with_history: bool = False,
        image_source_path: Optional[str] = None,
    ):
        start_time = time.perf_counter()
        origin_tab = self.active_tab_id
        request_epoch = getattr(self, "_generation_epoch", 0)
        origin_history = self.chat_history.get(origin_tab, [])
        origin_stream = self.chat_stream
        origin_engine = self.engine
        origin_db = getattr(self, "db", None)
        origin_tools = getattr(self, "tools", None)
        origin_learner = getattr(self, "learner", None)
        thought_stream = None
        from uuid import uuid4
        stream_id = uuid4().hex
        stream_watermark = None

        def _owns_request():
            return (self.active_tab_id == origin_tab
                    and getattr(self, "_generation_epoch", 0) == request_epoch
                    and self.chat_stream is origin_stream
                    and self.engine is origin_engine)

        def _post(delay, callback):
            from core.gui_dispatch import post_ui
            def guarded():
                if _owns_request():
                    callback()
            return post_ui(self, guarded, delay_ms=delay)
        # Preserve historical routing. The GUI only enables/disables Pro;
        # neither a keyword heuristic nor a GUI count overrides the router.
        selection = self.models_config.get(origin_tab, {})
        is_qwen4 = selection.get("qwen4_server")
        use_pro_branches = bool(use_pro_branches) and not (selection.get("eagle4_server") or is_qwen4)
        try:
            if is_qwen4 and image_source_path:
                from core.gui_qwen4 import qwen4_review_image
                try:
                    reply = qwen4_review_image(origin_engine, image_source_path, user_prompt, self.cancel_event)
                except InterruptedError:
                    if self.cancel_event.is_set():
                        return
                    raise

                def show_image_answer():
                    if self.cancel_event.is_set():
                        return
                    self._telemetry_request_pending = False
                    self._last_context_snapshot = {
                        "owner": (origin_tab, request_epoch, id(origin_stream), id(origin_engine)),
                        "prompt_tokens": reply.get("input_tokens"),
                        "completion_tokens": reply.get("completion_tokens"),
                    }
                    self._append_ai_message(reply["review"], thinking_text=reply.get("reasoning") or None)
                    self._update_telemetry()

                _post(0, show_image_answer)
                return
            if (image_source_path and not is_qwen4
                    and selection.get("model_type", "text") == "text"):
                # The user explicitly attached this file. Persist typed identity
                # and real controller observations, not binary text or guesses.
                from pathlib import Path
                kind = self.multimodal.media_kind(image_source_path)
                path = str(Path(image_source_path).resolve())
                record = {"artifact_id": Path(path).stem, "kind": kind, "path": path}
                direct_vlm = (getattr(getattr(origin_engine, "controller_backend", None), "model_info", {})
                              or {}).get("npu_format") == "openvino_vlm"
                if direct_vlm and kind != "image":
                    _post(0, lambda: self._append_ai_message(
                        "This OpenVINO VLM accepts image attachments only.", studio_status=True))
                    return
                if direct_vlm:
                    from core.media_engine import validate_media_file
                    validate_media_file(path, "image")
                origin_history.append({"role": "user", "content": f"Attached {kind}: {path}",
                                       "media": record, "media_context_only": True})
                if direct_vlm:
                    # Full structured chat consumes the authorized, typed image below.
                    pass
                elif self.multimodal._can_perceive(kind):
                    perception = self.multimodal._inspect_file({"path": path, "kind": kind,
                                 "prompt": user_prompt}, authorized_attachment=True)
                    if perception.get("status") == "success":
                        self.multimodal._remember_image(origin_history, record, perception)
                    else:
                        _post(0, lambda: self._append_ai_message("Could not inspect the attached media: "
                              + str(perception.get("reason") or perception.get("error")), studio_status=True))
                        return
                else:
                    # Preserve the path as text so the model can call a
                    # compatible editor even without native media perception.
                    full_msg += f"\n[Attached {kind} file available for reference_media: {path}. You cannot directly perceive this file.]"
            media_command = self.multimodal.handle_command(full_msg)
            if media_command is not None:
                from core.gui_media import media_artifacts
                if media_artifacts(media_command) or full_msg.lstrip().lower().startswith("/media "):
                    _post(0, lambda result=media_command: self._append_media_tool_result(result))
                else:
                    message = json.dumps(media_command, ensure_ascii=False, indent=2)
                    _post(0, lambda text=message: self._append_ai_message(text))
                return
            response_text = None
            thinking_text = None
            matched = False

            active_info = self.models_config.get(origin_tab, {})
            active_type = str(active_info.get("model_type", "text") or "text").lower()

            if active_type == "audio":
                if not self.is_model_loaded:
                    _post(0, lambda: self._append_ai_message(
                        "⚠️ Load the selected audio model before generating.",
                        studio_status=True,
                    ))
                    return

                visual_id = f"audio_gen_{int(time.time() * 1000)}"
                title = str(active_info.get("short_name") or "Audio generation")
                _post(
                    0,
                    lambda vid=visual_id, t=title: self._create_generation_visual(vid, "audio", t),
                )

                def _audio_progress(progress: float, message: str):
                    if self.cancel_event.is_set():
                        raise RuntimeError("Audio generation cancelled.")
                    _post(
                        0,
                        lambda vid=visual_id, p=progress, m=message:
                            self._update_generation_visual(vid, p, m),
                    )

                output_dir = os.path.join(self.workspace_dir or get_portable_data_dir(), "generated_media")
                os.makedirs(output_dir, exist_ok=True)
                output_path = os.path.join(
                    output_dir, f"audio_{time.time_ns()}.wav"
                )
                audio_res = self.audio_engine.generate(
                    full_msg,
                    output_path=output_path,
                    duration_seconds=10.0,
                    progress_callback=_audio_progress,
                    preview_callback=lambda payload: _post(
                        0, lambda value=payload: self._update_generation_preview(visual_id, value)),
                    cancel_event=self.cancel_event,
                    **({"audio_path": image_source_path} if image_source_path else {}),
                )
                if audio_res.get("status") == "success":
                    path = str(audio_res.get("path") or output_path)
                    backend = str(audio_res.get("backend") or "audio")
                    _post(
                        0,
                        lambda vid=visual_id: self._finish_generation_visual(
                            vid, True, "✓ Audio complete"
                        ),
                    )
                    _post(0, lambda p=path: self._append_media_result("audio", p, title, visual_id=visual_id))
                else:
                    error = str(audio_res.get("error") or "Audio generation failed.")
                    _post(
                        0,
                        lambda vid=visual_id: self._finish_generation_visual(
                            vid, False, "⚠ Audio generation failed"
                        ),
                    )
                    _post(0, lambda e=error: self._append_ai_message(
                        f"⚠️ **Audio generation failed**: {e}",
                        studio_status=True,
                    ))
                return

            if active_type in ("image", "video"):
                if active_info.get("download_unavailable_reason"):
                    _post(0, lambda: self._append_ai_message(active_info["download_unavailable_reason"], studio_status=True))
                    return
                if not self.is_model_loaded:
                    _post(0, lambda: self._append_ai_message(
                        "Install and Load the selected media model before generating.",
                        studio_status=True,
                    ))
                    return
                visual_id = f"{active_type}_gen_{time.time_ns()}"
                title = str(active_info.get("short_name") or f"{active_type.title()} generation")
                _post(0, lambda: self._create_generation_visual(visual_id, active_type, title))

                def _media_progress(progress: float, message: str):
                    if self.cancel_event.is_set():
                        raise RuntimeError("Media generation cancelled.")
                    _post(0, lambda p=progress, m=message: self._update_generation_visual(visual_id, p, m))

                def _media_preview(payload):
                    if self.cancel_event.is_set():
                        raise RuntimeError("Media generation cancelled.")
                    _post(0, lambda value=payload: self._update_generation_preview(visual_id, value))

                output_dir = os.path.join(self.workspace_dir or get_portable_data_dir(), "generated_media")
                os.makedirs(output_dir, exist_ok=True)
                suffix = ".png" if active_type == "image" else ".mp4"
                output_path = os.path.join(output_dir, f"{active_type}_{time.time_ns()}{suffix}")
                if active_type == "image":
                    media_res = self.media_engine.generate_image(
                        active_info, full_msg, output_path=output_path,
                        progress_callback=_media_progress, preview_callback=_media_preview,
                        cancel_event=self.cancel_event, image_path=image_source_path,
                    )
                else:
                    media_res = self.media_engine.generate_video(
                        active_info, full_msg, output_path=output_path,
                        frames=int(active_info.get("frames", 49) or 49),
                        progress_callback=_media_progress, preview_callback=_media_preview,
                        cancel_event=self.cancel_event,
                        **({"image_path": image_source_path} if image_source_path else {}),
                    )
                if media_res.get("status") == "success":
                    path = str(media_res.get("path") or output_path)
                    _post(0, lambda p=path: self._append_media_result(
                        active_type, p, title, visual_id=visual_id))
                else:
                    error = str(media_res.get("error") or f"{active_type.title()} generation failed.")
                    _post(0, lambda: self._finish_generation_visual(
                        visual_id, False, f"{active_type.title()} generation stopped"))
                    _post(0, lambda e=error: self._append_ai_message(f"⚠️ Media generation failed: {e}", studio_status=True))
                return

            # Active learning modifies parameters only on an explicit /learn command.
            from core.gui_command_routing import is_learning_command, split_command, direct_tool_command
            if is_learning_command(user_prompt):
                _, topic = split_command(user_prompt)
                if not topic and not learn_source_path:
                    _post(0, lambda: self._append_ai_message(
                        "Usage: /learn <topic> or attach a learning source.", studio_status=True))
                    return
                if not topic:
                    topic = os.path.basename(learn_source_path)

                def _learn_callback(stage: str, message: str, syn_delta: float):
                    if syn_delta > 0:
                        self.synapses_learned_count += syn_delta * 1_000_000
                        self.synapses_learned_m += syn_delta
                        _post(0, self._update_telemetry)
                    _post(0, lambda m=message: self._append_ai_message(m))

                inspection = None
                if learn_source_path:
                    inspection = inspect_learning_source(learn_source_path, implementation=getattr(self.settings, "learning_implementation", "legacy"))

                # Media Learn is independent of the controller's perception capability:
                # every text controller may teach a selected generator from real media.
                media_result = None
                if learn_source_path and learn_media_target:
                    media_result = self.multimodal.call(
                        "media_learn",
                        {
                            "model_id": learn_media_target,
                            "source": learn_source_path,
                        },
                        allow_update=True,
                    )
                    _post(
                        0,
                        lambda r=media_result: self._append_ai_message(
                            "### Media Learn\n```json\n"
                            + json.dumps(r, ensure_ascii=False, indent=2)
                            + "\n```"
                        ),
                    )

                # Text/structured files continue through the existing real text
                # parameter-update pipeline. Mixed folders can therefore teach both.
                has_text = bool(
                    inspection is None or (inspection.get("text_files") or [])
                )
                if has_text and active_info.get("inference_only"):
                    _post(0, lambda: self._append_ai_message(
                        "EAGLE-4 server connections are inference-only. Select a trainable model to update text weights."
                        if active_info.get("eagle4_server") else
                        "Qwen4 server connections are inference-only. Select a trainable model to update text weights."
                        if active_info.get("qwen4_server") else
                        "This Strata model supports text inference only. Select a trainable model to update text weights with Learn.",
                        studio_status=True,
                    ))
                elif has_text:
                    origin_learner.run_learning_session(
                        topic=topic,
                        cancel_event=self.cancel_event,
                        progress_callback=_learn_callback,
                        max_cycles=2,
                        source_path=learn_source_path,
                    )
                elif not learn_media_target:
                    _post(
                        0,
                        lambda: self._append_ai_message(
                            "⚠️ The attached Learn source contains no extractable text, "
                            "and no media generator was selected for training.",
                            studio_status=True,
                        ),
                    )

                _post(0, lambda: self._set_generating_state(False))
                _post(0, self._check_and_run_next_queue)
                return

            # Only explicit slash commands bypass the active model. The legacy
            # natural-language prefix table and MCP substring shortcut have
            # been removed; ordinary chat goes through model tool selection.
            route = direct_tool_command(user_prompt)
            if route is not None:
                tool_name, args, usage_error = route
                if usage_error:
                    _post(0, lambda text=usage_error: self._append_ai_message(text, studio_status=True))
                    return
                ok, res = origin_tools.execute_tool(tool_name, args)
                args_display = ", ".join(f"{k}='{v}'" for k, v in args.items() if v)
                _post(0, lambda tn=tool_name, ad=args_display, r=res: self._append_tool_call(tn, ad, r))
                response_text = res
                matched = True

            if not matched:
                curr_history = origin_history
                info = self.models_config[origin_tab]
                strata_backend = getattr(self.engine, "controller_backend", None)
                is_strata_stream = getattr(strata_backend, "runtime", None) == "strata"
                is_native_stream = getattr(getattr(self.engine, "gguf_backend", None), "runtime", None) == "prism_speculative"
                if self.cancel_event.is_set():
                    if is_strata_stream:
                        def cancelled_before_stream():
                            self.chat_stream.configure(state="normal")
                            self.chat_stream.insert("end", "\n⏹ Strata generation stopped.\n\n", "ai_msg")
                            self.chat_stream.configure(state="disabled")
                            self._scroll_chat_to_bottom()
                            self._update_telemetry(0.0)
                        _post(0, cancelled_before_stream)
                    else:
                        _post(0, lambda: self._append_ai_message("⏹ Generation stopped.", studio_status=True))
                    return

                # 1. Initialize streaming container in chat
                accumulated = []
                last_archived_chunk = 0
                pro_active = False  # The original engine router decides, not the GUI.
                self._best_work_mode = pro_active
                self._best_work_final_rate = None
                pro_summary = None
                best_work_ui = {"label": None, "panel": None, "done": 0, "total": 0,
                                "pass_index": 1, "passes": 1, "refinement_skipped": False}
                mark_name = f"stream_ai_{int(time.time() * 1000)}"
                from core.gui_thinking import (ThinkingStream, ThinkingTiming, starts_in_thinking,
                    REASONING_ROUND_END, strip_reasoning_round_boundaries)
                from core.tool_transcript import TOOL_ARCHIVE_BOUNDARY, assistant_output_payload
                initial_thinking = starts_in_thinking(self.engine, info)
                thought_stream = ThinkingStream(self, starts_in_thought=initial_thinking)
                thought_timing = ThinkingTiming(initial_thinking)

                def _init_ai_stream():
                    self._live_generation_snapshot = None
                    self._live_tps = 0.0
                    self.chat_stream.configure(state="normal")
                    self.chat_stream.insert("end", f"\n✦ {info['short_name']}  •  {datetime.now().strftime('%H:%M')}\n", "ai_header")
                    if use_pro_branches and hasattr(self.chat_stream, "window_create"):
                        # An empty zero-border holder is invisible until the
                        # router actually chooses Pro, including after a tool.
                        panel = tk.Frame(self.chat_stream, bg=self.C["bg_chat"], height=1, bd=0)
                        best_work_ui["panel"] = panel
                        self.chat_stream.window_create("end", window=panel)
                        self.chat_stream.insert("end", "\n")
                    self.chat_stream.mark_set(mark_name, "end-1c")
                    self.chat_stream.mark_gravity(mark_name, "left")
                    thought_stream.feed("")
                    self.chat_stream.configure(state="disabled")
                    self._scroll_chat_to_bottom()

                _post(0, _init_ai_stream)

                # 2. Yield tokens in real time. Paint the UI in tiny batches so
                # Tkinter does not steal CPU / flood its event queue once decode gets fast.
                ui_pending: List[str] = []
                live_think_ids = thought_stream.ids
                last_ui_flush = time.perf_counter()

                def _schedule_stream_insert(text_batch: str, *, persist=True):
                    if not text_batch:
                        return
                    if persist and stream_watermark is not None:
                        origin_history.journal_stream(stream_id, stream_watermark, text_batch,
                                                      starts_thought=initial_thinking, pro=use_pro_branches)
                    def _insert_chunk(c=text_batch):
                        try:
                            self.chat_stream.configure(state="normal")
                            thought_stream.feed(c, time.perf_counter() - start_time)
                            self.chat_stream.configure(state="disabled")
                            self._scroll_chat_to_bottom()
                        except Exception:
                            import logging
                            logging.getLogger(__name__).exception("Failed to render a streamed response")
                    _post(0, _insert_chunk)

                from core.generation_metrics import RequestMetrics, observe_generations, valid_rate
                measurements = RequestMetrics()
                last_metrics_paint = 0.0
                last_metrics_invocation = None

                def _context_snapshot(snapshot):
                    context = snapshot.get("context")
                    if not isinstance(context, dict) or not context.get("id"):
                        return None
                    return dict(context, invocations=snapshot.get("invocations", 0),
                                owner=(origin_tab, request_epoch, id(origin_stream), id(origin_engine)))

                def _paint_best_work(value):
                    panel = best_work_ui.get("panel")
                    label = best_work_ui.get("label")
                    if label is None and panel is not None:
                        panel.configure(bg=self.C["bg_card"], highlightbackground=self.C["border"],
                                        highlightthickness=1, padx=10, pady=7)
                        label = tk.Label(panel, text=value, bg=self.C["bg_card"],
                                         fg=self.C["text_main"], font=_chat_font(_FONT_TINY_BOLD), anchor="w")
                        label.pack(fill="x")
                        best_work_ui["label"] = label
                    elif label is not None:
                        label.configure(text=value)
                    self._scroll_chat_to_bottom()

                def _pass_label(value):
                    if best_work_ui["passes"] > 1:
                        return f"{value} · pass {best_work_ui['pass_index']}/{best_work_ui['passes']}"
                    return value

                def _decision(event):
                    nonlocal pro_active
                    if not _owns_request():
                        return
                    kind = event.get("kind")
                    total = event.get("total", 0)
                    if kind == "pass":
                        best_work_ui["pass_index"] = int(event["pass_index"])
                        best_work_ui["passes"] = int(event["passes"])
                        best_work_ui["refinement_skipped"] = False
                        best_work_ui["done"] = best_work_ui["total"] = 0
                        if best_work_ui["passes"] > 1:
                            pro_active = True
                            self._best_work_mode = True
                            draft = "synthesis candidate" if event.get("branch_type") == "synthesis" else "draft"
                            value = "🌿 Best Work · " + ("final response" if event.get("final") else "refining " + draft)
                        else:
                            value = None
                    elif kind == "refinement_skipped":
                        best_work_ui["pass_index"] = int(event["selected_pass"])
                        best_work_ui["passes"] = int(event["passes"])
                        best_work_ui["refinement_skipped"] = True
                        pro_active = self._best_work_mode = True
                        value = "🌿 Best Work · keeping completed draft; refinement reached Context"
                    elif kind == "route":
                        if total > 1:
                            best_work_ui["done"] = 0
                            best_work_ui["total"] = total
                            pro_active = True
                            self._best_work_mode = True
                            value = f"🌿 Best Work 0/{total} · generating candidates"
                        else:
                            if best_work_ui["passes"] > 1:
                                best_work_ui["done"] = 0
                                best_work_ui["total"] = total
                            value = "🌿 Continuing in single stream" if pro_active else None
                    elif kind == "synthesizing":
                        best_work_ui["pass_index"] = 1
                        best_work_ui["refinement_skipped"] = False
                        value = (f"🌿 Best Work · creating synthesis candidate · "
                                 f"merge {event.get('merge_index', 1)}/{event.get('merge_total', 1)}")
                    elif kind == "comparing":
                        if event.get("scope") == "branch":
                            branch = ("the synthesis candidate" if event.get("branch_type") == "synthesis"
                                      else f"branch #{event.get('branch_index', 0) + 1}")
                            value = f"🌿 Best Work · comparing original and revision in {branch}"
                        else:
                            value = f"🌿 Best Work · comparing branch winners · round {event.get('round', 1)}"
                    elif kind == "selected":
                        best_work_ui["done"] = best_work_ui["total"] = total
                        best_work_ui["pass_index"] = int(event.get("pass_index", best_work_ui["pass_index"]))
                        best_work_ui["passes"] = int(event.get("passes", best_work_ui["passes"]))
                        best_work_ui["refinement_skipped"] = bool(event.get("refinement_skipped", False))
                        selected = ("synthesis candidate" if event.get("branch_type") == "synthesis"
                                    else f"branch #{event.get('winning_branch', 0) + 1}")
                        value = f"🌿 Best Work {total}/{total} · selected {selected}"
                    elif kind == "executing":
                        value = ((f"🌿 Best Work {best_work_ui['done']}/{best_work_ui['total']} · "
                                  f"executing selected {event.get('name', 'tool')}") if pro_active
                                 else f"⚙️ Executing {event.get('name', 'tool')}")
                    else:
                        value = "🌿 Rechecking original Pro routing after tool result" if pro_active else None
                    if value is not None:
                        value = _pass_label(value)
                        if kind == "executing":
                            painted = threading.Event()
                            def _paint_before_execution(text=value):
                                try:
                                    _paint_best_work(text)
                                    self.chat_stream.update_idletasks()
                                finally:
                                    painted.set()
                            _post(0, _paint_before_execution)
                            # No execution can overtake display of the selected
                            # branch and invocation; closing/cancelling aborts.
                            while not painted.wait(0.05):
                                if self.cancel_event.is_set() or not _owns_request():
                                    return
                        else:
                            _post(0, lambda text=value: _paint_best_work(text))

                def _branch_progress(done, total, tokens, seconds, finished=True, **_kwargs):
                    if not _owns_request():
                        return
                    best_work_ui["done"] = int(done)
                    best_work_ui["total"] = int(total)
                    action = "comparing candidates" if finished and done == total else (
                        f"branch #{done} done" if finished else f"generating branch #{done+1}")
                    _post(0, lambda text=_pass_label(f"🌿 Best Work {done}/{total} · {action}"):
                                    _paint_best_work(text))

                def _observed(sample):
                    nonlocal last_metrics_paint, last_metrics_invocation
                    if not _owns_request():
                        return
                    snap = measurements.update(sample)
                    rate = snap.get("decode_tps")
                    now = time.perf_counter()
                    current_invocation = (snap.get("context") or {}).get("id")
                    if (current_invocation == last_metrics_invocation and now - last_metrics_paint < 0.1
                            and not sample.get("finished") and sample.get("tokens") != 1):
                        return
                    last_metrics_paint = now
                    last_metrics_invocation = current_invocation
                    count = snap.get("tokens")
                    prefix = "Best Work · " if pro_active else ""
                    if valid_rate(rate):
                        value = f"⚡ {prefix}{rate:.1f} tok/s decode"
                        if count is not None:
                            value += f" · {count} generated tokens"
                        if valid_rate(snap.get("ttft_s")):
                            value += f" · TTFT {snap['ttft_s']:.2f}s"
                        proposed, accepted = snap.get("draft_tokens_proposed"), snap.get("draft_tokens_accepted")
                        if type(proposed) is int and proposed > 0 and type(accepted) is int and 0 <= accepted <= proposed:
                            value += f" · Draft {accepted}/{proposed} ({100*accepted/proposed:.1f}%)"
                    elif snap.get("ttft_s") is not None:
                        value = f"⚡ {prefix}First token {snap['ttft_s']:.2f}s · measuring decode"
                    else:
                        value = ("⚡ Retrying cold after empty cached response…" if snap.get("empty_cache_retries")
                                 else "⚡ Preparing first token…")
                    def _paint_observed(text=value, context=_context_snapshot(snap), snapshot=snap):
                        self._live_generation_snapshot = snapshot
                        current_rate = snapshot.get("decode_tps")
                        self._live_tps = float(current_rate) if valid_rate(current_rate) else 0.0
                        self._live_context_snapshot = context
                        # Context advances on real native token events, alongside
                        # decode speed. No periodic word/chunk estimate is used.
                        self._update_telemetry()
                        self.lbl_tps.configure(text=text)
                    _post(0, _paint_observed)

                previous_force_single = getattr(origin_engine, "_gui_force_single_stream", False)
                origin_engine._gui_force_single_stream = not bool(use_pro_branches)
                options = {}
                if use_pro_branches:
                    options.update(best_work_enabled=True, progress_callback=_branch_progress,
                                   status_callback=_decision, route_with_history=route_with_history,
                                   best_work_passes=getattr(self.settings, "best_work_passes", 2))
                if getattr(self, "agent_runtime", None):
                    options["authorization_prompt"] = user_prompt
                # Run after load, speed tuning and selection have configured the exact runtime.
                from core.native_restart_cache import restore as restore_restart_prefix
                backend = getattr(origin_engine, "gguf_backend", None)
                if backend is not None and not self.cancel_event.is_set():
                    restore_restart_prefix(backend, origin_history)
                stream_watermark = origin_history.stream_watermark() if hasattr(origin_history, "stream_watermark") else None
                iterator = self.multimodal.stream_solve(full_msg,
                    history=curr_history, cancel_event=self.cancel_event, **options
                )
                try:
                    with observe_generations(_observed):
                        for chunk in iterator:
                            if self.cancel_event.is_set() or not _owns_request():
                                break
                            part = str(chunk)
                            if part == TOOL_ARCHIVE_BOUNDARY:
                                # Completed selected round already committed to the
                                # archive together with the exact call/result.
                                last_archived_chunk = len(accumulated)
                                if ui_pending:
                                    _schedule_stream_insert("".join(ui_pending), persist=False)
                                    ui_pending.clear()
                                if stream_watermark is not None:
                                    stream_watermark = origin_history.stream_watermark()
                                continue
                            accumulated.append(part)
                            ui_pending.append(part)
                            now = time.perf_counter()
                            thought_timing.feed(part, now-start_time)
                            # Paint the first observed text and each selected
                            # handoff immediately, before advancing to execution.
                            if (part == REASONING_ROUND_END or len(accumulated) == 1 or use_pro_branches
                                    or len(ui_pending) >= 8 or now-last_ui_flush >= 0.04):
                                _schedule_stream_insert("".join(ui_pending))
                                ui_pending.clear()
                                last_ui_flush = now
                finally:
                    try:
                        close = getattr(iterator, "close", None)
                        if callable(close):
                            close()
                    finally:
                        origin_engine._gui_force_single_stream = previous_force_single
                        # Preserve the final buffered text even if the next
                        # decoder step raises before the normal UI flush.
                        if ui_pending:
                            _schedule_stream_insert("".join(ui_pending))
                            ui_pending.clear()
                latest_meta = getattr(self.multimodal, "last_best_work_metadata", None) if use_pro_branches else None
                snapshot = measurements.snapshot()
                def _publish_completed_metrics():
                    if isinstance(latest_meta, dict):
                        self.last_metadata = latest_meta
                    if measurements.samples:
                        self._live_generation_snapshot = snapshot
                        self._best_work_final_rate = snapshot.get("wall_tps") if pro_active else None
                _post(0, _publish_completed_metrics)
                if pro_active and not self.cancel_event.is_set():
                    if best_work_ui["refinement_skipped"]:
                        complete_label = (f"🌿 Best Work · complete · used pass {best_work_ui['pass_index']}/"
                                          f"{best_work_ui['passes']} (refinement reached Context)")
                    else:
                        complete_label = _pass_label(
                            f"🌿 Best Work {best_work_ui['total']}/{best_work_ui['total']} · complete")
                    _post(0, lambda text=complete_label: _paint_best_work(text))

                def _finish_thinking():
                    self.chat_stream.configure(state="normal")
                    thought_stream.feed("", time.perf_counter() - start_time, final=True)
                    self.chat_stream.configure(state="disabled")
                    self._scroll_chat_to_bottom()
                _post(0, _finish_thinking)

                if not _owns_request():
                    return

                thought_timing.feed("", time.perf_counter()-start_time, final=True)
                full_display = "".join(accumulated)
                full_ans = strip_reasoning_round_boundaries(full_display)
                archive_display = "".join(accumulated[last_archived_chunk:])
                archive_raw = strip_reasoning_round_boundaries(archive_display)
                if not use_pro_branches:
                    full_ans = full_ans.strip()
                if not full_ans.strip() and not last_archived_chunk and not self.cancel_event.is_set():
                    def _no_text_notice():
                        self.chat_stream.configure(state="normal")
                        self.chat_stream.insert(
                            "end", "\n⚠ Native runtime completed without response text.\n\n", "ai_msg"
                        )
                        self.chat_stream.configure(state="disabled")
                        self._scroll_chat_to_bottom()
                        self._update_telemetry(0.0)
                    _post(0, _no_text_notice)
                    return

                duration_s = max(0.01, time.perf_counter() - start_time)
                # No word-count TPS; use the observed live token rate when known.
                measured_decode = snapshot.get("decode_tps")
                tok_per_sec = float(measured_decode) if valid_rate(measured_decode) else 0.0
                if not pro_active and not (is_strata_stream or is_native_stream):
                    owner_name = {"mlx": "mlx_backend", "gguf": "gguf_backend",
                                  "controller": "controller_backend", "bitnet": "bitnet_backend"}.get(
                                      getattr(self.engine, "active_backend", None), "gguf_backend")
                    backend = getattr(self.engine, owner_name, None)
                    measured = getattr(backend, "last_tok_per_sec", None)
                    if type(measured) in (int, float) and math.isfinite(measured) and measured > 0:
                        tok_per_sec = float(measured)

                if (not full_ans and not last_archived_chunk) or self.cancel_event.is_set():
                    if archive_raw.strip():
                        from core.gui_thinking import completed_display_segments, transcript_payload
                        partial = completed_display_segments(archive_display, starts_in_thought=initial_thinking)
                        payload = assistant_output_payload(archive_display, starts_in_thought=initial_thinking,
                            use_pro=use_pro_branches, durations=thought_timing.durations(partial), interrupted=True)
                        if payload is not None:
                            if stream_watermark is not None:
                                origin_history.finish_stream(stream_id, stream_watermark, payload)
                            else:
                                origin_history.append(payload)
                    notice = ("⏹ Native generation stopped." if self.cancel_event.is_set()
                              else "⚠ Native runtime completed without response text.")
                    def finish_without_answer(message=notice):
                        self.chat_stream.configure(state="normal")
                        self.chat_stream.insert("end", f"\n{message}\n\n", "ai_msg")
                        self.chat_stream.configure(state="disabled")
                        self._scroll_chat_to_bottom()
                        self._update_telemetry(0.0)
                    _post(0, finish_without_answer)
                    # Cancellation on every backend is a stopped request,
                    # never a fabricated fallback or a completed saved reply.
                    return

                # Per-response totals are from observed model tokens, not words.
                from core.gui_response_telemetry import response_footer
                stat_snapshot = measurements.snapshot()
                stats_footer = response_footer(stat_snapshot, pro=pro_active)
                # Preserve the final actual invocation separately from the
                # response's aggregate cost across Pro branches/tool stages.
                final_context = _context_snapshot(stat_snapshot)

                # Persist against the captured model, independent of when Tk
                # drains this request's callbacks. Best Work has already removed
                # revision/judging thoughts. Save its exact selected text: parsing
                # display segments must not rewrite literal tags in tool arguments.
                from core.gui_thinking import completed_display_segments, render_segments, transcript_payload
                segments = completed_display_segments(full_display, starts_in_thought=initial_thinking)
                thought_durations = thought_timing.durations(segments)
                # Selected tool stages have been saved already, so do not
                # duplicate them when final answer formatting completes.
                if archive_raw.strip():
                    final_segments = completed_display_segments(archive_display, starts_in_thought=initial_thinking)
                    final_durations = thought_timing.durations(final_segments)
                    payload = assistant_output_payload(archive_display, starts_in_thought=initial_thinking,
                            use_pro=use_pro_branches, durations=final_durations)
                    if stream_watermark is None and payload is not None:
                        origin_history.append(payload)
                else:
                    payload = None
                if stream_watermark is not None:
                    origin_history.finish_stream(stream_id, stream_watermark, payload, final_context)

                def _finalize_ai_msg(dur=duration_s):
                    stream = self.chat_stream
                    stream.configure(state="normal")
                    keep_position = not getattr(self, "_chat_follow_tail", True)
                    if keep_position:
                        from core.gui_chat_scroll import capture_reader_position, restore_reader_position
                        reader_position = capture_reader_position(stream, mark_name)
                    from core.gui_media import stream_has_media_card
                    preserve_cards = stream_has_media_card(stream, mark_name, {**self._generation_visuals,
                                                         **getattr(self, "_tool_visuals", {})})
                    try:
                        if not preserve_cards and mark_name in stream.mark_names():
                            stream.delete(mark_name, "end-1c")
                        self._last_context_snapshot = final_context
                        if hasattr(origin_history, "saved_context"):
                            self._saved_context_snapshot = origin_history.saved_context()
                        self._telemetry_request_pending = False
                        if pro_summary:
                            stream.insert("end", pro_summary + "\n\n", "ai_msg")
                        # Reuse IDs and expansion states. A completed thought the
                        # user reopened must stay open when the answer finishes.
                        # Media is already embedded at its actual tool position.
                        # The incremental renderer has also painted all answer
                        # text. Never rewrite that range over a finished card.
                        if not preserve_cards:
                            render_segments(self, segments, thought_durations=thought_durations, existing_ids=live_think_ids)
                        stream.insert("end", "\n" + stats_footer + "\n\n", "reply_stats")
                    except Exception:
                        import logging
                        logging.getLogger(__name__).exception("Failed to format the completed response")
                        if not preserve_cards:
                            if mark_name in stream.mark_names():
                                stream.delete(mark_name, "end-1c")
                            plain = "".join(value for is_thought, value in segments if not is_thought)
                            stream.insert("end", plain + "\n\n", "ai_msg")
                    finally:
                        stream.configure(state="disabled")
                        if keep_position:
                            restore_reader_position(stream, mark_name, reader_position)
                        if hasattr(stream, "mark_unset"):
                            stream.mark_unset(mark_name)
                        self._scroll_chat_to_bottom()

                _post(0, _finalize_ai_msg)
                _post(0, lambda tps=tok_per_sec: self._update_telemetry(tps))

                # 4. Log trace into SQLite memory
                origin_db.log_interaction(
                    prompt=full_msg,
                    completion=full_ans,
                    raw_branches=[full_ans],
                    verified_reward=1.0,
                    surprise_score=0.0,
                    mode="Instant Stream (N=1)",
                    entropy=0.15,
                    winning_branch=0,
                    winning_temp=0.20,
                    test_cases=""
                )

        except Exception as e:
            err_msg = str(e)
            if stream_watermark is not None and hasattr(origin_history, "recover_stream"):
                try:
                    origin_history.recover_stream(stream_id)
                except Exception:
                    import logging
                    logging.getLogger(__name__).exception("Unable to finalize interrupted stream; journal retained")
            if thought_stream is not None:
                # A backend error also ends reasoning. Keep the text/toggle,
                # but never leave a completed request labeled as still thinking.
                def _finish_failed_thought(renderer=thought_stream):
                    self.chat_stream.configure(state="normal")
                    try:
                        renderer.feed("", time.perf_counter() - start_time, final=True)
                    finally:
                        self.chat_stream.configure(state="disabled")
                    self._scroll_chat_to_bottom()
                _post(0, _finish_failed_thought)
            _post(0, lambda em=err_msg: self._append_ai_message(f"⚠️ Error executing query: {em}", studio_status=True))

        finally:
            _post(0, lambda: self._set_generating_state(False))
            _post(0, self._check_and_run_next_queue)

    def _set_generating_state(self, generating: bool):
        self.is_generating = generating
        if generating:
            self._generation_epoch = getattr(self, "_generation_epoch", 0) + 1
            self._last_context_snapshot = None
            self._live_context_snapshot = None
            self._live_generation_snapshot = None
            owner = getattr(self.engine, {
                "mlx": "mlx_backend", "controller": "controller_backend",
                "gguf": "gguf_backend", "bitnet": "bitnet_backend",
            }.get(getattr(self.engine, "active_backend", None), "mlx_backend"), None)
            if owner is not None and hasattr(owner, "last_prompt_token_count"):
                owner.last_prompt_token_count = None
            self.cancel_event.clear()
            if hasattr(self, 'lbl_tps'):
                self.lbl_tps.configure(text='⚡ Preparing first token…')
            self.btn_send.configure(
                text="  ⏹ Stop  ", bg=self.C["accent_red"], fg="#ffffff",
                activebackground="#dc2626", activeforeground="#ffffff"
            )
        else:
            self.btn_send.configure(
                text="  ▶ Send  ", bg=self.C["btn_primary_bg"], fg=self.C["btn_primary_fg"],
                activebackground=self.C["btn_primary_hover"], activeforeground=self.C["btn_primary_fg"]
            )
            self._limit_rendered_transcript()
        self._update_queue_ui()
        self._update_telemetry()

    def _check_and_run_next_queue(self):
        if getattr(self, "_pending_steer", None) is not None or getattr(self, "_closing_during_learning", False):
            return
        worker = getattr(self, "_generation_worker", None)
        if worker is not None and worker.is_alive():
            # Stop updates the buttons immediately, but the old iterator may
            # still be releasing its native cache. Do not clear its cancel
            # event or allocate a second request until that worker has exited.
            if self.prompt_queue and getattr(self, "_queue_worker_wait_id", None) is None:
                def check_after_cleanup():
                    self._queue_worker_wait_id = None
                    self._check_and_run_next_queue()
                self._queue_worker_wait_id = self.root.after(50, check_after_cleanup)
            return
        pending_wait = getattr(self, "_queue_worker_wait_id", None)
        if pending_wait is not None:
            self._queue_worker_wait_id = None
            self.root.after_cancel(pending_wait)
        if self.prompt_queue:
            item = self.prompt_queue.pop(0)
            queued_tab = self.active_tab_id
            image_source_path = item[4] if len(item) > 4 else None
            if len(item) == 2:
                next_user_msg, next_raw = item
                learn_source_path = None
                learn_media_target = None
            else:
                next_user_msg, next_raw, learn_source_path, learn_media_target = item[:4]
            self._update_queue_ui()
            def run_owned_task():
                worker = getattr(self, "_generation_worker", None)
                if (self.active_tab_id != queued_tab or self.is_generating
                        or (worker is not None and worker.is_alive())):
                    queues = getattr(self, "_model_prompt_queues", {})
                    queues.setdefault(queued_tab, self.prompt_queue if self.active_tab_id == queued_tab else []).insert(0, item)
                    self._model_prompt_queues = queues
                    return
                if image_source_path:
                    self._run_queued_task(next_user_msg, next_raw, learn_source_path, learn_media_target, image_source_path)
                else:
                    self._run_queued_task(next_user_msg, next_raw, learn_source_path, learn_media_target)
            self.root.after(120, run_owned_task)
        else:
            self._update_queue_ui()

    def _run_queued_task(
        self,
        user_msg: str,
        raw_text: str,
        learn_source_path: Optional[str] = None,
        learn_media_target: Optional[str] = None,
        image_source_path: Optional[str] = None,
    ):
        if self.is_generating:
            return
        self._append_user_message(raw_text)
        # Do not invent token usage from word counts: native tokenizer or real
        # server usage reports will supply the actual prompt count.
        self._last_context_snapshot = None
        self._telemetry_request_pending = True
        self._live_generation_snapshot = None
        self._update_telemetry()

        self._set_generating_state(True)
        self._generation_worker = threading.Thread(
            target=self._process_message_thread,
            args=(user_msg, raw_text, learn_source_path, learn_media_target,
                  bool(getattr(self, "pro_branches_var", None) and self.pro_branches_var.get())),
            kwargs={"image_source_path": image_source_path},
            daemon=True,
        )
        self._generation_worker.start()

    def _on_stop_generation(self):
        if getattr(self, "agent_runtime", None):
            self.agent_runtime.stop()
        self.cancel_event.set()
        controller = getattr(self.engine, "controller_backend", None)
        if getattr(controller, "runtime", None) in {"eagle4", "qwen4_server"}:
            controller.cancel_current_request()
        if getattr(controller, "runtime", None) == "tensorfold_mlx" and tensorfold_platform():
            controller.cancel_current_request()
        native = getattr(self.engine, "gguf_backend", None)
        if getattr(native, "runtime", None) == "prism_speculative":
            native.cancel_generation()
        self._set_generating_state(False)

    def _update_telemetry(self, tps: float = 0.0):
        curr_info = self.models_config.get(self.active_tab_id, {})
        controller = getattr(self.engine, "controller_backend", None)
        is_tensorfold = getattr(controller, "runtime", None) == "tensorfold_mlx" and tensorfold_platform()
        is_strata = curr_info.get("controller_runtime") == "strata" or is_tensorfold
        is_native = getattr(getattr(self.engine, "gguf_backend", None), "runtime", None) == "prism_speculative"
        completed = available = False
        generation = None
        backend = None
        if is_strata or is_native:
            backend = getattr(self.engine, "gguf_backend" if is_native else "controller_backend", None)
            generation = getattr(backend, "last_generation", None)
            completed = (isinstance(generation, dict) and generation.get("status") == "completed"
                         and not self.cancel_event.is_set() and self.is_model_loaded
                         and not getattr(self, "_telemetry_request_pending", False))
            usage = generation.get("usage") if completed else None
            total = usage.get("total_tokens") if isinstance(usage, dict) else None
            available = type(total) is int and total >= 0

        from core.gui_response_telemetry import (
            context_label, context_limit, measured_int,
        )
        limit = context_limit(curr_info, self.engine, self.max_context_window)
        summary = getattr(self, "_last_context_snapshot", None)
        live = bool(getattr(self, "is_generating", False))
        current = getattr(self, "_live_context_snapshot", None) if live else summary
        context_owner = (self.active_tab_id, getattr(self, "_generation_epoch", 0),
                         id(self.chat_stream), id(self.engine))
        if (self.is_model_loaded and not self.cancel_event.is_set()
                and isinstance(current, dict) and current.get("owner") == context_owner):
            prompt_count, selected_count = current.get("prompt_tokens"), current.get("completion_tokens")
            self.total_tokens_used = (
                prompt_count + (selected_count if measured_int(selected_count) else 0)
                if measured_int(prompt_count) else 0
            )
            self.lbl_context.configure(text=context_label(
                prompt_count, limit, completion_tokens=selected_count, live=live,
                multiple_invocations=current.get("invocations", 0) > 1))
        elif (not live and not getattr(self, "_telemetry_request_pending", False)
              and not self.cancel_event.is_set() and isinstance(getattr(self, "_saved_context_snapshot", None), dict)):
            saved = self._saved_context_snapshot
            prompt, completion = saved.get("prompt_tokens"), saved.get("completion_tokens")
            if measured_int(prompt) and measured_int(completion):
                self.total_tokens_used = prompt + completion
                limit_text = f" / {limit:,}" if measured_int(limit) and limit > 0 else ""
                self.lbl_context.configure(text=f"📊 Last saved request: {self.total_tokens_used:,}{limit_text} tokens")
        elif is_strata or is_native:
            # Strata/native servers are authoritative for the *last completed
            # request*. This is not the sum of all speculative Pro branches.
            # Never substitute a previous request's counters after a stop or
            # on an incomplete response, nor infer tokens from the text.
            if completed and available:
                self.total_tokens_used = total
                if measured_int(limit) and limit > 0:
                    label = f"📊 Last request: {total:,} / {limit:,} tokens"
                else:
                    label = f"📊 Last request: {total:,} tokens (limit unavailable)"
                self.lbl_context.configure(text=label)
            else:
                self.total_tokens_used = 0
                self.lbl_context.configure(text="📊 Last request: unavailable")
        else:
            if not self.is_model_loaded:
                prompt_count, selected_count = None, None
            elif isinstance(summary, tuple) and len(summary) == 2:
                prompt_count, selected_count = summary
            else:
                # Backend-wide fields can belong to an earlier request, an
                # evaluation, or a different model. Only owned request events
                # above may populate a live or completed Context reading.
                prompt_count, selected_count = None, None
            self.total_tokens_used = (
                prompt_count + (selected_count if measured_int(selected_count) else 0)
                if measured_int(prompt_count) else 0
            )
            self.lbl_context.configure(text=context_label(
                prompt_count, limit, completion_tokens=selected_count, live=live))
        inference_only = bool(curr_info.get("inference_only")
                              or (is_tensorfold and getattr(controller, "supports_learning_modes", True) is False)
                              or (is_native and not getattr(self, "_loaded_text_can_train", False)))
        raw_params = curr_info.get("raw_params")
        total_p = (raw_params or 0) + (0 if inference_only else self.synapses_learned_count)
        param_str = format_parameter_count(total_p) if raw_params else "—"
        if hasattr(self, "lbl_params"):
            self.lbl_params.configure(text=f"🧠 {param_str} Total Params")
        if hasattr(self, "lbl_synapses"):
            syn_str = format_added_synapses(self.synapses_learned_count)
            self.lbl_synapses.configure(text="Inference only" if inference_only else f"📈 {syn_str}")
        if hasattr(self, "lbl_tps"):
            observed = getattr(self, "_live_generation_snapshot", None)
            if isinstance(observed, dict):
                rate = observed.get("decode_tps")
                count = observed.get("tokens")
                if type(rate) in (int, float) and math.isfinite(rate) and rate > 0:
                    label = f"⚡ {rate:.1f} tok/s decode"
                    if count is not None:
                        label += f" · {count} generated tokens"
                    self.lbl_tps.configure(text=label)
                elif observed.get("ttft_s") is not None:
                    self.lbl_tps.configure(text=f"⚡ TTFT {observed['ttft_s']:.2f}s · decode rate unavailable")
                else:
                    self.lbl_tps.configure(text="⚡ Speed: unavailable")
            elif getattr(self, "_best_work_mode", False):
                full_rate = getattr(self, "_best_work_final_rate", None)
                if type(full_rate) in (int, float) and math.isfinite(full_rate) and full_rate > 0:
                    self.lbl_tps.configure(text=f"⚡ Best Work {full_rate:.1f} tok/s (all branches, wall)")
                elif not self.is_generating:
                    self.lbl_tps.configure(text="⚡ Best Work TPS unavailable")
            elif is_strata or is_native:
                rate = None
                suffix = "decode (last request)"
                if completed and available:
                    meta = getattr(self.engine, "_last_stream_pro_meta", None)
                    branches = meta.get("branch_count") if isinstance(meta, dict) else None
                    if type(branches) is int and branches > 1:
                        aggregate = meta.get("usage")
                        count = aggregate.get("completion_tokens") if isinstance(aggregate, dict) else None
                        wall = meta.get("measured_wall_time_s")
                        try:
                            if (type(count) is int and count >= 0 and type(wall) in (int, float)
                                    and math.isfinite(wall) and wall > 0):
                                rate = count / wall
                        except (OverflowError, ValueError):
                            pass
                        suffix = "(Pro requests)"
                    else:
                        timings = generation.get("timings")
                        rate = timings.get("predicted_per_second") if isinstance(timings, dict) else None
                try:
                    valid_rate = type(rate) in (int, float) and math.isfinite(rate) and rate > 0
                except (OverflowError, ValueError):
                    valid_rate = False
                self.lbl_tps.configure(
                    text=f"⚡ {rate:.1f} tok/s {suffix}" if valid_rate else "⚡ Speed: unavailable",
                )
            elif tps > 0 and not is_native:
                self.lbl_tps.configure(text=f"⚡ {tps:.1f} tok/s")
        if hasattr(self, "lbl_res_synapses"):
            syn_str = format_added_synapses(self.synapses_learned_count)
            self.lbl_res_synapses.configure(text="• Weight training: unavailable for this inference model" if inference_only
                                           else f"• +Params Learned: {syn_str} (EWC Replay Active)")
        if hasattr(self, "lbl_res_adapter_updates"):
            service = getattr(self.engine, "awake_consolidator", None)
            result = getattr(service, "last_result", {}) or {}
            state = getattr(getattr(service, "engine", None), "learning_state", None)
            scope_matches = (state is not None and result.get("scope", {"kind": "model"})
                             == (state.scope.record if hasattr(state, "scope") else {"kind": "model"}))
            if result and state is not None and result.get("identity_digest") == state.identity_digest and scope_matches:
                label = f"Last adapter update: weight drift {result['parameter_drift_l2']:.4g}"
            elif inference_only:
                label = "Weight training: unavailable for this inference model"
            else:
                label = "Adapter updates: none this session"
            self.lbl_res_adapter_updates.configure(text="• " + label)

    def _on_clear_chat(self, *, preserve_system=False):
        if getattr(getattr(self, "agent_runtime", None), "busy", False):
            return
        worker = getattr(self, "_generation_worker", None)
        if getattr(self, "is_generating", False) or (worker is not None and worker.is_alive()):
            return
        learning = getattr(getattr(self, "engine", None), "awake_consolidator", None)
        if getattr(self, "_sleep_consolidating", False) or getattr(learning, "is_consolidating", False):
            return
        if getattr(self, "agent_panel", None):
            self.agent_panel.reset()
        from core.gui_thinking import clear_display_state
        clear_display_state(self)
        self._generation_epoch = getattr(self, "_generation_epoch", 0) + 1
        self._chat_follow_tail = True
        self._clear_media_previews()
        self.chat_stream.configure(state="normal")
        self.chat_stream.delete("1.0", "end")
        self.chat_stream.configure(state="disabled")
        self.total_tokens_used = 0
        self._last_context_snapshot = None
        self._saved_context_snapshot = None
        self._live_context_snapshot = None
        self._live_generation_snapshot = None
        if hasattr(self, "chat_history") and self.active_tab_id in self.chat_history:
            history = self.chat_history[self.active_tab_id]
            from core.native_restart_cache import discard as discard_restart_prefix
            discard_restart_prefix(history)
            if preserve_system and hasattr(history, "clear_conversation"):
                history.clear_conversation()
            elif preserve_system:
                system = [turn for turn in history if turn.get("role") == "system"]
                history.clear()
                history.extend(system)
            else:
                history.clear()
        if preserve_system:
            self.prompt_queue.clear()
            self._update_queue_ui()
            self._on_remove_attachment()
            active = self.active_tab_id
            multimodal = getattr(self, "multimodal", None)
            if multimodal is not None:
                for aid, record in list(getattr(multimodal, "artifacts", {}).items()):
                    if record.get("origin_tab", active) == active:
                        multimodal.artifacts.pop(aid, None)
                        getattr(multimodal, "_queued_artifacts", set()).discard(aid)
        self._update_telemetry()
        self._send_welcome_messages()

    def _on_new_chat(self):
        self._on_clear_chat()

    def _on_canvas_load_dsl_template(self):
        """Loads TensorGraphDSL and GlyphScript interactive template into Canvas."""
        template = '''# ✦ TensorGraphDSL & GlyphScript Interactive Sandbox
# Evaluate non-commutative tensor transformations & graph invariants.

from core.dsl_engine import evaluate_tensorgraph_dsl, evaluate_glyph_script

# 1. TensorGraphDSL Expression: [2, 4, 6] >>~fold(1) <#>scale(3)
expr = "[2, 4, 6] >>~fold(1) <#>scale(3)"
result = evaluate_tensorgraph_dsl(expr)
print(f"TensorGraphDSL Result: {result}")
assert result == [12, 18, 6]

# 2. GlyphScript Invariant Checking:
glyph = """
RULE: DAG_MONOTONIC_FLOW
A -> B (5)
B -> C (3)
INVARIANT: ALL(weight > 0)
"""
glyph_res = evaluate_glyph_script(glyph)
print(f"GlyphScript Status: {glyph_res['status']}")
assert glyph_res["invariants_passed"] == True
'''
        self._open_in_canvas(template)

    def _on_open_branch_visualizer(self):
        """Opens interactive multi-branch candidate rollout visualizer."""
        modal = tk.Toplevel(self.root)
        modal.title("Parallel Multi-Branch Visualizer & Telemetry")
        fit_window_to_screen(modal, 780, 560, min_width=680, min_height=480)
        modal.configure(bg=self.C["bg_hud"])
        modal.transient(self.root)

        meta = self.last_metadata or {}
        model_tournament = meta.get("best_work", {}).get("method") == "model_tournament"

        # Header
        hdr = tk.Frame(modal, bg=self.C["bg_hud"])
        hdr.pack(fill="x", padx=16, pady=12)

        tk.Label(hdr, text="🌿 Multi-Branch Search & " + ("Model Selection" if model_tournament else "RLVR Verification"), font=_FONT_H2, bg=self.C["bg_hud"], fg=self.C["accent_green"]).pack(anchor="w")

        pass_controls = tk.Frame(modal, bg=self.C["bg_hud"])
        pass_controls.pack(fill="x", padx=16, pady=(0, 8))
        tk.Label(pass_controls, text="Best Work passes:", font=_FONT_SMALL,
                 bg=self.C["bg_hud"], fg=self.C["text_main"]).pack(side="left")
        pass_count = tk.StringVar(master=modal, value=str(getattr(self.settings, "best_work_passes", 2)))
        pass_entry = ttk.Spinbox(pass_controls, from_=1, to=999, width=5, textvariable=pass_count)
        pass_entry.pack(side="left", padx=8)
        pass_status = tk.Label(pass_controls, text="1 keeps the original pass; 2+ refines the prior result.",
                               font=_FONT_TINY, bg=self.C["bg_hud"], fg=self.C["text_muted"])

        def _apply_passes():
            try:
                value = int(pass_count.get())
                if value < 1:
                    raise ValueError
            except (ValueError, tk.TclError):
                pass_status.configure(text="Enter a positive whole number of passes.")
                return
            self.settings.best_work_passes = value
            self.engine.settings.best_work_passes = value
            remember_session_preferences(self, best_work_passes=value)
            pass_status.configure(text=f"Next Best Work request: {value} pass(es).")

        ttk.Button(pass_controls, text="Apply passes", command=_apply_passes).pack(side="left", padx=(0, 8))
        pass_status.pack(side="left")
        pass_entry.bind("<Return>", lambda _event: _apply_passes())
        from core.responsive_toolbar import install_wrapping_controls
        install_wrapping_controls(pass_controls)
        if getattr(self, "agent_panel", None):
            self.agent_panel.branch_controls(modal)

        # Telemetry HUD Row
        hud_row = tk.Frame(modal, bg=self.C["bg_hud"])
        hud_row.pack(fill="x", padx=16, pady=(0, 10))

        ent_val = meta.get("entropy")
        mode_str = meta.get("mode", "No completed run for this model")
        tps = meta.get("tok_speed")
        rss = meta.get("memory_rss_mb")
        s_score = meta.get("surprise_score")
        r_score = meta.get("verified_reward")
        win_idx = meta.get("winning_branch")
        win_temp = meta.get("winning_temp")

        speed_text = f"⚡ {tps:.1f} tok/s" if type(tps) in (int, float) and math.isfinite(tps) else "⚡ Speed unavailable"
        entropy_text = f"H={ent_val:.2f}" if type(ent_val) in (int, float) and math.isfinite(ent_val) else "unavailable"
        surprise_text = f"{s_score:.2f}" if type(s_score) in (int, float) and math.isfinite(s_score) else "unavailable"
        reward_text = f"{r_score:.1f}" if type(r_score) in (int, float) and math.isfinite(r_score) else "unavailable"
        winner_text = (f"Branch #{win_idx+1} (T={win_temp:.2f})" if type(win_idx) is int
                       and type(win_temp) in (int, float) and math.isfinite(win_temp) else "unavailable")
        rss_text = f"{rss:.0f} MB" if type(rss) in (int, float) and math.isfinite(rss) else "unavailable"
        self._make_badge(hud_row, speed_text, self.C["accent_green"])
        self._make_badge(hud_row, f"🧠 Entropy {entropy_text} ({mode_str})", self.C["accent_cyan"])
        self._make_badge(hud_row, f"🏆 Winner: {winner_text}", self.C["accent_yellow"])
        self._make_badge(hud_row, f"🎯 Reward R={reward_text} | S={surprise_text}", self.C["accent_purple"])
        self._make_badge(hud_row, f"💾 RSS: {rss_text}", self.C["accent_orange"])
        install_wrapping_controls(hud_row)

        # Main Paned / Treeview & Inspector
        paned = tk.PanedWindow(modal, orient="vertical", bg=self.C["border"], sashwidth=4, bd=0)
        paned.pack(fill="both", expand=True, padx=16, pady=(0, 12))

        # Branches list
        tree_frame = tk.Frame(paned, bg=self.C["bg_app"])
        paned.add(tree_frame, height=180, minsize=70, stretch="always")

        cols = ("idx", "temp", "status", "reward", "code_preview")
        tree = ttk.Treeview(tree_frame, columns=cols, show="headings", height=6)
        tree.heading("idx", text="Branch #")
        tree.heading("temp", text="Temp T(i)")
        tree.heading("status", text="Selection" if model_tournament else "RLVR Status")
        tree.heading("reward", text="Reward (R)")
        tree.heading("code_preview", text="Candidate Code Preview")

        tree.column("idx", width=70, anchor="center")
        tree.column("temp", width=80, anchor="center")
        tree.column("status", width=120, anchor="center")
        tree.column("reward", width=90, anchor="center")
        tree.column("code_preview", width=380, anchor="w")

        tree.pack(fill="both", expand=True)

        # Code Inspector
        insp_frame = tk.Frame(paned, bg=self.C["bg_card"])
        paned.add(insp_frame, height=220, minsize=85, stretch="always")

        tk.Label(insp_frame, text="🔍 Selected Branch Rollout & Verification Log:", font=_FONT_SMALL, bg=self.C["bg_card"], fg=self.C["text_muted"]).pack(anchor="w", padx=10, pady=(6, 2))
        txt_trace = tk.Text(insp_frame, bg=self.C["code_bg"], fg=self.C["code_fg"], font=_FONT_MONO, bd=0, padx=10, pady=8)
        txt_trace.pack(fill="both", expand=True, padx=10, pady=(0, 8))

        branches = meta.get("branches", [])
        if not branches:
            raw = meta.get("raw_branches", [])
            ladder = meta.get("temp_ladder", [0.20])
            for i, r in enumerate(raw):
                b_temp = ladder[i] if i < len(ladder) else ladder[-1]
                branches.append({
                    "index": i, "temp": b_temp,
                    "passed": (i == win_idx) and meta.get("verified", False),
                    "reward": 1.0 if ((i == win_idx) and meta.get("verified", False)) else 0.0,
                    "candidate": r, "code": r, "stderr": ""
                })

        for b in branches:
            b_idx = b.get("index", 0)
            b_temp = b.get("temp", 0.20)
            passed = b.get("passed", False)
            status_str = (("✓ SELECTED (Winner)" if b_idx == win_idx else "Not selected") if model_tournament
                          else "✓ PASSED (Winner)" if (b_idx == win_idx and passed) else ("✓ PASSED" if passed else "✗ FAILED"))
            reward_val = b.get("reward", 1.0 if passed else 0.0)
            code_line = b.get("code", "").replace("\n", " ")[:60]
            branch_label = "Synthesis" if b.get("type") == "synthesis" else f"#{b_idx+1}"
            tree.insert("", "end", iid=str(b_idx), values=(branch_label, f"T={b_temp:.2f}", status_str, f"{reward_val:.1f}", code_line))

        def _on_select(event):
            sel = tree.selection()
            if sel:
                idx = int(sel[0])
                if idx < len(branches):
                    b = branches[idx]
                    txt_trace.delete("1.0", "end")
                    trace_content = f"# Branch #{idx+1} [Temperature T={b.get('temp', 0.20):.2f}]\n"
                    if model_tournament:
                        trace_content += f"# Model tournament: {'selected winner' if idx == win_idx else 'not selected'}; no sandbox assertions run.\n"
                    else:
                        trace_content += f"# RLVR Sandbox Result: {'PASSED (Reward = 1.0)' if b.get('passed') else 'FAILED'}\n"
                    if b.get("stderr"):
                        trace_content += f"# Stderr: {b.get('stderr')}\n"
                    trace_content += f"\n{b.get('candidate', '')}\n"
                    txt_trace.insert("1.0", trace_content)

        tree.bind("<<TreeviewSelect>>", _on_select)
        if branches:
            tree.selection_set(str(win_idx) if str(win_idx) in [str(b['index']) for b in branches] else "0")
            _on_select(None)

    def _on_open_memory_explorer(self, *, legacy_shared=False):
        """Inspect a captured model database, or the earlier shared read-only history."""
        from pathlib import Path
        from contextlib import closing
        source_path = self.settings.database_path if legacy_shared else self.db.db_path
        source_uri = Path(source_path).expanduser().resolve().as_uri() + "?mode=ro"
        model_name = self.models_config.get(self.active_tab_id, {}).get("short_name", self.active_tab_id)
        owner = ("Earlier shared history (read-only)" if legacy_shared else
                 f"{model_name} · {getattr(self.settings, 'learning_implementation', 'legacy')}")
        modal = tk.Toplevel(self.root)
        modal.title("Episodic Memory — " + owner)
        fit_window_to_screen(modal, 920, 620, min_width=780, min_height=520)
        modal.configure(bg=self.C["bg_hud"])
        modal.transient(self.root)

        hdr = tk.Frame(modal, bg=self.C["bg_hud"])
        hdr.pack(fill="x", padx=16, pady=10)

        tk.Label(hdr, text="💾 Episodic Memory Database Explorer", font=_FONT_H2, bg=self.C["bg_hud"], fg=self.C["accent_cyan"]).pack(side="left")

        btn_refresh = tk.Button(hdr, text="🔄 Refresh", font=_FONT_TINY_BOLD, bg=self.C["btn_bg"], fg=self.C["btn_fg"], activebackground=self.C["btn_hover"], activeforeground=self.C["btn_fg"], relief="flat", bd=0, padx=8, pady=3, cursor="hand2", highlightthickness=0)
        btn_refresh.pack(side="right", padx=3)

        def open_learning():
            from core.learning_ui import show_online_learning
            modal.destroy()
            show_online_learning(self)
        if not legacy_shared:
            tk.Button(hdr, text="Learning & saved memory…", command=open_learning,
                      bg=self.C["btn_bg"], fg=self.C["btn_fg"], relief="flat", padx=8, pady=3).pack(side="right", padx=3)
            try:
                old_uri = Path(self.settings.database_path).expanduser().resolve().as_uri() + "?mode=ro"
                with closing(sqlite3.connect(old_uri, uri=True)) as connection:
                    has_earlier_rows = bool(connection.execute("SELECT 1 FROM interactions LIMIT 1").fetchone())
            except sqlite3.Error:
                has_earlier_rows = False
            if has_earlier_rows:
                tk.Button(hdr, text="Earlier shared history…",
                          command=lambda: self._on_open_memory_explorer(legacy_shared=True),
                          bg=self.C["btn_bg"], fg=self.C["btn_fg"], relief="flat", padx=8, pady=3).pack(side="right", padx=3)

        def export_records():
            target = filedialog.asksaveasfilename(parent=modal, title="Export " + owner,
                defaultextension=".md", initialfile="earlier_shared_history.md" if legacy_shared else "model_memory.md",
                filetypes=[("Markdown", "*.md")])
            if not target:
                return
            try:
                with closing(sqlite3.connect(source_uri, uri=True)) as connection, open(target, "w", encoding="utf-8") as output:
                    connection.row_factory = sqlite3.Row
                    output.write(f"# {owner}\n\n")
                    for row in connection.execute("SELECT * FROM interactions ORDER BY id"):
                        output.write(f"## Record {row['id']} — {row['created_at']}\n\n"
                                     f"### User\n\n{row['prompt']}\n\n### Assistant\n\n{row['completion']}\n\n")
                messagebox.showinfo("Memory exported", f"History saved to:\n{target}", parent=modal)
            except (OSError, sqlite3.Error) as error:
                messagebox.showerror("Memory export", str(error), parent=modal)

        btn_export = tk.Button(hdr, text="📥 Export Markdown", font=_FONT_TINY_BOLD, bg=self.C["btn_bg"], fg=self.C["btn_fg"], activebackground=self.C["btn_hover"], activeforeground=self.C["btn_fg"], relief="flat", bd=0, padx=8, pady=3, cursor="hand2", highlightthickness=0, command=export_records)
        btn_export.pack(side="right", padx=3)
        from core.responsive_toolbar import install_wrapping_controls
        install_wrapping_controls(hdr)

        tab_id = self.active_tab_id
        service = getattr(self.engine, "awake_consolidator", None)
        backend = getattr(service, "engine", None)
        state = None if legacy_shared else getattr(backend, "learning_state", None)
        migration = getattr(backend, "learning_migration_status", None) or {}
        note = ("Earlier shared records have no reliable model owner. This read-only history is preserved, "
                "and is not used by model memory tools or Sleep."
                if legacy_shared else
                f"{owner}. Episodic memory and Sleep episodes belong to this model and learning implementation. "
                "Clear Chat clears the transcript; learned weights persist.")
        manifest = None
        state_readable = True
        if state is not None:
            try:
                manifest = state.current_manifest(verify=False)
                if manifest:
                    note += f"  Active checkpoint: {manifest['generation']}."
            except (OSError, ValueError, RuntimeError) as error:
                state_readable = False
                note += f"  Checkpoint unavailable: {error}."
        if not legacy_shared and migration.get("status") == "legacy_adapter_available":
            note += f"\nShared adapter with an unrecorded base: {migration['path']}. Select it only on its original model."
        imported = getattr(backend, "last_restored_adapter_provenance", "")
        if not legacy_shared and imported == "explicit-unverified-legacy":
            note += f"\nLoaded legacy seed: {backend.last_restored_adapter_path}. Its original base is user-identified."
        memory_bar = tk.Frame(modal, bg=self.C["bg_hud"])
        memory_bar.pack(fill="x", padx=16, pady=(0, 4))
        tk.Label(memory_bar, text=note, justify="left", wraplength=660, font=_FONT_SMALL,
                 bg=self.C["bg_hud"], fg=self.C["text_muted"]).pack(side="left", fill="x", expand=True)

        if (getattr(self.engine, "active_backend", None) == "mlx" and state is not None
                and state_readable and manifest is None and not imported and self.is_model_loaded):
            def _import_legacy():
                if (self.active_tab_id != tab_id or self.engine.mlx_backend is not backend
                        or self.is_generating or self.multimodal.busy or service.is_consolidating
                        or getattr(self, "_model_load_in_progress", False)
                        or getattr(self, "_speed_ui_running", False)):
                    messagebox.showinfo("Adapter import", "Finish active work and reopen Memory Explorer on the original model.", parent=modal)
                    return
                found = migration.get("path", "")
                selected = filedialog.askopenfilename(parent=modal, title="Select the adapter for this loaded MLX model",
                    initialdir=os.path.dirname(found) or None, initialfile=os.path.basename(found) or None,
                    filetypes=[("MLX adapter", "*.safetensors")])
                if selected:
                    modal.destroy()
                    self._on_toggle_load_unload(_skip_download=True, _legacy_adapter_path=selected)
            tk.Button(memory_bar, text="Import MLX adapter…", command=_import_legacy,
                      bg=self.C["btn_bg"], fg=self.C["btn_fg"], relief="flat").pack(side="right", padx=3)

        pending_legacy = None if legacy_shared else self._pending_legacy_learning()
        if pending_legacy and not self.is_model_loaded:
            restore_bar = tk.Frame(modal, bg=self.C["bg_hud"])
            restore_bar.pack(fill="x", padx=16, pady=(0, 8))
            tk.Label(restore_bar,
                     text=f"Previous learned state: {pending_legacy['path']}\n"
                          f"Restore it only with its original base model: {pending_legacy['model_name']}.",
                     justify="left", wraplength=520, font=_FONT_SMALL,
                     bg=self.C["bg_hud"], fg=self.C["text_muted"]).pack(side="left", fill="x", expand=True)

            def _restore_legacy_learning():
                if (self.active_tab_id != tab_id or self._pending_legacy_learning() != pending_legacy
                        or self.is_model_loaded or self.is_generating or self.multimodal.busy
                        or getattr(service, "is_consolidating", False)
                        or getattr(self, "_model_load_in_progress", False)
                        or getattr(self, "_speed_ui_running", False)):
                    messagebox.showinfo("Restore learned state", "Finish active work and reopen Memory Explorer on the original model.", parent=modal)
                    return
                modal.destroy()
                self._on_toggle_load_unload(_skip_download=True, _legacy_adapter_path=pending_legacy["path"],
                                            _legacy_adapter_format=pending_legacy["format"])

            tk.Button(restore_bar, text="Restore learned state…", command=_restore_legacy_learning,
                      bg=self.C["btn_bg"], fg=self.C["btn_fg"], relief="flat").pack(side="right", padx=3)

        # Search and Filter Toolbar
        filter_bar = tk.Frame(modal, bg=self.C["bg_card"], highlightbackground=self.C["border"], highlightthickness=1)
        filter_bar.pack(fill="x", padx=16, pady=(0, 10))

        tk.Label(filter_bar, text="🔍 Search:", font=_FONT_SMALL, bg=self.C["bg_card"], fg=self.C["text_main"]).pack(side="left", padx=(10, 4), pady=6)
        ent_search = tk.Entry(filter_bar, font=_FONT_SMALL, bg=self.C["bg_input_inner"], fg=self.C["text_main"], insertbackground=self.C["text_main"], bd=0, highlightthickness=1, width=28)
        ent_search.pack(side="left", padx=4, pady=6, ipady=3)

        tk.Label(filter_bar, text="Filter S ≥:", font=_FONT_SMALL, bg=self.C["bg_card"], fg=self.C["text_muted"]).pack(side="left", padx=(12, 4))
        ent_surprise = tk.Entry(filter_bar, font=_FONT_SMALL, bg=self.C["bg_input_inner"], fg=self.C["text_main"], insertbackground=self.C["text_main"], bd=0, highlightthickness=1, width=6)
        ent_surprise.pack(side="left", padx=4, pady=6, ipady=3)
        ent_surprise.insert(0, "0.0")

        tk.Label(filter_bar, text="Consolidated:", font=_FONT_SMALL, bg=self.C["bg_card"], fg=self.C["text_muted"]).pack(side="left", padx=(12, 4))
        var_cons = tk.StringVar(value="All")
        opt_cons = ttk.Combobox(filter_bar, textvariable=var_cons, values=["All", "Unconsolidated (0)", "Consolidated (1)"], width=16, state="readonly")
        opt_cons.pack(side="left", padx=4, pady=6)
        install_wrapping_controls(filter_bar)

        # Main Paned (Table + Detail)
        paned = tk.PanedWindow(modal, orient="vertical", bg=self.C["border"], sashwidth=4, bd=0)
        paned.pack(fill="both", expand=True, padx=16, pady=(0, 12))

        table_frame = tk.Frame(paned, bg=self.C["bg_app"])
        paned.add(table_frame, height=220, minsize=70, stretch="always")

        cols = ("id", "date", "mode", "reward", "surprise", "temp", "cons", "prompt")
        tree = ttk.Treeview(table_frame, columns=cols, show="headings")
        tree.heading("id", text="ID")
        tree.heading("date", text="Timestamp")
        tree.heading("mode", text="Mode")
        tree.heading("reward", text="Reward (R)")
        tree.heading("surprise", text="Surprise (S)")
        tree.heading("temp", text="Temp")
        tree.heading("cons", text="Consolidated")
        tree.heading("prompt", text="Prompt Preview")

        tree.column("id", width=45, anchor="center")
        tree.column("date", width=140, anchor="center")
        tree.column("mode", width=120, anchor="center")
        tree.column("reward", width=75, anchor="center")
        tree.column("surprise", width=85, anchor="center")
        tree.column("temp", width=65, anchor="center")
        tree.column("cons", width=95, anchor="center")
        tree.column("prompt", width=270, anchor="w")

        tree.pack(fill="both", expand=True)

        detail_frame = tk.Frame(paned, bg=self.C["bg_card"])
        paned.add(detail_frame, height=200, minsize=85, stretch="always")

        tk.Label(detail_frame, text="📋 Selected Interaction Record & Verified Code:", font=_FONT_SMALL, bg=self.C["bg_card"], fg=self.C["text_muted"]).pack(anchor="w", padx=10, pady=(6, 2))
        txt_detail = tk.Text(detail_frame, bg=self.C["code_bg"], fg=self.C["code_fg"], font=_FONT_MONO, bd=0, padx=10, pady=8)
        txt_detail.pack(fill="both", expand=True, padx=10, pady=(0, 8))

        records_cache = {}

        def _load_data():
            tree.delete(*tree.get_children())
            records_cache.clear()
            query_str = ent_search.get().strip().lower()
            try:
                min_s = float(ent_surprise.get().strip() or "0.0")
            except Exception:
                min_s = 0.0
            cons_filter = var_cons.get()

            try:
                import sqlite3
                with closing(sqlite3.connect(source_uri, uri=True)) as conn:
                    conn.row_factory = sqlite3.Row
                    rows = conn.execute("SELECT * FROM interactions ORDER BY id DESC LIMIT 150").fetchall()

                for r in rows:
                    p = r["prompt"] or ""
                    s = r["surprise_score"] or 0.0
                    c_status = r["consolidated"] or 0
                    if query_str and (query_str not in p.lower() and query_str not in (r["completion"] or "").lower()):
                        continue
                    if s < min_s:
                        continue
                    if cons_filter == "Unconsolidated (0)" and c_status != 0:
                        continue
                    if cons_filter == "Consolidated (1)" and c_status != 1:
                        continue

                    r_id = r["id"]
                    records_cache[str(r_id)] = dict(r)
                    temp_val = r["winning_temp"] if "winning_temp" in r.keys() else 0.20
                    tree.insert("", "end", iid=str(r_id), values=(
                        r_id, r["created_at"], r["mode"] or "Instant",
                        f"{r['verified_reward']:.1f}", f"{s:.2f}",
                        f"T={temp_val:.2f}", "Yes" if c_status else "Pending",
                        p.replace("\n", " ")[:45]
                    ))
            except sqlite3.Error as error:
                txt_detail.delete("1.0", "end")
                txt_detail.insert("1.0", f"Could not read this history: {error}")

        def _on_select_record(event):
            sel = tree.selection()
            if sel:
                rid = sel[0]
                r = records_cache.get(rid)
                if r:
                    txt_detail.delete("1.0", "end")
                    content = f"# Interaction Record ID #{r['id']} ({r['created_at']})\n"
                    content += f"# Mode: {r['mode']} | Reward: {r['verified_reward']} | Surprise: {r['surprise_score']}\n"
                    content += f"# Temperature: {r.get('winning_temp', 0.20)} | Consolidated: {'Yes' if r['consolidated'] else 'Pending'}\n\n"
                    content += f"## 👤 Prompt:\n{r['prompt']}\n\n"
                    content += f"## 🤖 Verified Completion:\n{r['completion']}\n"
                    txt_detail.insert("1.0", content)

        tree.bind("<<TreeviewSelect>>", _on_select_record)
        btn_refresh.configure(command=_load_data)
        ent_search.bind("<KeyRelease>", lambda e: _load_data())
        ent_surprise.bind("<KeyRelease>", lambda e: _load_data())
        opt_cons.bind("<<ComboboxSelected>>", lambda e: _load_data())
        _load_data()

    def _on_open_sleep_consolidation_panel(self):
        service = getattr(self.engine, "awake_consolidator", None)
        mode = getattr(getattr(self, "settings", None), "learning_implementation",
                       getattr(service, "learning_implementation", "legacy"))
        if mode in {"managed", "hybrid"}:
            return SmartAIChatbotApp._on_open_managed_sleep_consolidation_panel(self)
        return SmartAIChatbotApp._on_open_legacy_sleep_consolidation_panel(self)

    def _on_open_legacy_sleep_consolidation_panel(self):
        """Opens live sleep consolidation & parameter update monitor."""
        if self.models_config.get(self.active_tab_id, {}).get("inference_only"):
            messagebox.showinfo("Inference Only", "EAGLE-4 server connections do not train model weights."
                                if self.models_config[self.active_tab_id].get("eagle4_server") else
                                "Qwen4 server connections do not train model weights."
                                if self.models_config[self.active_tab_id].get("qwen4_server") else
                                "Select a trainable model to consolidate dialogue into weights. Strata keeps your conversation as text.")
            return
        from copy import copy
        tab_id = self.active_tab_id
        selected_info = dict(self.models_config.get(tab_id, {}))
        database_path = getattr(getattr(self, "db", None), "db_path", self.settings.database_path)
        sleep_settings = copy(self.settings)
        sleep_settings.database_path = database_path
        sleep_settings.small_model = False
        selected_source = (selected_info.get("gguf_training_base_model_id") or selected_info.get("model_path")
                           or selected_info.get("repo_id"))
        if selected_source:
            sleep_settings.base_model_path = str(selected_source)
        sleep_settings.lora_adapter_path = os.path.join(os.path.dirname(database_path), "standalone-slow-lora")
        modal = tk.Toplevel(self.root)
        modal.title("Sleep Consolidation Control Panel (EWC-LoRA)")
        fit_window_to_screen(modal, 720, 520, min_width=640, min_height=440)
        modal.configure(bg=self.C["bg_hud"])
        modal.transient(self.root)

        hdr = tk.Frame(modal, bg=self.C["bg_hud"])
        hdr.pack(fill="x", padx=20, pady=12)

        tk.Label(hdr, text="💤 Sleep Consolidation & EWC Parametric Updates", font=_FONT_H2, bg=self.C["bg_hud"], fg=self.C["accent_purple"]).pack(anchor="w")

        body = tk.Frame(modal, bg=self.C["bg_hud"])
        body.pack(fill="both", expand=True, padx=20, pady=6)

        # Status cards
        cards_row = tk.Frame(body, bg=self.C["bg_hud"])
        cards_row.pack(fill="x", pady=(0, 10))

        def pending_count():
            from contextlib import closing

            try:
                with closing(sqlite3.connect(database_path)) as conn:
                    # Match the original daemon's surprise-ordered queue. A managed
                    # Sleep batch may still own a reservation after an interruption.
                    return conn.execute("""
                        SELECT COUNT(*) FROM interactions WHERE verified_reward = 1 AND consolidated = 0
                        AND id NOT IN (SELECT value FROM verified_sleep_batch, json_each(episode_ids))
                    """).fetchone()[0]
            except sqlite3.Error as error:
                return f"Unavailable ({error})"

        uncons_count = pending_count()
        lbl_uncons = self._make_badge(cards_row, f"📬 Pending verified episodes: {uncons_count}")
        self._make_badge(cards_row, f"🧬 Active Adapter: Slow-LoRA (Rank=32, Alpha=64)")
        self._make_badge(cards_row, f"🔒 EWC Lambda: λ = 400.0")

        # Progress / Output Log Area
        tk.Label(body, text="📈 Live Sleep Consolidation Progress & Parameter Shift:", font=_FONT_SMALL, bg=self.C["bg_hud"], fg=self.C["text_main"]).pack(anchor="w", pady=(8, 2))
        txt_cons_log = tk.Text(body, height=12, bg=self.C["code_bg"], fg=self.C["code_fg"], font=_FONT_MONO, bd=0, padx=12, pady=10)
        txt_cons_log.pack(fill="both", expand=True, pady=(0, 10))
        txt_cons_log.insert("1.0", f"✦ EWC Consolidation Daemon Ready.\n• Training base: {sleep_settings.base_model_path}\n"
                            f"• Target Weights: {sleep_settings.lora_adapter_path}\n"
                            f"• Pending Traces: {uncons_count} verified episodes ready for synaptic integration.\n"
                            "Standalone Sleep loads its own training model. Unload chat before starting it.\n")

        btn_bar = tk.Frame(body, bg=self.C["bg_hud"])
        btn_bar.pack(fill="x", pady=(0, 10))

        btn_trigger = tk.Button(
            btn_bar, text="▶ Trigger Sleep Consolidation Now", font=_FONT_BOLD,
            bg=self.C["btn_primary_bg"], fg=self.C["btn_primary_fg"],
            activebackground=self.C["btn_primary_hover"], activeforeground=self.C["btn_primary_fg"],
            relief="flat", bd=0, padx=16, pady=8, cursor="hand2", highlightthickness=0
        )
        btn_trigger.pack(side="left")

        def _run_daemon():
            from core.local_api_ui import api_serving
            if api_serving(self):
                txt_cons_log.insert("end", "\nStop the API server before starting Sleep.\n")
                return
            if (self.active_tab_id != tab_id
                    or getattr(getattr(self, "db", None), "db_path", database_path) != database_path):
                txt_cons_log.insert("end", "\nSelected model changed; reopen Sleep for that model.\n")
                return
            if getattr(self.settings, "learning_implementation", "legacy") != "legacy":
                txt_cons_log.insert("end", "\nLearning implementation changed; reopen Sleep for the selected implementation.\n")
                return
            if (
                getattr(self, "_speed_ui_running", False)
                or getattr(self.engine, "speed_tuning_active", False)
                or getattr(self, "_sleep_consolidating", False)
                or getattr(self, "is_generating", False)
                or getattr(self, "_model_load_in_progress", False)
            ):
                txt_cons_log.insert("end", "\nWait for the active speed test or consolidation to finish.\n")
                return
            if (getattr(self, "is_model_loaded", False) or getattr(self.engine, "is_model_loaded", False)
                    or getattr(self, "_model_unload_pending", False)
                    or getattr(self, "_strata_unload_pending", False)
                    or getattr(self, "_native_unload_pending", False)):
                txt_cons_log.insert("end", "\nUnload the chat model first so standalone Sleep does not allocate a second model.\n")
                return
            if not selected_source and not self.settings.use_mock:
                txt_cons_log.insert("end", "\nThis selection has no training source. Select a trainable model and reopen Sleep.\n")
                return
            if not self.settings.use_mock and not selected_info.get("gguf_training_base_model_id"):
                from core.controller_runtime import resolve_controller_runtime
                runtime = resolve_controller_runtime(selected_info, str(selected_source))
                if runtime.startswith("mlx") or runtime in {"jang_vlm", "jang-vlm", "repo_mlx_vlm", "gguf", "bitnet"}:
                    txt_cons_log.insert("end", "\nStandalone Legacy Sleep requires a compatible Transformers training base. "
                                        "This selected packed model uses its native runtime; use Managed or Hybrid Sleep "
                                        "to train the loaded model without substituting another base.\n")
                    return
            self._sleep_consolidating = True
            generating = getattr(self, "_set_generating_state", None)
            if callable(generating):
                generating(True)
            else:
                self.is_generating = True
            btn_trigger.configure(state="disabled", text="⏳ Consolidating Weights...")
            txt_cons_log.insert("end", "\n[*] Initiating EWC Consolidation Cycle...\n")
            txt_cons_log.see("end")

            def finish(report, pending):
                try:
                    self._update_telemetry()
                    if modal.winfo_exists():
                        txt_cons_log.insert("end", report)
                        txt_cons_log.see("end")
                        lbl_uncons.configure(text=f"📬 Pending verified episodes: {pending}")
                        btn_trigger.configure(state="normal", text="▶ Trigger Sleep Consolidation Now")
                finally:
                    self._sleep_consolidating = False
                    if callable(generating):
                        generating(False)
                    else:
                        self.is_generating = False

            def _worker():
                daemon = None
                try:
                    daemon = SleepConsolidationDaemon(settings=sleep_settings, use_mock=sleep_settings.use_mock)
                    res = daemon.run_consolidation_cycle()
                    if res["status"] == "success":
                        report = (f"[✓] Cycle Complete! Memories Consolidated: {res['memories_consolidated']} "
                                  f"({res['execution_time_seconds']:.2f}s)\n"
                                  f"• Average Task Loss: {res['avg_task_loss']:.4f}\n"
                                  f"• Average EWC Penalty: {res['avg_ewc_loss']:.4f}\n"
                                  f"• Adapter Checkpoint: Saved to {res['adapter_saved_to']}\n")
                    else:
                        report = f"Sleep {res['status']}: {res.get('reason') or res['status']}\n"
                except Exception as exc:
                    report = f"[!] Consolidation failed: {type(exc).__name__}: {exc}\n"
                finally:
                    close = getattr(daemon, "close", None)
                    if callable(close):
                        try:
                            close()
                        except Exception as error:
                            report += f"[!] Sleep cleanup failed: {type(error).__name__}: {error}\n"
                    daemon = None
                pending = pending_count()
                events = getattr(self, "_event_queue", None)
                if events is not None:
                    events.put(("ui_callback", lambda: finish(report, pending)))
                else:
                    self.root.after(0, lambda: finish(report, pending))

            self._generation_worker = threading.Thread(target=_worker, name="standalone-model-sleep", daemon=True)
            self._generation_worker.start()

        btn_trigger.configure(command=_run_daemon)

    def _on_open_managed_sleep_consolidation_panel(self):
        """Opens live sleep consolidation & parameter update monitor."""
        if self.models_config.get(self.active_tab_id, {}).get("inference_only"):
            messagebox.showinfo("Inference Only", "EAGLE-4 server connections do not train model weights."
                                if self.models_config[self.active_tab_id].get("eagle4_server") else
                                "Qwen4 server connections do not train model weights."
                                if self.models_config[self.active_tab_id].get("qwen4_server") else
                                "Select a trainable model to consolidate dialogue into weights. Strata keeps your conversation as text.")
            return
        modal = tk.Toplevel(self.root)
        modal.title("Sleep Consolidation Control Panel (EWC-LoRA)")
        fit_window_to_screen(modal, 780, 580, min_width=640, min_height=440)
        modal.configure(bg=self.C["bg_hud"])
        modal.transient(self.root)

        hdr = tk.Frame(modal, bg=self.C["bg_hud"])
        hdr.pack(fill="x", padx=20, pady=12)

        tk.Label(hdr, text="💤 Sleep Consolidation & EWC Parametric Updates", font=_FONT_H2, bg=self.C["bg_hud"], fg=self.C["accent_purple"]).pack(anchor="w")

        body = tk.Frame(modal, bg=self.C["bg_hud"])
        body.pack(fill="both", expand=True, padx=20, pady=6)

        # Status cards
        cards_row = tk.Frame(body, bg=self.C["bg_hud"])
        cards_row.pack(fill="x", pady=(0, 10))

        tab_id = self.active_tab_id
        service = self.engine.awake_consolidator
        backend = service.engine
        scope = getattr(self.engine, "learning_scope", None)
        database = getattr(getattr(self, "learner", None), "db", None)
        source_mode = tk.StringVar(master=modal, value="Verified episodes (original Sleep/EWC)"
                                   if database is not None else "Current chat exchanges")

        def pending_items():
            if source_mode.get() == "Verified episodes (original Sleep/EWC)":
                return service.pending_verified_episodes(database)
            return service.pending_exchanges(self.chat_history.get(tab_id, []))

        try:
            pending = str(pending_items())
        except (RuntimeError, ValueError, OSError, sqlite3.Error) as error:
            pending = f"Unavailable ({error})"
        source_label = "verified episodes" if database is not None else "complete exchanges"
        lbl_uncons = self._make_badge(cards_row, f"Pending {source_label}: {pending}")
        self._make_badge(cards_row, f"Active backend: {backend_label(backend)}")

        source_row = tk.Frame(body, bg=self.C["bg_hud"])
        source_row.pack(fill="x", pady=(0, 6))
        tk.Label(source_row, text="Learn from:", bg=self.C["bg_hud"], fg=self.C["text_main"],
                 font=_FONT_SMALL).pack(side="left", padx=(0, 8))
        choices = (("Verified episodes (original Sleep/EWC)", "Current chat exchanges")
                   if database is not None else ("Current chat exchanges",))
        source_choice = ttk.Combobox(source_row, textvariable=source_mode, width=36, state="readonly",
                                    values=choices)
        source_choice.pack(side="left")
        target_name = self.models_config.get(tab_id, {}).get("short_name", tab_id)
        scope_name = getattr(scope, "kind", "model")
        if getattr(scope, "key", ""):
            scope_name += ": " + scope.key
        tk.Label(body, text=f"Target: {target_name} · {scope_name}", bg=self.C["bg_hud"],
                 fg=self.C["text_muted"], font=_FONT_TINY, anchor="w", wraplength=700).pack(fill="x")

        # Progress / Output Log Area
        tk.Label(body, text="📈 Live Sleep Consolidation Progress & Parameter Shift:", font=_FONT_SMALL, bg=self.C["bg_hud"], fg=self.C["text_main"]).pack(anchor="w", pady=(8, 2))
        txt_cons_log = tk.Text(body, height=12, bg=self.C["code_bg"], fg=self.C["code_fg"], font=_FONT_MONO, bd=0, padx=12, pady=10)
        txt_cons_log.pack(fill="both", expand=True, pady=(0, 10))
        txt_cons_log.insert("1.0", "Verified episodes replays this model and learning implementation's queue of verified solutions into its selected memory scope. "
                            "Earlier shared records remain separate in the read-only history; accepted updates acknowledge only this model's trained rows. "
                            "Current chat exchanges consolidates completed dialogue after a validated parameter update, without automatic recall quizzes. "
                            "The transcript remains available in chat.\n")

        def _refresh_pending(_event=None):
            try:
                pending = str(pending_items())
            except (RuntimeError, ValueError, OSError, sqlite3.Error):
                pending = "Unavailable"
            label = "verified episodes" if source_mode.get().startswith("Verified") else "complete exchanges"
            lbl_uncons.configure(text=f"Pending {label}: {pending}")

        source_choice.bind("<<ComboboxSelected>>", _refresh_pending)


        btn_bar = tk.Frame(body, bg=self.C["bg_hud"])
        btn_bar.pack(fill="x", pady=(0, 10))

        btn_trigger = tk.Button(
            btn_bar, text="▶ Trigger Sleep Consolidation Now", font=_FONT_BOLD,
            bg=self.C["btn_primary_bg"], fg=self.C["btn_primary_fg"],
            activebackground=self.C["btn_primary_hover"], activeforeground=self.C["btn_primary_fg"],
            relief="flat", bd=0, padx=16, pady=8, cursor="hand2", highlightthickness=0
        )
        btn_trigger.pack(side="left")

        def _run_sleep():
            from core.local_api_ui import api_serving
            if api_serving(self):
                txt_cons_log.insert("end", "\nStop the API server before starting Sleep.\n")
                return
            if any(getattr(self, flag, False) for flag in (
                    "_model_unload_in_progress", "_model_unload_pending",
                    "_strata_unload_pending", "_native_unload_pending")):
                txt_cons_log.insert("end", "\nFinish unloading the current model before starting Sleep. "
                                    "Use Retry unload if cleanup is incomplete, then load the model and reopen this panel.\n")
                txt_cons_log.see("end")
                return
            if (self.active_tab_id != tab_id or service.engine is not backend
                    or self.engine.awake_consolidator is not service
                    or getattr(self, "db", database) is not database
                    or getattr(self.engine, "learning_scope", None) != scope
                    or not service._real_training_ready()):
                txt_cons_log.insert("end", "\nSelect and load a trainable backend, then reopen this panel.\n")
                return
            if (self.is_generating or self.multimodal.busy or getattr(self, "_model_load_in_progress", False)
                    or getattr(getattr(self, "agent_runtime", None), "busy", False)
                    or getattr(self, "_speed_ui_running", False) or getattr(self.engine, "speed_tuning_active", False)
                    or getattr(self, "_sleep_consolidating", False)):
                txt_cons_log.insert("end", "\nFinish the current model operation before starting sleep.\n")
                return
            self._sleep_consolidating = True
            self.cancel_event.clear()
            self._set_generating_state(True)
            verified_episodes = source_mode.get() == "Verified episodes (original Sleep/EWC)"
            transcript = self.chat_history.get(tab_id, [])
            source_choice.configure(state="disabled")
            btn_trigger.configure(state="disabled", text="Consolidating…")

            def _finish(message):
                self._sleep_consolidating = False
                self._set_generating_state(False)
                if modal.winfo_exists():
                    txt_cons_log.insert("end", message + "\n")
                    txt_cons_log.see("end")
                    btn_trigger.configure(state="normal", text="▶ Trigger Sleep Consolidation Now")
                    source_choice.configure(state="readonly")
                    _refresh_pending()
                self._update_telemetry()
                self._check_and_run_next_queue()

            def _worker():
                try:
                    if verified_episodes:
                        res = service.sleep_verified_episodes(database, settings=self.settings,
                                                              cancel_event=self.cancel_event)
                    else:
                        res = service.sleep(transcript, cancel_event=self.cancel_event)
                    if res["status"] == "idle":
                        message = "No pending verified episodes." if verified_episodes else "No pending complete exchanges."
                    elif res.get("recovered"):
                        message = (f"Recovered the committed checkpoint and acknowledged {res['memories_consolidated']} episode(s); "
                                   f"no additional training ran.\nCheckpoint: {res['adapter_saved_to']}")
                    elif res["status"] == "retained":
                        message = (f"Weights updated; the exchanges remain in active context. "
                                   f"{res.get('retirement_reason', 'The update has not retired these exchanges.')}\n"
                                   f"Checkpoint: {res['adapter_saved_to']}")
                    else:
                        unit = "episode(s)" if verified_episodes else "exchange(s)"
                        message = (f"Consolidated {res['memories_consolidated']} {unit} in "
                                   f"{res['execution_time_seconds']:.2f}s. Weight drift {res['parameter_drift_l2']:.6g}.\n"
                                   f"Checkpoint: {res['adapter_saved_to']}")
                except Exception as error:
                    message = f"Consolidation stopped: {error}"
                self._event_queue.put(("ui_callback", lambda: _finish(message)))

            self._generation_worker = threading.Thread(target=_worker, name="active-model-sleep", daemon=True)
            self._generation_worker.start()

        btn_trigger.configure(command=_run_sleep)

    def _on_open_dsl_playground(self):
        """Opens interactive DSL & RLVR Sandbox testing playground."""
        modal = tk.Toplevel(self.root)
        modal.title("Interactive DSL & RLVR Sandbox Playground")
        fit_window_to_screen(modal, 820, 580, min_width=700, min_height=460)
        modal.configure(bg=self.C["bg_hud"])
        modal.transient(self.root)

        hdr = tk.Frame(modal, bg=self.C["bg_hud"])
        hdr.pack(fill="x", padx=16, pady=10)

        tk.Label(hdr, text="🧪 Interactive DSL & RLVR Sandbox Playground", font=_FONT_H2, bg=self.C["bg_hud"], fg=self.C["accent_yellow"]).pack(side="left")

        # Selector toolbar
        tool_bar = tk.Frame(modal, bg=self.C["bg_card"], highlightbackground=self.C["border"], highlightthickness=1)
        tool_bar.pack(fill="x", padx=16, pady=(0, 10))

        tk.Label(tool_bar, text="Mode:", font=_FONT_SMALL, bg=self.C["bg_card"], fg=self.C["text_main"]).pack(side="left", padx=(10, 4), pady=6)
        dsl_var = tk.StringVar(value="TensorGraphDSL")
        opt_dsl = ttk.Combobox(tool_bar, textvariable=dsl_var, values=["TensorGraphDSL", "GlyphScript", "Python Sandbox"], width=18, state="readonly")
        opt_dsl.pack(side="left", padx=4, pady=6)

        tk.Label(tool_bar, text="Memory Cap: 512 MB | Timeout: 4.0s", font=_FONT_TINY, bg=self.C["bg_card"], fg=self.C["text_muted"]).pack(side="left", padx=(14, 0))

        btn_canvas = tk.Button(tool_bar, text="Send to AI Canvas", font=_FONT_TINY_BOLD, bg=self.C["btn_bg"], fg=self.C["btn_fg"], activebackground=self.C["btn_hover"], activeforeground=self.C["btn_fg"], relief="flat", bd=0, padx=8, pady=3, cursor="hand2", highlightthickness=0)
        btn_canvas.pack(side="right", padx=6)
        from core.responsive_toolbar import install_wrapping_controls
        install_wrapping_controls(tool_bar)

        paned = tk.PanedWindow(modal, orient="vertical", bg=self.C["border"], sashwidth=4, bd=0)
        paned.pack(fill="both", expand=True, padx=16, pady=(0, 10))

        # Editor
        edit_frame = tk.Frame(paned, bg=self.C["bg_card"])
        paned.add(edit_frame, height=220, minsize=85, stretch="always")
        tk.Label(edit_frame, text="✏️ DSL Expression / Python Code Block:", font=_FONT_SMALL, bg=self.C["bg_card"], fg=self.C["text_muted"]).pack(anchor="w", padx=10, pady=(6, 2))
        txt_code = tk.Text(edit_frame, bg=self.C["code_bg"], fg=self.C["code_fg"], font=_FONT_MONO, bd=0, padx=10, pady=8)
        txt_code.pack(fill="both", expand=True, padx=10, pady=(0, 8))
        txt_code.insert("1.0", "[2, 4, 6] >>~fold(1) <#>scale(3)")

        # Result pane
        res_frame = tk.Frame(paned, bg=self.C["bg_card"])
        paned.add(res_frame, height=180, minsize=85, stretch="always")
        tk.Label(res_frame, text="📊 Sandbox Execution Output & Status:", font=_FONT_SMALL, bg=self.C["bg_card"], fg=self.C["text_muted"]).pack(anchor="w", padx=10, pady=(6, 2))
        txt_out = tk.Text(res_frame, bg=self.C["code_bg"], fg=self.C["code_fg"], font=_FONT_MONO, bd=0, padx=10, pady=8)
        txt_out.pack(fill="both", expand=True, padx=10, pady=(0, 8))

        btn_run = tk.Button(modal, text="▶ Run in Sandbox", font=_FONT_BOLD, bg=self.C["btn_primary_bg"], fg=self.C["btn_primary_fg"], activebackground=self.C["btn_primary_hover"], activeforeground=self.C["btn_primary_fg"], relief="flat", bd=0, padx=18, pady=8, cursor="hand2", highlightthickness=0)
        btn_run.pack(side="bottom", before=paned, padx=16, pady=(0, 12), anchor="w")

        def _on_mode_change(event):
            m = dsl_var.get()
            txt_code.delete("1.0", "end")
            if m == "TensorGraphDSL":
                txt_code.insert("1.0", "[2, 4, 6] >>~fold(1) <#>scale(3)")
            elif m == "GlyphScript":
                txt_code.insert("1.0", "RULE: DAG_MONOTONIC_FLOW\nA -> B (5)\nB -> C (3)\nINVARIANT: ALL(weight > 0)\n")
            else:
                txt_code.insert("1.0", "def factorial(n):\n    return 1 if n <= 1 else n * factorial(n - 1)\n\nassert factorial(5) == 120\nprint('Factorial(5) =', factorial(5))\n")

        def _execute():
            m = dsl_var.get().lower().replace(" sandbox", "").replace("dsl", "")
            code_text = txt_code.get("1.0", "end").strip()
            from core.dsl_engine import InteractiveDSLPlayground
            runner = InteractiveDSLPlayground()
            res = runner.execute_dsl(m, code_text)
            txt_out.delete("1.0", "end")
            status = "✓ PASSED" if res["passed"] else "✗ FAILED"
            txt_out.insert("1.0", f"[{status}] Execution Time: {res['execution_time_ms']:.2f}ms | Exit Code: {res['exit_code']}\n")
            if res["stdout"]:
                txt_out.insert("end", f"\n--- STDOUT ---\n{res['stdout']}\n")
            if res["stderr"]:
                txt_out.insert("end", f"\n--- STDERR ---\n{res['stderr']}\n")

        def _send_to_canvas():
            code_text = txt_code.get("1.0", "end").strip()
            self._open_in_canvas(code_text)
            modal.destroy()

        opt_dsl.bind("<<ComboboxSelected>>", _on_mode_change)
        btn_run.configure(command=_execute)
        btn_canvas.configure(command=_send_to_canvas)

    def _on_show_memory_telemetry_dialog(self):
        """Displays interactive granular memory telemetry modal (App vs Model vs System RAM)."""
        modal = tk.Toplevel(self.root)
        modal.title("💾 System & AI Model Memory Telemetry")
        fit_window_to_screen(modal, 680, 580, min_width=640, min_height=440)
        modal.configure(bg=self.C["bg_app"])
        modal.transient(self.root)
        modal.grab_set()

        hdr = tk.Frame(modal, bg=self.C["bg_hud"], padx=16, pady=12)
        hdr.pack(fill="x")
        tk.Label(hdr, text="📊 Live Memory Allocation Profile", font=_FONT_TITLE, bg=self.C["bg_hud"], fg=self.C["text_main"]).pack(anchor="w")
        tk.Label(hdr, text="App footprint, owned workers and system memory", font=_FONT_SMALL, bg=self.C["bg_hud"], fg=self.C["text_muted"]).pack(anchor="w")

        body = tk.Frame(modal, bg=self.C["bg_app"], padx=16, pady=12)
        body.pack(fill="both", expand=True)

        lbl_info = tk.Label(body, text="", font=_FONT_MONO, bg=self.C["bg_chat"], fg=self.C["text_main"], justify="left", padx=12, pady=12, relief="flat", bd=1)
        lbl_info.pack(fill="both", expand=True)

        def _refresh_telemetry():
            try:
                owned_pids = self._owned_runtime_pids()
                mem = (SystemMemoryWatchdog.get_detailed_memory_breakdown(owned_pids=owned_pids)
                       if owned_pids else SystemMemoryWatchdog.get_detailed_memory_breakdown())
                app_total = (f"{mem['total_allocated_gb']:.2f} GiB" if mem.get("process_memory_known", True)
                             else "unavailable")
                host = (f"{mem['system_used_gb']:.1f} / {mem['system_total_gb']:.1f} GiB "
                        f"({mem['system_percent']:.1f}%), {mem['system_free_gb']:.1f} GiB available"
                        if mem.get("system_memory_known", True) else "unavailable")
                kv_text = (f"{mem['kv_cache_bytes'] / 1024**2:.1f} MiB measured"
                           if mem.get("kv_cache_bytes") else "not reported separately")
                text = (
                    f"• AI RAM total               : {app_total}\n"
                    f"• Agent KV (included)        : {kv_text}\n"
                    f"• App footprint              : {mem.get('app_footprint_gb', mem['app_rss_gb']):.2f} GiB\n"
                    f"• Owned workers              : {mem.get('owned_process_footprint_gb', 0):.2f} GiB "
                    f"({mem.get('owned_process_count', 0)} processes)\n"
                    f"• App resident pages (RSS)   : {mem['app_rss_gb']:.2f} GiB\n\n"
                    f"• MLX active tensors         : {mem['model_metal_active_gb']:.2f} GiB\n"
                    f"• MLX historical active peak : {mem['model_metal_peak_gb']:.2f} GiB\n"
                    f"• MLX reusable cache         : {mem['model_metal_cache_gb']:.2f} GiB\n"
                    "  MLX counters overlap process memory; they are not added again.\n\n"
                    f"• Host RAM                   : {host}\n"
                    "  macOS uses physical footprint when available; otherwise RSS."
                )
                lbl_info.configure(text=text, wraplength=max(280, modal.winfo_width() - 70))
            except Exception as exc:
                lbl_info.configure(text=f"Memory telemetry unavailable: {type(exc).__name__}: {exc}")
            if modal.winfo_exists():
                modal.after(1000, _refresh_telemetry)

        _refresh_telemetry()

        footer = tk.Frame(modal, bg=self.C["bg_hud"], padx=16, pady=10)
        footer.pack(side="bottom", before=body, fill="x")

        def _trim_cache():
            SystemMemoryWatchdog.reclaim_process_memory()
            _refresh_telemetry()

        btn_trim = tk.Button(
            footer, text="🧹 Trim Cache", font=_FONT_TINY_BOLD,
            bg=self.C["btn_primary_bg"], fg=self.C["btn_primary_fg"],
            activebackground=self.C["btn_primary_hover"], activeforeground=self.C["btn_primary_fg"],
            relief="flat", bd=0, padx=12, pady=6, cursor="hand2",
            command=_trim_cache
        )
        btn_trim.pack(side="left", padx=4)

        btn_close = tk.Button(
            footer, text="Close", font=_FONT_SMALL,
            bg=self.C["btn_bg"], fg=self.C["btn_fg"],
            activebackground=self.C["btn_hover"], activeforeground=self.C["btn_fg"],
            relief="flat", bd=0, padx=12, pady=6, cursor="hand2",
            command=modal.destroy
        )
        btn_close.pack(side="right", padx=4)



# Pass the actual module: the packaged launcher runs this file as __main__.
# Registration failures are rolled back and shown in the log and main window.
from core.gui_extensions import install_gui_extensions
GUI_EXTENSION_FAILURES = install_gui_extensions(sys.modules[__name__])


# Aliases for backward compatibility
ChatbotAppGUI = SmartAIChatbotApp
AutonomousReasoningApp = SmartAIChatbotApp
DesktopAppGUI = SmartAIChatbotApp


def launch_app(settings: Optional[Settings] = None):
    """Entry point to launch the Smart AI Studio."""
    terminate_existing_app_instances()
    root = tk.Tk()
    app = SmartAIChatbotApp(root, settings=settings)
    root.mainloop()


if __name__ == "__main__":
    launch_app()
