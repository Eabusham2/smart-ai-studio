"""Compact clickable tool call/result cards; full data stays in the archive."""
from __future__ import annotations

import json
import tkinter as tk
from tkinter import ttk, font as tkfont


def stream_colors(parent):
    return parent.cget("background"), parent.cget("foreground")


def show_tool_details(parent, exchange):
    dialog = tk.Toplevel(parent)
    name = str(exchange.get("name", "tool"))
    dialog.title("Tool details · " + name)
    dialog.geometry("920x640")
    bg, fg = stream_colors(parent)
    dialog.configure(bg=bg)
    frame = ttk.Frame(dialog)
    frame.pack(fill="both", expand=True, padx=12, pady=12)
    base = tkfont.nametofont("TkDefaultFont", root=parent)
    family = base.actual("family")
    text = tk.Text(frame, wrap="word", bg=bg, fg=fg, bd=0,
                   highlightthickness=0, padx=14, pady=10, font=(family, 11))
    scrollbar = ttk.Scrollbar(frame, command=text.yview)
    text.configure(yscrollcommand=scrollbar.set)
    scrollbar.pack(side="right", fill="y")
    text.pack(fill="both", expand=True)
    from core.best_work import split_selected_action
    _, action, _ = split_selected_action(str(exchange.get("call", "")))
    text.tag_configure("heading", font=(family, 13, "bold"), spacing1=13, spacing3=5)
    text.tag_configure("label", font=(family, 10, "bold"), spacing1=6)
    text.tag_configure("raw", font=(tkfont.nametofont("TkFixedFont", root=parent).actual("family"), 10))
    text.insert("end", name + "\n", "heading")
    text.insert("end", "Parameters\n", "heading")
    if action is not None:
        for key, value in action[2].items():
            text.insert("end", str(key).replace("_", " ").title() + "\n", "label")
            text.insert("end", (value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)) + "\n")
        if not action[2]:
            text.insert("end", "None\n")
    else:
        text.insert("end", "Unable to decode parameters. See exact call below.\n")
    status = "Pending" if exchange.get("pending") else "Success" if exchange.get("ok") else "Failed"
    text.insert("end", "Result · " + status + "\n", "heading")
    result = str(exchange.get("result", ""))
    try:
        formatted = json.dumps(json.loads(result), ensure_ascii=False, indent=2)
    except (ValueError, TypeError):
        formatted = result
    text.insert("end", formatted + "\n")
    if formatted != result:
        text.insert("end", "Exact result\n", "heading")
        text.insert("end", result + "\n")
    text.insert("end", "Exact assistant call\n", "heading")
    text.insert("end", str(exchange.get("call", "")), "raw")
    text.configure(state="disabled")
    return dialog


def append_tool_card(stream, exchange):
    """An embedded button avoids raw executable tags in user-facing prose."""
    label = ("Tool requested (result unavailable)" if exchange.get("pending")
             else "Used tool" if exchange.get("ok") else "Used tool (failed)")
    # Transcript-only style; do not resize any other application controls.
    style = ttk.Style(stream)
    base = tkfont.nametofont("TkDefaultFont", root=stream)
    style.configure("ChatTool.TButton", font=(base.actual("family"), max(1, abs(base.actual("size")) - 1), "bold"))
    button = ttk.Button(stream, style="ChatTool.TButton", text="⚙ " + label + " · " + str(exchange.get("name", "tool")) + "  ›",
                        command=lambda: show_tool_details(stream, exchange))
    stream.window_create("end", window=button)
    stream.insert("end", "\n")
    return button
