"""Compact clickable tool call/result cards; full data stays in the archive."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk


def show_tool_details(parent, exchange):
    dialog = tk.Toplevel(parent)
    dialog.title("Tool: " + str(exchange.get("name", "tool")))
    dialog.geometry("920x640")
    frame = ttk.Frame(dialog)
    frame.pack(fill="both", expand=True)
    text = tk.Text(frame, wrap="word")
    scrollbar = ttk.Scrollbar(frame, command=text.yview)
    text.configure(yscrollcommand=scrollbar.set)
    scrollbar.pack(side="right", fill="y")
    text.pack(fill="both", expand=True)
    text.insert("end", "Exact assistant call:\n" + str(exchange.get("call", ""))
                + "\n\nActual result (" + ("pending" if exchange.get("pending") else "success" if exchange.get("ok") else "failed") + "):\n"
                + str(exchange.get("result", "")))
    text.configure(state="disabled")
    return dialog


def append_tool_card(stream, exchange):
    """An embedded button avoids raw executable tags in user-facing prose."""
    label = ("Tool requested (result unavailable)" if exchange.get("pending")
             else "Used tool" if exchange.get("ok") else "Used tool (failed)")
    button = ttk.Button(stream, text="⚙ " + label + " · " + str(exchange.get("name", "tool")),
                        command=lambda: show_tool_details(stream, exchange))
    stream.window_create("end", window=button)
    stream.insert("end", "\n")
    return button
