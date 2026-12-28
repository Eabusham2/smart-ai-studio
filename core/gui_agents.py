"""Desktop agent navigation. The main chat keeps its own stream, draft and bindings."""
from __future__ import annotations

import threading
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

from core.agent_runtime import AgentRuntime
from core.gui_session_preferences import remember_session_preferences
from core.responsive_toolbar import install_wrapping_controls


class AgentPanel:
    def __init__(self, app, ui):
        self.app, self.ui = app, ui
        self.changed = threading.Event()  # Worker notifications never enter Tk.
        prefs = getattr(app, "_session_preferences", {})
        self.runtime = AgentRuntime(limit=prefs.get("agent_limit", 4), on_change=self.changed.set)
        self.pro = prefs.get("subagent_pro")
        self.passes = prefs.get("subagent_passes")
        self.target = "main"
        self.drafts = {}
        self.roster = self.rows = ()
        self.next_refresh = 0.0

    def toolbar(self, parent):
        self.count = tk.Button(parent, text=f"Agents 0/{self.runtime.limit}", font=self.ui._FONT_TINY_BOLD,
                               command=self.toggle, fg=self.app.C["accent_cyan"])
        self.count.pack(side="left")
        self.limit_button = tk.Button(parent, text="Set limit…", font=self.ui._FONT_TINY_BOLD,
                                      command=self.set_limit)
        self.limit_button.pack(side="left")

    def set_limit(self):
        value = simpledialog.askinteger("Agent limit", "Maximum concurrent agents:",
                                        initialvalue=self.runtime.snapshot()["limit"], minvalue=1,
                                        parent=self.app.root)
        if value is not None:
            try:
                self.runtime.set_limit(value)
                remember_session_preferences(self.app, agent_limit=value)
            except ValueError as exc:
                messagebox.showwarning("Agent limit", str(exc), parent=self.app.root)
            self.refresh()

    def mount(self):
        c, ui = self.app.C, self.ui
        self.side = tk.Frame(self.app.main_container, bg=c["bg_hud"])
        self.side.pack(side="left", fill="y", padx=(12, 0), pady=(4, 10))
        self.workspace = tk.Frame(self.app.main_container, bg=c["bg_app"])
        self.workspace.pack(fill="both", expand=True)
        self.main = tk.Button(self.side, text="Main chat", command=lambda: self.select("main"),
                              anchor="w", font=ui._FONT_TINY_BOLD, padx=12, pady=10)
        self.main.pack(fill="x", padx=6, pady=6)
        self.group = tk.Button(self.side, text="Group chat", command=lambda: self.select("group"),
                               anchor="w", font=ui._FONT_TINY_BOLD, padx=12, pady=10)
        self.group.pack(side="bottom", fill="x", padx=6, pady=6)
        tk.Label(self.side, text="AGENTS", font=ui._FONT_TINY_BOLD, bg=c["bg_hud"],
                 fg=c["text_placeholder"]).pack(anchor="w", padx=16, pady=(12, 3))
        self.list = tk.Text(self.side, bg=c["bg_hud"], fg=c["text_main"], bd=0, width=21, height=1,
                            wrap="word", cursor="hand2", padx=10, pady=5, highlightthickness=0,
                            font=ui._FONT_SMALL, state="disabled")
        self.list.pack(fill="both", expand=True, padx=6)
        self.list.tag_configure("name", spacing1=9, font=ui._FONT_TINY_BOLD)
        self.list.tag_configure("state", spacing3=8, font=ui._FONT_TINY, foreground=c["accent_green"])
        self.list.tag_configure("selected", background=c["bg_card_hover"], foreground=c["accent_cyan"])
        self.list.bind("<Button-1>", self._pick)
        self.view = tk.Frame(self.workspace, bg=c["bg_chat"])
        header = tk.Frame(self.view, bg=c["bg_hud"])
        header.pack(fill="x")
        self.stop = tk.Button(header, text="Stop", font=ui._FONT_TINY_BOLD, fg=c["accent_red"],
                              command=lambda: self.runtime.stop(None if self.target == "group" else self.target))
        self.title = tk.Label(header, bg=c["bg_hud"], fg=c["text_main"], font=ui._FONT_H3, anchor="w")
        self.title.pack(fill="x", padx=18, pady=(10, 1))
        self.detail = tk.Label(header, bg=c["bg_hud"], fg=c["accent_cyan"], font=ui._FONT_TINY, anchor="w")
        self.detail.pack(fill="x", padx=18, pady=(0, 10))
        composer = tk.Frame(self.view, bg=c["bg_input"])
        composer.pack(side="bottom", fill="x", padx=14, pady=12)
        self.send = tk.Button(composer, font=ui._FONT_TINY_BOLD, bg=c["btn_primary_bg"],
                              fg=c["btn_primary_fg"], command=self.submit, padx=16, pady=10)
        self.send.pack(side="right", padx=10)
        self.entry = tk.Text(composer, height=2, width=1, bg=c["bg_input_inner"], fg=c["text_main"],
                             insertbackground=c["text_main"], font=ui._FONT_SMALL, bd=0,
                             highlightthickness=0, wrap="word", padx=10, pady=8)
        self.entry.pack(fill="x", padx=(10, 0), pady=10)
        self.entry.bind("<Return>", self.submit)
        scroll = tk.Scrollbar(self.view)
        scroll.pack(side="right", fill="y")
        self.log = tk.Text(self.view, bg=c["bg_chat"], fg=c["text_main"], wrap="word", state="disabled",
                           font=ui._FONT_MAIN, bd=0, padx=22, pady=10, highlightthickness=0,
                           yscrollcommand=scroll.set, width=1, height=1)
        scroll.configure(command=self.log.yview)
        self.log.pack(fill="both", expand=True)
        for role, color in (("you", "accent_purple"), ("other", "accent_cyan")):
            self.log.tag_configure(role, foreground=c[color], font=ui._FONT_TINY_BOLD, spacing1=16, spacing3=4)
        self.refresh()
        return self.workspace

    def toggle(self):
        if self.side.winfo_manager():
            self.select("main")
            self.side.pack_forget()
        else:
            self.side.pack(side="left", before=self.workspace, fill="y", padx=(12, 0), pady=(4, 10))

    def _pick(self, event):
        for tag in self.list.tag_names(f"@{event.x},{event.y}"):
            if tag.startswith("agent:"):
                self.select(tag[6:])
        return "break"

    def select(self, target):
        if self.target != "main":
            self.drafts[self.target] = self.entry.get("1.0", "end-1c")
        self.target = target
        self.rows = self.roster = ()
        self.entry.delete("1.0", "end")
        self.entry.insert("end", self.drafts.pop(target, ""))
        if target == "main":
            self.view.place_forget()
            self.app.txt_input.focus_set()
        else:
            self.view.place(relwidth=1, relheight=1)
            self.view.lift()
            self.entry.focus_set()
        self.refresh()

    def reset(self):
        self.runtime.reset()
        self.select("main")
        self.drafts.clear()

    def submit(self, event=None):
        if event and event.state & 1:  # Shift + Enter
            return
        text = self.entry.get("1.0", "end-1c").strip()
        if text:
            if not self.app.is_model_loaded or any(getattr(self.app, flag, False) for flag in (
                    "_sleep_consolidating", "_speed_ui_running", "_model_unload_in_progress",
                    "_model_load_in_progress", "_model_unload_pending", "_native_unload_pending",
                    "_strata_unload_pending")):
                self.detail.configure(text="Finish setup or learning and load a chat model first.")
                return "break"
            ok, message = self.runtime.steer(self.target, text)
            if ok:
                self.entry.delete("1.0", "end")
                self.refresh()
            else:
                self.detail.configure(text=message)
        return "break"

    def refresh(self):
        self.changed.clear()
        state = self.runtime.snapshot()
        c = self.app.C
        self.count.configure(text=f"Agents {state['running']}/{state['limit']}")
        agents = {a["id"]: a for a in state["agents"]}
        roster = (self.target, tuple((key, a["name"], a["status"]) for key, a in agents.items()))
        if roster != self.roster:
            self.roster = roster
            for key, widget in (("main", self.main), ("group", self.group)):
                widget.configure(bg=c["bg_card_hover" if self.target == key else "btn_bg"],
                                 fg=c["accent_cyan" if self.target == key else "btn_fg"])
            pos = self.list.yview()[0]
            self.list.configure(state="normal")
            self.list.delete("1.0", "end")
            if not agents:
                self.list.insert("end", "Ask the model to start an agent.")
            for key, name, status in roster[1]:
                tags = ("agent:" + key,) + (("selected",) if key == self.target else ())
                self.list.insert("end", name + "\n", tags + ("name",))
                self.list.insert("end", status.capitalize() + "\n", tags + ("state",))
            self.list.configure(state="disabled")
            self.list.yview_moveto(pos)
        if self.target == "main":
            return
        group = self.target == "group"
        if group:
            name, messages = "Group chat", state["group"]
            detail = "Messages steer all active agents. Idle agents see them on their next turn."
            active = self.runtime.busy
        else:
            agent = agents.get(self.target)
            if not agent:
                return self.select("main")
            name, messages = agent["name"], agent["messages"]
            parent = agents.get(agent["parent"], {}).get("name", "Main chat")
            model = self.app.models_config.get(agent["model"], {}).get("short_name", agent["model"])
            detail = f"{model}   ·   {agent['status'].capitalize()}   ·   Parent: {parent}"
            active = agent["status"] in {"running", "waiting"}
        self.title.configure(text=name)
        self.detail.configure(text=detail)
        self.send.configure(text="Send to all" if group else "Steer")
        self.stop.configure(text="Stop all" if group else "Stop")
        if active:
            self.stop.pack(side="right", padx=14, before=self.title)
        else:
            self.stop.pack_forget()
        labels = {"assistant": name, "user": "Task from " + parent if not group else "You"}
        rows = []
        for m in messages:
            role = m.get("role", "")
            sender = m.get("sender") or labels.get(role, role)
            sender = "You" if sender == "user" else sender
            rows.append(("Group · " + sender if m.get("group") else sender, str(m["content"])))
        if self.rows == rows and self.rows:
            return
        follow = not self.rows or self.log.yview()[1] >= .99
        self.log.configure(state="normal")
        if (self.rows and rows and rows[:-1] == self.rows[:-1] and rows[-1][0] == self.rows[-1][0]
                and rows[-1][1].startswith(self.rows[-1][1])):
            self.log.insert("end", rows[-1][1][len(self.rows[-1][1]):])
        else:
            pos = self.log.yview()[0]
            self.log.delete("1.0", "end")
            for sender, text in rows:
                self.log.insert("end", sender + "\n", "you" if sender.lower() in {"user", "you"} else "other")
                self.log.insert("end", text + "\n")
            if rows:
                self.log.delete("end-2c")
            self.log.yview_moveto(pos)
        self.rows = rows
        self.log.configure(state="disabled")
        if follow:
            self.log.see("end")

    def branch_controls(self, modal):
        row = tk.Frame(modal, bg=self.app.C["bg_hud"])
        row.pack(fill="x", padx=16, pady=(0, 8))
        inherit = tk.BooleanVar(row, value=self.pro is None)
        enabled = tk.BooleanVar(row, value=self.pro is not False)
        passes = tk.StringVar(row, value=str(self.passes or self.app.settings.best_work_passes))

        def update(*_, persist=True):
            self.pro = None if inherit.get() else enabled.get()
            pro.configure(state="disabled" if inherit.get() else "normal")
            number.configure(state="normal" if self.pro else "disabled")
            if self.pro and passes.get().isdecimal() and len(passes.get()) <= 3 and int(passes.get()) > 0:
                self.passes = int(passes.get())
            if persist:
                remember_session_preferences(self.app, subagent_pro=self.pro, subagent_passes=self.passes)

        ttk.Checkbutton(row, text="Subagents use main Pro settings", variable=inherit, command=update).pack(side="left")
        pro = ttk.Checkbutton(row, text="Subagent Pro", variable=enabled, command=update)
        pro.pack(side="left")
        tk.Label(row, text="Passes", font=self.ui._FONT_TINY, bg=self.app.C["bg_hud"],
                 fg=self.app.C["text_main"]).pack(side="left")
        number = ttk.Spinbox(row, from_=1, to=999, width=5, textvariable=passes)
        number.pack(side="left")
        number.bind("<FocusOut>", lambda _: passes.set(str(self.passes or self.app.settings.best_work_passes)))
        passes.trace_add("write", update)
        update(persist=False)
        install_wrapping_controls(row)
