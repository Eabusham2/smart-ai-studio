"""Incremental reasoning markup and stable, reopenable Tk thinking controls.

Only explicit model delimiters (or a chat-template reasoning prefix) start a
thinking section. Ordinary prose is never guessed to be private reasoning.
"""
from __future__ import annotations

import re
import math


_PAIRS = (
    ("<think>", "</think>"), ("<thinking>", "</thinking>"),
    ("<reasoning>", "</reasoning>"), ("<analysis>", "</analysis>"),
    ("<｜begin▁of▁thought｜>", "<｜end▁of▁thought｜>"),
    ("<|channel|>analysis<|message|>", "<|channel|>final<|message|>"),
)
_OPEN = {a.casefold() for a, _ in _PAIRS}
_CLOSE = {b.casefold() for _, b in _PAIRS}
# These are GUI transport controls, not model reasoning markup. They bracket a
# single native invocation; never put them in a model-facing prompt/history.
_ROUND_THINK = "\x1eSMARTAI_ROUND_THINK\x1f"
_ROUND_ANSWER = "\x1eSMARTAI_ROUND_ANSWER\x1f"
REASONING_ROUND_END = "\x1eSMARTAI_ROUND_END\x1f"
_ROUND_CONTROLS = {_ROUND_THINK.casefold(), _ROUND_ANSWER.casefold(),
                   REASONING_ROUND_END.casefold()}
_ROUND_DELIMITER = re.compile("(" + "|".join(map(re.escape, _ROUND_CONTROLS)) + ")", re.IGNORECASE)


def reasoning_round_start(starts_in_thought=False):
    """Begin a display-only native generation round with its template hint."""
    return _ROUND_THINK if starts_in_thought else _ROUND_ANSWER


def strip_reasoning_round_boundaries(text):
    """Remove GUI transport controls before handing content to a model."""
    return _ROUND_DELIMITER.sub("", text)


_TOKENS = tuple(sorted(_OPEN | _CLOSE | _ROUND_CONTROLS | {"```", "~~~", "`"}, key=len, reverse=True))
_DELIMITER = re.compile("|".join(map(re.escape, _TOKENS)), re.IGNORECASE)


class ReasoningParser:
    """Yield text/open/thought/close events without leaking split delimiters."""

    def __init__(self, starts_in_thought=False):
        self.thinking = bool(starts_in_thought)
        self._initial_open = self.thinking
        self.saw_reasoning_marker = False
        self._buffer = ""
        self._fence = None
        self._inline = False
        self._round_provisional = self.thinking
        self._round_has_reasoning = False

    def feed(self, text, *, final=False):
        events = []
        if self._initial_open:
            events.append(("open", ""))
            self._initial_open = False
        self._buffer += str(text)

        def emit(value):
            if value:
                kind = "thought" if self.thinking else "text"
                if events and events[-1][0] == kind:
                    events[-1] = (kind, events[-1][1] + value)
                else:
                    events.append((kind, value))

        while self._buffer:
            lowered = self._buffer.casefold()
            match = _DELIMITER.search(self._buffer)
            if match is None:
                # Retain only a possible delimiter suffix, not a growing answer.
                pending = 0
                for length in range(1, min(len(lowered), max(map(len, _TOKENS))) + 1):
                    if any(token.startswith(lowered[-length:]) for token in _TOKENS):
                        pending = length
                if final and not (pending >= 3 and self._buffer[-pending:].startswith("<")):
                    pending = 0
                emit(self._buffer[:-pending] if pending else self._buffer)
                self._buffer = self._buffer[-pending:] if pending and not final else ""
                break
            position, token = match.start(), match.group().casefold()
            # A backtick at the end could still become a fenced-code delimiter.
            tail = self._buffer[position:].casefold()
            if not final and any(candidate.startswith(tail) and len(candidate) > len(tail)
                                 for candidate in _TOKENS):
                emit(self._buffer[:position])
                self._buffer = self._buffer[position:]
                break
            emit(self._buffer[:position])
            raw = match.group()
            self._buffer = self._buffer[match.end():]
            if token in _ROUND_CONTROLS:
                # Native rounds are independent; stale inline/fenced markup and
                # prompt-owned reasoning state must not bleed into the next.
                if self.thinking:
                    self.thinking = False
                    events.append(("close", ""))
                    if self._round_provisional and not self._round_has_reasoning:
                        events.append(("round_unmarked", ""))
                self._round_provisional = False
                self._round_has_reasoning = False
                self._fence = None
                self._inline = False
                if token != REASONING_ROUND_END.casefold():
                    events.append(("round_start", ""))
                    self.thinking = token == _ROUND_THINK.casefold()
                    self._round_provisional = self.thinking
                    if self.thinking:
                        events.append(("open", ""))
                else:
                    events.append(("round_end", ""))
            elif token in {"```", "~~~"}:
                if self._fence == token:
                    self._fence = None
                elif self._fence is None and not self._inline:
                    self._fence = token
                emit(raw)
            elif token == "`":
                if self._fence is None:
                    self._inline = not self._inline
                emit(raw)
            elif self._fence is not None or self._inline:
                emit(raw)
            elif token in _OPEN:
                self.saw_reasoning_marker = True
                self._round_has_reasoning = True
                if not self.thinking:
                    self.thinking = True
                    events.append(("open", ""))
            elif token in _CLOSE:
                self.saw_reasoning_marker = True
                self._round_has_reasoning = True
                if self.thinking:
                    self.thinking = False
                    events.append(("close", ""))
                else:
                    events.append(("close_unopened", ""))
        if final and self.thinking:
            self.thinking = False
            events.append(("close", ""))
        return events


def reasoning_segments(text, *, starts_in_thought=False, unmarked_as_answer=False):
    """Return interleaved (is_thought, text) segments for replay and storage."""
    if _ROUND_DELIMITER.search(text):
        # Reparse each native round independently. In particular, a close
        # delimiter without an open belongs to the beginning of *that* round,
        # not to preceding assistant answers or tool results.
        segments, hint = [], starts_in_thought
        for part in _ROUND_DELIMITER.split(text):
            token = part.casefold()
            if token in _ROUND_CONTROLS:
                hint = token == _ROUND_THINK.casefold()
            elif part:
                segments.extend(reasoning_segments(
                    part, starts_in_thought=hint, unmarked_as_answer=unmarked_as_answer))
        return segments
    parser = ReasoningParser(starts_in_thought)
    events = parser.feed(text, final=True)
    if unmarked_as_answer and starts_in_thought and not parser.saw_reasoning_marker:
        # A template hint is provisional: a runtime may emit an ordinary
        # answer with no reasoning delimiters. Do not hide that entire reply.
        # Internal candidate parsing retains its strict default instead.
        return [(False, text)] if text else []
    controls = [kind for kind, _ in events if kind in {"open", "close_unopened"}]
    # Some tokenizers include the opening tag in the prompt, not the output.
    # The parser's code-literal protection also applies to this inference.
    if not starts_in_thought and controls and controls[0] == "close_unopened":
        events = ReasoningParser(True).feed(text, final=True)
    segments = []
    for kind, value in events:
        if kind == "open":
            segments.append((True, ""))
            continue
        if kind not in {"text", "thought"}:
            continue
        is_thought = kind == "thought"
        if segments and segments[-1][0] == is_thought:
            segments[-1] = (is_thought, segments[-1][1] + value)
        else:
            segments.append((is_thought, value))
    return segments


def completed_display_segments(text, *, starts_in_thought=False):
    """Separate completed chat replies without creating empty thought panels."""
    return [(is_thought, value) for is_thought, value in reasoning_segments(
        text, starts_in_thought=starts_in_thought, unmarked_as_answer=True)
        if not is_thought or value.strip()]


def starts_in_thinking(engine, info=None):
    """Inspect the selected template's assistant prefix, never its model name."""
    info = info or {}
    if "starts_in_thinking" in info:
        return bool(info["starts_in_thinking"])
    active_backend = getattr(engine, "active_backend", None)
    name = {"mlx": "mlx_backend", "controller": "controller_backend",
            "gguf": "gguf_backend", "bitnet": "bitnet_backend"}.get(active_backend)
    owner = getattr(engine, name, None) if name else (engine if active_backend in {"torch", "cuda"} else None)
    vlm_loader = getattr(owner, "_vlm_loader", None)
    loader = vlm_loader or owner
    prepare_vlm = getattr(loader, "_mlx_prompt", None)
    runtime = str(getattr(loader, "runtime", "") or "").lower()
    if callable(prepare_vlm) and (vlm_loader is not None or runtime.startswith("mlx")
                                  or runtime in {"jang_vlm", "jang-vlm", "repo_mlx_vlm"}):
        try:
            # Probe the same chat packing and VLM formatting path that will
            # actually run. A closed prefix is definitive, not a reason to
            # fall back to a different tokenizer's default open prefix.
            formatter = getattr(engine, "_format_prompt_with_history", None)
            packed = formatter("Thinking prefix probe", []) if callable(formatter) else ""
            prefix = prepare_vlm(packed, 0)
            return isinstance(prefix, str) and prefix.rstrip().casefold().endswith(tuple(_OPEN))
        except Exception:
            import logging
            logging.getLogger(__name__).debug("VLM reasoning prefix unavailable", exc_info=True)
            return False
    tokenizer = getattr(owner, "tokenizer", None)
    template = getattr(tokenizer, "apply_chat_template", None)
    if not callable(template):
        return False
    try:
        text = "Thinking prefix probe" if getattr(owner, "publisher_chat_template", False) is True else ""
        prompt = template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
        return str(prompt).rstrip().casefold().endswith(tuple(_OPEN))
    except Exception:
        import logging
        logging.getLogger(__name__).debug("Tokenizer reasoning prefix unavailable", exc_info=True)
        return False


def thought_duration(value):
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0 else None


def thought_title(duration):
    duration = thought_duration(duration)
    if duration is None:
        return "Thought (time unavailable)"
    if duration < .1:
        return "Thought for <0.1s"
    return f"Thought for {duration:.1f}s"


class ThinkingTiming:
    """Capture reasoning boundary timestamps on the inference thread, not Tk."""
    def __init__(self, starts_in_thought=False):
        self.parser = ReasoningParser(starts_in_thought)
        self.started = 0.0 if starts_in_thought else None
        self.text = ""
        self.prefix = ""
        self.seen_control = False
        self.completed = []
        self.previous = 0.0
        self.round_started = 0.0

    def feed(self, text, elapsed_s, *, final=False):
        elapsed = max(self.previous, float(elapsed_s))
        for kind, value in self.parser.feed(text, final=final):
            if kind == "round_start":
                self.round_started = self.previous
                self.started = None
                self.prefix = ""
                self.text = ""
                self.seen_control = False
            elif kind == "round_end":
                self.prefix = ""
                self.seen_control = True
            elif kind == "open":
                if self.started is None:
                    self.started = self.previous
                self.text = ""
                self.seen_control = True
            elif kind == "thought":
                self.text += value
            elif kind == "close" and self.started is not None:
                self.completed.append((self.text, max(0.0, elapsed-self.started)))
                self.started = None
            elif kind == "text" and not self.seen_control:
                self.prefix += value
            elif kind == "close_unopened" and not self.seen_control:
                self.completed.append((self.prefix, max(0.0, elapsed-self.round_started)))
                self.seen_control = True
        self.previous = elapsed

    def durations(self, segments):
        remaining = list(self.completed)
        result = []
        for thought, text in segments:
            if not thought:
                continue
            match = next((i for i, (body, _) in enumerate(remaining) if body.strip() == text.strip()), None)
            result.append(remaining.pop(match)[1] if match is not None else None)
        return result


def _label(app, thought_id):
    meta = app.thinking_meta[thought_id]
    expanded = app.thinking_expanded[thought_id]
    arrow, action = ("▼", "Collapse") if expanded else ("▶", "Expand")
    title = "Thinking…" if meta.get("live") else thought_title(meta.get("duration_s"))
    tokens = meta.get("tokens")
    hint = f" ({tokens} tokens)" if type(tokens) is int and tokens >= 0 else ""
    return f"  {arrow} 💭 {title}{hint}{meta.get('speed_str', '')} [Click to {action}]  "


def update_thought(app, thought_id):
    """Refresh a pill without deleting its reasoning body or its click binding."""
    meta = app.thinking_meta[thought_id]
    stream = meta.get("stream", app.chat_stream)
    tag = f"tag_btn_{thought_id}"
    ranges = stream.tag_ranges(tag)
    if ranges:
        start = stream.index(ranges[0])
        stream.delete(ranges[0], ranges[1])
        stream.insert(start, _label(app, thought_id), ("think_dropdown_btn", tag))
    stream.tag_configure(f"tag_body_{thought_id}", elide=not app.thinking_expanded[thought_id])


def add_thought(app, content="", *, duration_s=None, live=False, thought_id=None, expanded=None):
    stream = app.chat_stream
    if thought_id is None:
        app._think_counter += 1
        thought_id = f"think_{app._think_counter}"
    app.thinking_cache[thought_id] = content
    app.thinking_expanded[thought_id] = bool(live) if expanded is None else bool(expanded)
    app.thinking_meta[thought_id] = {"duration_s": thought_duration(duration_s), "tokens": None,
                                   "speed_str": "", "live": bool(live), "stream": stream}
    tag, body = f"tag_btn_{thought_id}", f"tag_body_{thought_id}"
    stream.insert("end", _label(app, thought_id), ("think_dropdown_btn", tag))
    stream.insert("end", "\n")
    stream.insert("end", content + "\n", ("think_body", body))
    if live:
        mark = f"thought_end_{thought_id}"
        stream.mark_set(mark, "end-2c")
        stream.mark_gravity(mark, "right")
    # The body already includes its own newline (hidden with the body when
    # collapsed). Another untagged newline creates an unnecessary blank gap.
    stream.tag_configure(body, elide=not app.thinking_expanded[thought_id])
    stream.tag_bind(tag, "<Button-1>", lambda event, tid=thought_id: app._on_toggle_thinking_dropdown(tid))
    return thought_id


def _trim_thought_answer_gap(text):
    """Remove blank delimiter-padding lines from the DISPLAY only.

    The dropdown inserts its own line break. Model-generated whitespace and
    reasoning remain unchanged in the saved transcript and prompt.
    """
    return re.sub(r"^(?:[ \t]*\r?\n)+", "", text)


class ThinkingStream:
    """Tk-thread renderer; new thoughts expand, close once, then obey the user."""

    def __init__(self, app, *, starts_in_thought=False):
        self.app = app
        self.parser = ReasoningParser(starts_in_thought)
        self.ids = []
        self.active_id = None
        self.started = None
        self._round_mark = f"stream_ai_reasoning_round_{id(self)}"
        self._round_active = True
        self._round_control = False
        self._bracketed_round = False
        self._after_thought = False
        self._gap_prefix = ""

    def feed(self, text, elapsed_s=0.0, *, final=False):
        app, stream = self.app, self.app.chat_stream
        if self._round_active and self._round_mark not in stream.mark_names():
            stream.mark_set(self._round_mark, "end-1c")
            stream.mark_gravity(self._round_mark, "left")
        for kind, value in self.parser.feed(text, final=final):
            if kind == "round_start":
                self._round_active = True
                self._bracketed_round = True
                self._round_control = False
                stream.mark_set(self._round_mark, "end-1c")
                stream.mark_gravity(self._round_mark, "left")
            elif kind == "round_end":
                self._round_active = False
                self._bracketed_round = False
                stream.mark_unset(self._round_mark)
            elif kind == "round_unmarked" and self.ids and self._round_active:
                # A template hint is provisional until a real delimiter occurs.
                # This correction must happen live when an embedded media card
                # prevents the final full-transcript redraw.
                tid = self.ids.pop()
                value = app.thinking_cache.pop(tid, "")
                app.thinking_expanded.pop(tid, None)
                app.thinking_meta.pop(tid, None)
                stream.delete(self._round_mark, "end-1c")
                stream.tag_delete(f"tag_btn_{tid}", f"tag_body_{tid}")
                stream.mark_unset(f"thought_end_{tid}")
                stream.insert("end", value, "ai_msg")
                self._after_thought = False
                self._gap_prefix = ""
            elif kind == "close_unopened" and self._bracketed_round and not self._round_control:
                # Without a template hint we first streamed this as ordinary
                # prose. The actual closing marker proves it is reasoning.
                prefix = stream.get(self._round_mark, "end-1c")
                stream.delete(self._round_mark, "end-1c")
                if prefix.strip():
                    tid = add_thought(app, prefix, duration_s=None, expanded=False)
                    self.ids.append(tid)
                self._round_control = True
                self._after_thought = bool(prefix.strip())
                self._gap_prefix = ""
            elif kind == "open":
                self._after_thought = False
                self._gap_prefix = ""
                self._round_control = True
                self.started = float(elapsed_s)
                self.active_id = add_thought(app, live=True)
                self.ids.append(self.active_id)
            elif kind == "thought":
                tid = self.active_id
                app.thinking_cache[tid] += value
                stream.insert(f"thought_end_{tid}", value, ("think_body", f"tag_body_{tid}"))
            elif kind == "close" and self.active_id is not None:
                tid = self.active_id
                app.thinking_meta[tid].update(live=False, duration_s=max(0.0, float(elapsed_s)-(self.started or 0.0)))
                app.thinking_expanded[tid] = False
                update_thought(app, tid)
                stream.mark_unset(f"thought_end_{tid}")
                self.active_id = None
                self._after_thought = True
                self._gap_prefix = ""
            elif kind == "text":
                if self._after_thought:
                    self._gap_prefix += value
                    if not self._gap_prefix.strip():
                        continue
                    value = _trim_thought_answer_gap(self._gap_prefix)
                    self._after_thought = False
                    self._gap_prefix = ""
                stream.insert("end", value, "ai_msg")
        if final:
            stream.mark_unset(self._round_mark)


def transcript_payload(segments, *, thought_durations=None):
    """Keep display reasoning outside the answer passed back to the model."""
    content, thoughts = "", []
    times = iter(thought_durations or ())
    for is_thought, value in segments:
        if is_thought:
            entry = {"offset": len(content), "text": value}
            duration = thought_duration(next(times, None))
            if duration is not None:
                entry["duration_s"] = duration
            thoughts.append(entry)
        else:
            content += value
    result = {"role": "assistant", "content": content}
    if thoughts:
        result["display_thoughts"] = thoughts
    return result


def transcript_segments(turn):
    text = str(turn.get("content", ""))
    # Older or external callers may use display_thoughts for arbitrary UI
    # metadata. Only well-formed records from the transcript parser represent
    # model-generated reasoning; invalid metadata cannot break prompt packing.
    thoughts = [
        thought for thought in (turn.get("display_thoughts") or ())
        if isinstance(thought, dict) and isinstance(thought.get("offset"), int)
        and isinstance(thought.get("text"), str)
    ]
    if not thoughts:
        return reasoning_segments(text)
    result, cursor = [], 0
    for thought in thoughts:
        offset = max(cursor, min(len(text), thought["offset"]))
        result.extend(((False, text[cursor:offset]), (True, str(thought["text"]))))
        cursor = offset
    result.append((False, text[cursor:]))
    return result


def render_segments(app, segments, *, duration_s=None, thought_durations=None, existing_ids=(), open_canvas=False):
    """Final/replayed markup shares the same stable thinking-button behavior."""
    available = list(existing_ids)
    times = iter(thought_durations or ())
    stream = app.chat_stream
    after_thought = False
    for is_thought, value in segments:
        if is_thought:
            # A tokenizer may omit its opening delimiter; the final parser can
            # recognize that earlier implicit thought only when a close arrives.
            # Match existing pills by content, not an offset into a changed list.
            tid = next((candidate for candidate in available if app.thinking_cache.get(candidate) == value), None)
            if tid is not None:
                available.remove(tid)
            expanded = app.thinking_expanded.get(tid, False) if tid else False
            measured = thought_duration(next(times, None))
            duration = measured if measured is not None else (app.thinking_meta.get(tid, {}).get("duration_s", duration_s) if tid else duration_s)
            add_thought(app, value, duration_s=duration, thought_id=tid, expanded=expanded)
            after_thought = True
            continue
        if after_thought:
            if not value.strip():
                continue
            value = _trim_thought_answer_gap(value)
            after_thought = False
        for index, part in enumerate(value.split("```")):
            if index % 2 == 0:
                app._render_styled_markdown(part)
                continue
            lines = part.split("\n", 1)
            lang = lines[0].strip() if lines else "python"
            content = lines[1] if len(lines) > 1 else part
            app._code_counter += 1
            code_id = f"code_{app._code_counter}"
            app.code_snippets[code_id] = content.strip()
            copy_tag, canvas_tag = f"tag_cp_{code_id}", f"tag_cv_{code_id}"
            stream.insert("end", f"  📄 {lang or 'python'}  ", "code_hdr")
            stream.insert("end", " [ 📋 Copy ] ", ("code_action_copy", copy_tag))
            stream.insert("end", " [ 🎨 Open in Canvas ] \n", ("code_action_canvas", canvas_tag))
            stream.insert("end", content.rstrip(), "code_block")
            stream.insert("end", "\n\n")
            stream.tag_bind(copy_tag, "<Button-1>", lambda event, cid=code_id: app._on_copy_code_snippet(cid))
            stream.tag_bind(canvas_tag, "<Button-1>", lambda event, cid=code_id: app._on_open_snippet_in_canvas(cid))
            if open_canvas and len(content.splitlines()) > 4 and hasattr(app, "txt_canvas"):
                app._open_in_canvas(content.strip())
    for tid in available:
        for cache in (app.thinking_cache, app.thinking_meta, app.thinking_expanded):
            cache.pop(tid, None)
        stream.tag_delete(f"tag_btn_{tid}", f"tag_body_{tid}")
        stream.mark_unset(f"thought_end_{tid}")


def clear_display_state(app):
    """Release per-view widgets/tags when changing or clearing a transcript."""
    stream = app.chat_stream
    for child in stream.winfo_children():
        child.destroy()
    for name in ("thinking_cache", "thinking_expanded", "thinking_meta", "code_snippets", "_generation_visuals"):
        getattr(app, name, {}).clear()
    for tag in stream.tag_names():
        if tag.startswith(("tag_btn_", "tag_body_", "tag_cp_", "tag_cv_", "think_body_")):
            stream.tag_delete(tag)
    for mark in stream.mark_names():
        if mark.startswith(("thought_end_", "stream_ai_")):
            stream.mark_unset(mark)
