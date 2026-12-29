"""Real media bytes, playback, saving and transcript rendering contracts."""
from __future__ import annotations

import json
import time
import tkinter as tk
import wave
from unittest.mock import Mock

import numpy as np
from PIL import Image
import pytest

from core.gui_media import MediaPreview, fit_size, media_artifacts, read_audio_samples, save_media_copy, waveform_points


@pytest.fixture
def tk_root():
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("A display is required; the release gate runs this test under Xvfb")
    root.geometry("1100x850")
    yield root
    root.destroy()


def make_image(tmp_path):
    path = tmp_path / "original.png"
    values = np.zeros((768, 1024, 3), dtype=np.uint8)
    values[:, :, 0] = np.arange(1024, dtype=np.uint16) % 256
    values[:, :, 1] = np.arange(768, dtype=np.uint16)[:, None] % 256
    Image.fromarray(values).save(path)
    return path



@pytest.mark.parametrize("source, expected", [((96,128),(420,560)), ((128,96),(747,560)), ((128,128),(560,560)), ((1920,1080),(880,495))])
def test_live_sampling_preview_fills_available_bounds_without_distorting(source, expected):
    assert fit_size(source, (880,560), allow_upscale=True) == expected
    if source[0] <= 880 and source[1] <= 560:
        assert fit_size(source, (880,560)) == source


def test_save_as_copies_original_pixels_and_keeps_source(tmp_path):
    source = make_image(tmp_path)
    target = tmp_path / "saved.png"
    save_media_copy(source, target)
    assert source.read_bytes() == target.read_bytes()
    with Image.open(target) as image:
        assert image.size == (1024, 768)
    save_media_copy(source, source)
    assert source.read_bytes() == target.read_bytes()


def test_audio_waveform_uses_real_samples_including_opposite_phase_stereo(tmp_path):
    path = tmp_path / "audio.wav"
    samples = np.array([[0, 0], [16384, -16384], [0, 0], [32767, -32767]], dtype="<i2")
    with wave.open(str(path), "wb") as output:
        output.setnchannels(2)
        output.setsampwidth(2)
        output.setframerate(8000)
        output.writeframes(samples.tobytes())
    actual, rate = read_audio_samples(path)
    assert rate == 8000
    assert np.allclose(actual, samples / 32768)
    points = waveform_points(actual, 12, 100)
    assert points[0][1] == points[0][3] == 50
    assert points[1][3] - points[1][1] > 39
    assert points[3][3] - points[3][1] == 80


def test_compact_audio_preview_preserves_waveform_and_audio(tk_root, tmp_path):
    path = tmp_path / "audio.wav"
    with wave.open(str(path), "wb") as output:
        output.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        output.writeframes(np.array([0, 16384, -16384, 0] * 2000, dtype="<i2").tobytes())
    original = path.read_bytes()
    viewer = MediaPreview(tk_root, path, "audio", {}, bounds=(768, 512), waveform_height=120)
    assert int(viewer.surface.cget("height")) == 120
    assert viewer.surface.find_all()
    assert viewer._duration == 1.0
    assert path.read_bytes() == original
    viewer.destroy()


def test_media_tool_candidates_render_only_actual_success_records():
    record = {"status": "success", "kind": "video", "path": "/real/video.mp4"}
    result = {"status": "success", "candidates": [
        {"generation": record}, {"generation": dict(record)},
        {"generation": {"status": "error", "kind": "image", "path": "/not/generated.png"}},
        {"review": {"kind": "image", "path": "/not/an/output.png"}},
    ]}
    assert media_artifacts(result) == [record]


def test_large_media_preview_expands_and_saves_original(tk_root, tmp_path, monkeypatch):
    source = make_image(tmp_path)
    viewer = MediaPreview(tk_root, source, "image", {}, bounds=(880, 620))
    viewer.pack()
    tk_root.update()
    assert viewer._photo.width() >= 800 and viewer._photo.height() == 620
    assert viewer._source_image.size == (1024, 768)
    expanded = viewer.expand()
    tk_root.update()
    child = next(item for item in expanded.winfo_children() if isinstance(item, MediaPreview))
    assert child._source_image.size == (1024, 768)
    destination = tmp_path / "saved.png"
    monkeypatch.setattr("core.gui_media.filedialog.asksaveasfilename", lambda **_: str(destination))
    viewer.save_as()
    assert destination.read_bytes() == source.read_bytes()
    expanded.destroy()
    viewer.destroy()


def test_generated_video_plays_seeks_and_closes_decoder(tk_root, tmp_path):
    import imageio.v2 as imageio
    path = tmp_path / "actual.mp4"
    frames = [np.full((64, 96, 3), value, dtype=np.uint8) for value in (15, 55, 95, 135, 175, 215)]
    imageio.mimwrite(str(path), frames, fps=10, codec="libx264", macro_block_size=1)
    viewer = MediaPreview(tk_root, path, "video", {}, bounds=(880, 620))
    viewer.pack()
    tk_root.update()
    first = np.asarray(viewer._source_image).mean()
    viewer.toggle_playback()
    deadline = time.monotonic() + 1.5
    while viewer._frame_index < 2 and time.monotonic() < deadline:
        tk_root.update()
        time.sleep(0.01)
    assert viewer._frame_index >= 2
    assert np.asarray(viewer._source_image).mean() > first + 50
    viewer.toggle_playback()
    viewer._seek("0.4")
    assert viewer._frame_index == 4
    viewer.destroy()
    assert viewer._reader is None and viewer._job is None


def test_media_transcript_uses_real_preview_without_tool_dialogue(tk_root, tmp_path):
    from app_gui import SmartAIChatbotApp
    app = SmartAIChatbotApp.__new__(SmartAIChatbotApp)
    app.root = tk_root
    app.C = {"bg_card": "#172033", "bg_chat": "#080c14", "text_muted": "#94a3b8",
             "accent_green": "#22c55e", "accent_red": "#f87171", "accent_cyan": "#38bdf8"}
    app.chat_stream = tk.Text(tk_root, width=120, height=45)
    app.chat_stream.pack(fill="both", expand=True)
    app._generation_visuals = {}
    app.active_tab_id = "media_test"
    app.chat_history = {app.active_tab_id: []}
    app._scroll_chat_to_bottom = lambda: None
    app._append_ai_message = Mock()
    app._append_rendered_ai_turn = Mock()
    tk_root.update()
    source = make_image(tmp_path)
    app._create_generation_visual("running", "image", "Image")
    state = app._generation_visuals["running"]
    assert state["active"] and state["preview"] is None
    app._update_generation_visual("running", 0.1, "Loading model")
    assert state["preview"] is None
    from PIL import Image
    app._update_generation_visual("running", 0.5, "Sampling step 4/8")
    app._update_generation_preview("running", {"kind":"image","image":Image.new("RGB",(16,16)), "label":"Live latent preview"})
    assert state["preview_photo"].width() >= 320
    assert state["preview_photo"].width() == state["preview_photo"].height()
    assert state["status"].cget("text") == "Sampling step 4/8"
    assert state["preview_label"].cget("text") == "Live latent preview"
    assert state["frame"].pack_slaves().index(state["preview"]) < state["frame"].pack_slaves().index(state["status"])
    app._append_tool_call("media_generate", "prompt", json.dumps({
        "status": "success", "kind": "image", "path": str(source), "visual_id": "running",
    }))
    tk_root.update()
    assert not state["active"] and isinstance(state["preview"], MediaPreview)
    assert state["preview"].bounds == (768, 512)
    assert state["preview"]._photo.height() == 512
    assert state["preview"]._source_image.size == (1024, 768)
    assert "Tool Execution" not in app.chat_stream.get("1.0", "end")
    assert len(app.chat_history[app.active_tab_id]) == 1
    assert app.chat_history[app.active_tab_id][0]["media"]["path"] == str(source)
    # The final tool response must not create another card or history entry.
    app._append_media_result("image", str(source), visual_id="running")
    assert len(app.chat_history[app.active_tab_id]) == 1
    assert state["preview"].winfo_exists()
    source.unlink()
    app._append_media_result("image", str(source), record=False)
    assert len(app.chat_history[app.active_tab_id]) == 1
    app._append_ai_message.assert_not_called()
    app._append_rendered_ai_turn.assert_called_once()
    app._clear_media_previews()
    assert not app._generation_visuals
    assert not state["frame"].winfo_exists()


def test_final_stream_reformat_does_not_delete_completed_media_card(tk_root):
    from core.gui_media import stream_has_media_card
    stream = tk.Text(tk_root)
    stream.pack()
    previous = tk.Frame(stream)
    stream.window_create("end", window=previous)
    stream.mark_set("response", "end-1c")
    stream.mark_gravity("response", "left")
    stream.insert("end", "Generating…\n")
    assert not stream_has_media_card(stream, "response", {"old": {"frame": previous}})
    card = tk.Frame(stream)
    stream.window_create("end", window=card)
    stream.insert("end", "\nImage complete.")
    assert stream_has_media_card(stream, "response", {"new": {"frame": card}})
    assert str(card) in stream.window_names()


def test_used_tool_card_reveals_exact_call_and_unabridged_result(tk_root):
    from core.gui_tool_calls import append_tool_card
    stream = tk.Text(tk_root)
    stream.pack()
    exchange = {"name": "read_file", "call": '<tool_call>{"name":"read_file","arguments":{"path":"x"}}</tool_call>',
                "result": "actual\n" + "z" * 1600 + "\nlast line", "ok": True}
    button = append_tool_card(stream, exchange)
    assert "Used tool" in button.cget("text")
    assert "<tool_call>" not in stream.get("1.0","end")
    button.invoke()
    tk_root.update()
    dialogs = [child for child in stream.winfo_children() if isinstance(child, tk.Toplevel)]
    assert len(dialogs) == 1
    detail = next(w for frame in dialogs[0].winfo_children() for w in frame.winfo_children() if isinstance(w, tk.Text))
    assert "Parameters\nPath\nx\n" in detail.get("1.0","end")
    assert exchange["call"] in detail.get("1.0","end")
    assert exchange["result"] in detail.get("1.0","end")


# Multi-round chat reasoning display regressions.
from core.gui_thinking import (
    ReasoningParser, ThinkingTiming, completed_display_segments,
    reasoning_round_start, REASONING_ROUND_END, strip_reasoning_round_boundaries,
)


def test_tool_rounds_keep_per_stage_implicit_reasoning_and_answer():
    first = "planning</think>first answer"
    second = "more deliberation</think>final answer"
    combined = (reasoning_round_start(True) + first + REASONING_ROUND_END
                + "\nTool result\n" + reasoning_round_start(True) + second + REASONING_ROUND_END)
    expected = [(True, "planning"), (False, "first answer"),
                (False, "\nTool result\n"), (True, "more deliberation"), (False, "final answer")]
    assert completed_display_segments(combined, starts_in_thought=True) == expected
    parser = ReasoningParser(True)
    events = [event for char in combined for event in parser.feed(char)] + parser.feed("", final=True)
    assert "".join(v for k, v in events if k == "text") == "first answer\nTool result\nfinal answer"
    assert "".join(v for k, v in events if k == "thought") == "planningmore deliberation"
    assert strip_reasoning_round_boundaries(combined) == first + "\nTool result\n" + second


def test_unknown_hint_and_plain_reply_keep_correct_final_classification():
    raw = (reasoning_round_start(False) + "first</think>answer" + REASONING_ROUND_END
           + reasoning_round_start(False) + "second</think>answer2" + REASONING_ROUND_END
           + reasoning_round_start(True) + "plain `</think>` example" + REASONING_ROUND_END)
    assert completed_display_segments(raw) == [(True, "first"), (False, "answer"),
                                              (True, "second"), (False, "answer2"),
                                              (False, "plain `</think>` example")]


def test_round_boundary_resets_unterminated_code_and_timing():
    raw = reasoning_round_start(False) + "unfinished ```" + REASONING_ROUND_END
    second = reasoning_round_start(True) + "thought</think>answer" + REASONING_ROUND_END
    assert completed_display_segments(raw + second) == [
        (False, "unfinished ```"), (True, "thought"), (False, "answer")]
    timing = ThinkingTiming()
    timing.feed(raw, 1)
    timing.feed(reasoning_round_start(True), 2)
    timing.feed("thought</think>answer", 4)
    timing.feed(REASONING_ROUND_END, 5)
    assert timing.durations(completed_display_segments(raw + second)) == [3.0]


def test_collapsed_thought_delimiter_padding_does_not_create_blank_display_lines(tk_root):
    """Real Tk display chars and line geometry: live and replay are compact."""
    from types import SimpleNamespace
    from core.gui_thinking import ThinkingStream, render_segments, completed_display_segments
    from core.tool_transcript import assistant_output_payload
    stream = tk.Text(tk_root, wrap="word", spacing1=6, spacing3=6)
    stream.pack(fill="both", expand=True)
    app = SimpleNamespace(chat_stream=stream, thinking_cache={}, thinking_expanded={},
                          thinking_meta={}, _think_counter=0, _code_counter=0,
                          _on_toggle_thinking_dropdown=lambda tid: None,
                          _render_styled_markdown=lambda value: stream.insert("end", value))
    raw = "<think>actual reason</think>\n\n \nHi there!\n\nNext paragraph."
    renderer = ThinkingStream(app)
    for chunk in ("<think>actual reason</think>", "\n", "\n ", "\nHi there!", "\n\nNext paragraph."):
        renderer.feed(chunk)
    renderer.feed("", final=True)
    def check():
        visible = stream.tk.call(stream._w, "get", "-displaychars", "1.0", "end-1c")
        assert visible.endswith("\nHi there!\n\nNext paragraph.")
        assert not visible.endswith("\n\nHi there!\n\nNext paragraph.")
        assert "actual reason" not in visible
        tk_root.update_idletasks()
        btn = stream.dlineinfo("1.0")
        ans = stream.dlineinfo(stream.search("Hi there!", "1.0"))
        assert btn is not None and ans is not None
        assert ans[1] - btn[1] <= btn[3] + 16
    check()
    stream.delete("1.0", "end")
    render_segments(app, completed_display_segments(raw))
    check()
    saved = assistant_output_payload(raw)
    assert saved["raw_model_output"] == raw
    assert "actual reason" in saved["model_content"]
    assert "\n\n \nHi there!" in saved["model_content"]


@pytest.mark.parametrize("message", [
    "generate an image", "make an image of a forest", "draw me a car",
    "generate_image landscape", "render_bezier_art", "draw bezier",
    "crawl web for flowers", "google sunrise", "web_search flowers",
    "fetch url https://example.test", "read file report.txt", "show file report.txt",
    "write_file notes.txt hello", "edit_file notes.txt|old|new",
    "find files", "list files", "ls directory", "bash echo hi",
    "terminal what is a shell?", "python print(1)", "run_terminal command",
    "calculate 2+2", "derivative of x^2", "integral of x",
    "system specs", "hardware info", "system_monitor", "sql_query SELECT 1",
    "analyze file sample.csv", "search memory for test", "chat history",
    "remember my name", "grep something", "git status", "git diff", "git log",
    "lint example.py", "db schema", "top processes", "export chat",
    "learn about trees", "explain which MCP tool is suitable",
    "/imageology is not a command", "/learner is not a command",
])
def test_plain_chat_has_no_legacy_direct_tool_or_learning_router(message):
    from core.gui_command_routing import direct_tool_command, is_learning_command
    assert direct_tool_command(message) is None
    assert not is_learning_command(message)


def test_explicit_slash_commands_preserved_without_invented_prompts():
    from core.gui_command_routing import direct_tool_command, is_learning_command, split_command
    assert direct_tool_command("/image Red and BLUE flowers")[1] == {"prompt": "Red and BLUE flowers"}
    assert direct_tool_command("/DRAW an original scene")[1] == {"prompt": "an original scene"}
    assert direct_tool_command("/export") == ("export_chat_history", {}, None)
    for command in ("/image", "/draw", "/export extra"):
        assert direct_tool_command(command)[2]
    assert is_learning_command("/learn")
    assert split_command("/LEARN Learning about trees") == ("/learn", "Learning about trees")
    assert not is_learning_command("learn about trees")


def test_real_desktop_routes_natural_language_to_active_model(tk_root, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from app_gui import SmartAIChatbotApp
    from config.settings import get_settings
    app = SmartAIChatbotApp(tk_root, settings=get_settings(backend="mock", database_path=str(tmp_path / "route.db")))
    seen = []
    def stream(prompt, **options):
        seen.append(prompt)
        yield "Model-selected response."
    app.multimodal = SimpleNamespace(busy=False, handle_command=lambda msg: None, stream_solve=stream)
    def reject_direct(*args, **kwargs):
        pytest.fail("Ordinary chat bypassed the active model")
    monkeypatch.setattr(app.tools, "execute_tool", reject_direct)
    for message in ("generate an image", "google weather", "remember my favorite color",
                    "learn about flowers", "which MCP tool should I use?"):
        app._set_generating_state(True)
        app._process_message_thread(message, message)
        tk_root.update()
        assert seen[-1] == message
        assert app.chat_history[app.active_tab_id][-1]["content"] == "Model-selected response."


def test_live_latent_projection_uses_real_input_and_temporal_samples():
    import numpy as np
    from core.media_live_preview import latent_image
    array = np.zeros((1,3,3,4,5), dtype=np.float32)
    array[:,0,0] = 1
    array[:,1,1] = 1
    array[:,2,2] = 1
    strip = latent_image(array, video_layout="bcthw")
    assert strip.size == (15,4)
    assert strip.getpixel((0,0))[0] > strip.getpixel((0,0))[1]
    assert strip.getpixel((5,0))[1] > strip.getpixel((5,0))[2]
    assert strip.getpixel((10,0))[2] > strip.getpixel((10,0))[0]


def test_routine_notices_never_append_and_old_notices_do_not_render(tk_root):
    from types import SimpleNamespace
    from app_gui import SmartAIChatbotApp
    app = SmartAIChatbotApp.__new__(SmartAIChatbotApp)
    pause = "Temporarily pausing text to make RAM available for media; conversation history is retained."
    restore = "Text model restored; continuing with the same conversation."
    # No widget or archive state needed for a routine lifecycle notification.
    app._append_ai_message(pause, studio_status=True)
    app._append_ai_message(restore, studio_status=True)
    app.active_tab_id = "text"
    app.settings = SimpleNamespace(learning_implementation="legacy")
    app.chat_stream = tk.Text(tk_root)
    rows = [{"role":"user","content":"make a picture"},
            {"role":"assistant","content":pause,"studio_status":True},
            {"role":"assistant","content":restore},  # legacy
            {"role":"assistant","content":"Text restore failed: error","studio_status":True},
            {"role":"assistant","content":"ordinary reply"}]
    app.chat_history = {"text": rows.copy()}
    app._append_rendered_user_turn = Mock()
    app._append_rendered_ai_turn = Mock()
    app._scroll_chat_to_bottom = Mock()
    app._render_tab_transcript()
    assert [call.args[0] for call in app._append_rendered_ai_turn.call_args_list] == [
        "Text restore failed: error", "ordinary reply"]
    assert app.chat_history["text"] == rows


def test_chat_font_is_one_point_smaller_at_default_and_keeps_style():
    from app_gui import _chat_font, _FONT_MAIN, _FONT_H1, _FONT_MONO, _FONT_INPUT
    assert _chat_font(_FONT_MAIN)[1] == _FONT_MAIN[1] - 1 == 13
    assert _chat_font(_FONT_H1)[1:] == (17, 'bold')
    assert _chat_font(_FONT_MONO)[1] == 12
    assert _FONT_INPUT[1] == 15
