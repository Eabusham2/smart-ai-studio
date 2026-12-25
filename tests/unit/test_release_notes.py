from pathlib import Path
import json
import subprocess

import pytest

from tools.render_release_notes import render_notes


REPO = "Eabusham2/Smart-ai-studio"
COMMIT = "a" * 40


def test_curated_notes_are_specific_to_the_version(tmp_path):
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "Download-SmartAI-Linux.sh").touch()

    def no_network(*args, **kwargs):
        pytest.fail("the curated version must not request generated notes")

    notes = render_notes(REPO, COMMIT, "v2.3.1", Path("docs/releases"), dist, run=no_network)
    assert "EAGLE-4" in notes and "Heretic v3" in notes
    assert "Pro media and expanded recurrent depth" not in notes
    assert "/releases/download/v2.3.1/Download-SmartAI-Linux.sh" in notes


def test_future_version_uses_generated_changes_not_curated_previous_notes(tmp_path):
    def generate(args, **kwargs):
        assert "tag_name=v2.3.3" in args and f"target_commitish={COMMIT}" in args
        return subprocess.CompletedProcess(args, 0, stdout=json.dumps({"body":"Future update notes."}))

    notes = render_notes(REPO, COMMIT, "v2.3.3", Path("docs/releases"), tmp_path, run=generate)
    assert "Future update notes." in notes
    assert "Heretic v3" not in notes
    assert "/releases/download/v2.3.3/SmartAI-Linux-x86_64-portable.zip" in notes


def test_api_failure_still_links_the_exact_commit_and_downloads(tmp_path):
    def fails(args, **kwargs):
        raise subprocess.CalledProcessError(1, args)

    notes = render_notes(REPO, COMMIT, "v2.3.9", tmp_path, tmp_path, run=fails)
    assert "/commit/" + COMMIT in notes
    assert "/releases/download/v2.3.9/SmartAI-Windows-x86_64-portable.zip" in notes
    assert "Pro media" not in notes


def test_release_tag_cannot_select_a_different_path(tmp_path):
    with pytest.raises(ValueError):
        render_notes(REPO, COMMIT, "../README", tmp_path, tmp_path)


def test_gpu_release_notes_describe_actual_scope(tmp_path):
    notes = render_notes(REPO, COMMIT, "v2.3.2", Path("docs/releases"), tmp_path,
                         run=lambda *args, **kwargs: pytest.fail("Expected curated notes"))
    assert "Vulkan" in notes and "Intel XPU" in notes and "console-free" in notes
    assert "not benchmarked" in notes
