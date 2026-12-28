"""Render version-specific release changes and common download instructions."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess


def _changes(repository, commit, tag, overrides, run):
    override = overrides / f"{tag}.md"
    if override.is_file():
        curated = override.read_text(encoding="utf-8").strip()
        if curated:
            return curated
    try:
        result = run(
            ["gh", "api", "--method", "POST", f"repos/{repository}/releases/generate-notes",
             "-f", f"tag_name={tag}", "-f", f"target_commitish={commit}"],
            check=True, capture_output=True, text=True, timeout=30,
        )
        payload = json.loads(result.stdout)
        body = payload.get("body") if isinstance(payload, dict) else None
        if isinstance(body, str) and body.strip():
            return body.strip()
    except (OSError, ValueError, subprocess.SubprocessError):
        print("::notice::GitHub generated notes unavailable; linking the exact release source.")
    return f"## What's new\n\n[Source and changes for {tag}](https://github.com/{repository}/commit/{commit})."


def render_notes(repository, commit, tag, overrides, dist, *, run=subprocess.run):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository):
        raise ValueError("Invalid release repository.")
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Expected the exact release commit.")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+-]*", tag):
        raise ValueError("Invalid release tag.")
    changes = _changes(repository, commit, tag, Path(overrides), run)
    base = f"https://github.com/{repository}/releases/download/{tag}/"
    if (Path(dist) / "Download-SmartAI-Linux.sh").is_file():
        linux = f"[Portable app downloader]({base}Download-SmartAI-Linux.sh)"
        linux_step = "Run `bash Download-SmartAI-Linux.sh` to download, verify, and join the package."
    else:
        linux = f"[Portable ZIP]({base}SmartAI-Linux-x86_64-portable.zip)"
        linux_step = "Extract the ZIP and open the included launcher."
    if (Path(dist) / "Download-SmartAI-Windows.ps1").is_file():
        windows = f"[Portable downloader]({base}Download-SmartAI-Windows.ps1)"
        windows_step = "Run the downloader in PowerShell, then extract the verified ZIP and run SmartAI.exe."
    else:
        windows = f"[Portable ZIP]({base}SmartAI-Windows-x86_64-portable.zip)"
        windows_step = "Extract the ZIP and run SmartAI.exe."
    windows_setup = "Download-SmartAI-Windows-Setup.ps1" if (Path(dist) / "Download-SmartAI-Windows-Setup.ps1").is_file() else "SmartAI-Windows-x86_64-Setup.zip"
    linux_setup = "Download-SmartAI-Linux-Setup.sh" if (Path(dist) / "Download-SmartAI-Linux-Setup.sh").is_file() else "SmartAI-Linux-x86_64-Setup.zip"
    downloads = f"""## Downloads

| Platform | Download | Next step |
| --- | --- | --- |
| Apple Silicon Mac | [Full installer]({base}Install-SmartAI-macOS-Full.zip) | Extract the ZIP and open the installer. |
| Windows x64 | {windows} | {windows_step} |
| Linux x64 | {linux} | {linux_step} |

- [Mac portable ZIP]({base}SmartAI-macOS-arm64-portable.zip) is also available.
- Smaller Setup downloads: [Mac]({base}SmartAI-macOS-arm64-Setup.zip), [Windows]({base}{windows_setup}), [Linux]({base}{linux_setup}). These install private dependencies on first launch.
- Quit Smart AI Studio before upgrading. In-app updates preserve the installed package format, downloaded models, and user data.
"""
    return changes + "\n\n" + downloads


if __name__ == "__main__":
    content = render_notes(
        os.environ["GITHUB_REPOSITORY"], os.environ["GITHUB_SHA"], os.environ["RELEASE_TAG"],
        Path("docs/releases"), Path("dist"),
    )
    Path("smartai-release-notes.md").write_text(content, encoding="utf-8")
