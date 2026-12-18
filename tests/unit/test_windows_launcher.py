"""SmartAI.exe must start the app the same way SmartAI.vbs does."""
from pathlib import Path

import build_app

ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "packaging" / "windows_launcher"


def test_launcher_runs_the_batch_launcher_like_the_vbs():
    source = (LAUNCHER / "windows_launcher.c").read_text(encoding="utf-8")
    # Same entry point and the same hidden/visible rule as SmartAI.vbs.
    assert "\\\\SmartAI.bat" in source
    assert "\\\\runtime\\\\python\\\\.smartai-deps-ready" in source
    assert "\\\\SmartAI\\\\python\\\\.smartai-deps-ready" in source
    assert "SW_HIDE" in source and "SW_SHOWNORMAL" in source
    # winget's command alias is a link in another folder: use the real path.
    assert "GetFinalPathNameByHandleW" in source


def test_launcher_is_a_static_gui_executable():
    cmake = (LAUNCHER / "CMakeLists.txt").read_text(encoding="utf-8")
    assert "add_executable(SmartAI WIN32 windows_launcher.c)" in cmake
    assert 'MSVC_RUNTIME_LIBRARY "MultiThreaded"' in cmake


def test_windows_launcher_is_only_built_on_windows(monkeypatch, tmp_path):
    monkeypatch.setattr(build_app.platform, "system", lambda: "Linux")
    try:
        build_app.build_windows_launcher(tmp_path)
    except RuntimeError as error:
        assert "must be built on Windows" in str(error)
    else:
        raise AssertionError("build_windows_launcher should refuse to run off Windows")


def test_bundle_version_comes_from_pyproject(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "x"\nversion = "9.8.7"\n', encoding="utf-8")
    assert build_app._project_version() == "9.8.7"
    (tmp_path / "pyproject.toml").write_text("# fixture\n", encoding="utf-8")
    assert build_app._project_version() == "0.0.0"
