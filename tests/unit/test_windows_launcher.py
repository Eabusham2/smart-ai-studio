"""SmartAI.exe must start the app the same way SmartAI.vbs does."""
from pathlib import Path

import build_app

ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "packaging" / "windows_launcher"


def test_launcher_executes_python_directly_without_any_console():
    source = (LAUNCHER / "windows_launcher.c").read_text(encoding="utf-8")
    assert "\\\\runtime\\\\python\\\\python.exe" in source
    assert "\\\\bootstrap_runtime.py" in source
    assert "--gui-launch" in source
    assert "CREATE_NO_WINDOW" in source and "SW_HIDE" in source
    assert "CREATE_NEW_CONSOLE" not in source and "SW_SHOWNORMAL" not in source
    assert "L\"cmd.exe\"" not in source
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


def test_launcher_configures_release_for_single_config_generators(monkeypatch, tmp_path):
    commands = []
    monkeypatch.setattr(build_app.platform, "system", lambda: "Windows")
    monkeypatch.setattr(build_app.shutil, "which", lambda _: "cmake")

    def run(command, *, check):
        commands.append(command)
        if "--build" in command:
            (Path(command[2]) / "SmartAI.exe").write_bytes(b"MZfixture")

    monkeypatch.setattr(build_app.subprocess, "run", run)
    assert build_app.build_windows_launcher(tmp_path).is_file()
    assert "-DCMAKE_BUILD_TYPE=Release" in commands[0]
    assert commands[1][-2:] == ["--config", "Release"]
