"""
Multi-Platform Native Application & Installer Builder for Smart AI.
Generates:
1. macOS: Native SmartAI.app Application Bundle & SmartAI-macOS-arm64.dmg Disk Image Installer
2. Windows: SmartAI-Windows package with SmartAI.exe (native launcher in release builds), SmartAI.bat, SmartAI.vbs (silent windowed launcher)
3. Linux/Unix: SmartAI.AppDir structure, SmartAI.desktop launcher, AppRun, and SmartAI-Linux-x86_64.tar.gz
"""

import os
import platform
import shutil
import stat
import re
import subprocess
import sys
import tempfile
from pathlib import Path


_MLX_PACKAGE_FILES = (
    "mlx_import_compat.py",
    "mlx_setup.py",
    "tools/setup_mlx.py",
    "docs/cross-platform-mlx.md",
)

_RECURRENT_PACKAGE_FILES = (
    "tools/native_depth/build_worker.py",
    "tools/native_depth/patch_runtime.py",
    "tools/native_depth/patch_strata.py",
    "tools/native_depth/recurrent-depth.h",
    "tools/native_depth/bitnet-tile.h",
    "tools/native_depth/patch_vision.py",
    "tools/native_depth/vision-depth.h",
    "tools/build_gguf_media_runtime.py",
    "tools/native_depth/build_media_worker.py",
    "tools/native_depth/patch_media_runtime.py",
    "tools/native_depth/media-depth.hpp",
    "docs/pro-recurrent-depth.md",
)


def _project_version() -> str:
    """The app version from pyproject.toml, used in bundle metadata."""
    try:
        text = Path("pyproject.toml").read_text(encoding="utf-8")
    except OSError:
        return "0.0.0"
    match = re.search(r'^version\s*=\s*"([0-9][0-9A-Za-z.+-]*)"', text, re.M)
    return match.group(1) if match else "0.0.0"


def build_windows_launcher(destination_dir) -> Path:
    """Compile SmartAI.exe, the native Windows entry point, with CMake.

    Package managers (winget, Chocolatey, Scoop) link to an .exe, not a batch
    file. The launcher starts the packaged Python bootstrap without a console.
    """
    if platform.system() != "Windows":
        raise RuntimeError("The native Windows launcher must be built on Windows.")
    cmake = shutil.which("cmake")
    if not cmake:
        raise RuntimeError("Building the Windows launcher requires CMake and a C compiler.")
    source = Path(__file__).resolve().parent / "packaging" / "windows_launcher"
    target = Path(destination_dir) / "SmartAI.exe"
    with tempfile.TemporaryDirectory(prefix="smartai-launcher-", dir=os.getenv("RUNNER_TEMP") or None) as build:
        subprocess.run([cmake, "-S", str(source), "-B", build,
                        "-DCMAKE_BUILD_TYPE=Release"], check=True)
        subprocess.run([cmake, "--build", build, "--config", "Release"], check=True)
        built = list(Path(build).rglob("SmartAI.exe"))
        if len(built) != 1:
            raise RuntimeError("The Windows launcher build did not produce exactly one SmartAI.exe.")
        shutil.copy2(built[0], target)
    with open(target, "rb") as handle:
        if handle.read(2) != b"MZ":
            raise RuntimeError("The Windows launcher compiler did not produce a native executable.")
    return target


def _embed_runtime(code_dir):
    root = os.getenv("SMARTAI_EMBEDDED_RUNTIME", "")
    if not root:
        return
    target = os.path.join(code_dir, "runtime", "python")
    if os.path.exists(target):
        shutil.rmtree(target)
    shutil.copytree(root, target, symlinks=False)
    for filename in ("bootstrap_runtime.py", "cuda_addon.py", "package_smoke.py"):
        shutil.copy2(filename, os.path.join(code_dir, filename))


def _write_macos_runtime_scripts(app_code_dir: str):
    """Provide explicit dependency setup and one shared package launch path."""
    launch = r'''#!/usr/bin/env bash
set -e
export PYTHONDONTWRITEBYTECODE=1
SMARTAI_CODE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SMARTAI_CODE_DIR"
if [ -x "$SMARTAI_CODE_DIR/runtime/python/bin/python3" ]; then
    exec "$SMARTAI_CODE_DIR/runtime/python/bin/python3" "$SMARTAI_CODE_DIR/bootstrap_runtime.py" "$@"
fi
export PATH="/opt/homebrew/bin:/opt/homebrew/sbin:/usr/local/bin:$HOME/.pyenv/shims:$HOME/.local/bin:$PATH"
SMARTAI_VENV="$HOME/Library/Application Support/SmartAI/python"
SMARTAI_PYTHON=""
SMARTAI_VENDOR="$SMARTAI_CODE_DIR/vendor/python3.10"
if [ -d "$SMARTAI_VENDOR" ]; then
    for candidate in "$(command -v python3.10 || true)" /opt/homebrew/bin/python3.10 /usr/local/bin/python3.10; do
        if [ -n "$candidate" ] && [ -x "$candidate" ] && "$candidate" -c 'import sys,tkinter;assert sys.version_info[:2] == (3,10)' 2>/dev/null; then
            SMARTAI_PYTHON="$candidate"
            break
        fi
    done
fi
for candidate in "$SMARTAI_PYTHON" "$SMARTAI_VENV/bin/python" "$(command -v python3 || true)" /opt/homebrew/bin/python3 /usr/local/bin/python3; do
    if [ -n "$candidate" ] && [ -x "$candidate" ] && "$candidate" -c 'import sys, tkinter; assert sys.version_info >= (3, 10)' 2>/dev/null; then
        SMARTAI_PYTHON="$candidate"
        break
    fi
done
if [ -z "$SMARTAI_PYTHON" ]; then
    echo "Python 3.10+ with Tkinter is required. Install a native Python, then relaunch."
    exit 1
fi
# Prefer the dependencies packaged with the portable macOS release.
if [ -d "$SMARTAI_VENDOR" ] && "$SMARTAI_PYTHON" -c 'import sys; assert sys.version_info[:2] == (3, 10)' 2>/dev/null; then
    export PYTHONPATH="$SMARTAI_VENDOR${PYTHONPATH:+:$PYTHONPATH}"
    exec "$SMARTAI_PYTHON" "$SMARTAI_CODE_DIR/app_gui.py" "$@"
fi
SMARTAI_REQ_HASH="$("$SMARTAI_PYTHON" -c 'import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$SMARTAI_CODE_DIR/requirements.txt")"
SMARTAI_READY_HASH="$(cat "$SMARTAI_VENV/.smartai-deps-ready" 2>/dev/null || true)"
if [ "$SMARTAI_REQ_HASH" != "$SMARTAI_READY_HASH" ] || [ ! -x "$SMARTAI_VENV/bin/python" ]; then
    /bin/bash "$SMARTAI_CODE_DIR/Install_Dependencies.command" || exit 1
fi
exec "$SMARTAI_VENV/bin/python" "$SMARTAI_CODE_DIR/app_gui.py" "$@"
'''
    install = r'''#!/usr/bin/env bash
set -e
export PYTHONDONTWRITEBYTECODE=1
SMARTAI_CODE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SMARTAI_CODE_DIR"
if [ -x "$SMARTAI_CODE_DIR/runtime/python/bin/python3" ]; then
    exec "$SMARTAI_CODE_DIR/runtime/python/bin/python3" "$SMARTAI_CODE_DIR/bootstrap_runtime.py" --install-only
fi
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.pyenv/shims:$HOME/.local/bin:$PATH"
SMARTAI_PYTHON=""
for candidate in "$(command -v python3 || true)" /opt/homebrew/bin/python3 /usr/local/bin/python3; do
    if [ -n "$candidate" ] && [ -x "$candidate" ] && "$candidate" -c 'import sys,tkinter;assert sys.version_info >= (3,10)' 2>/dev/null; then
        SMARTAI_PYTHON="$candidate"
        break
    fi
done
if [ -z "$SMARTAI_PYTHON" ]; then
    echo "Install Python 3.10+ with Tkinter before running this dependency installer."
    exit 1
fi
SMARTAI_ARCH="$("$SMARTAI_PYTHON" -c 'import platform; print(platform.machine())')"
if [ "$(uname -m)" = arm64 ] && [ "$SMARTAI_ARCH" != arm64 ]; then
    echo "Use an arm64 Python on Apple Silicon; an Intel Python cannot build the native Metal runtime."
    exit 1
fi
SMARTAI_VENV="$HOME/Library/Application Support/SmartAI/python"
echo "Installing Studio dependencies into $SMARTAI_VENV. This downloads Python packages, not model weights."
"$SMARTAI_PYTHON" -m venv "$SMARTAI_VENV"
"$SMARTAI_VENV/bin/python" -m pip install --upgrade pip
SMARTAI_BUILD_ARGS=()
if [ "$SMARTAI_ARCH" = arm64 ]; then
    echo "Building stock llama-cpp-python with Metal. Xcode Command Line Tools must be installed."
    export CMAKE_ARGS="${CMAKE_ARGS:+$CMAKE_ARGS }-DGGML_METAL=on"
    SMARTAI_BUILD_ARGS=(--no-binary=llama-cpp-python)
fi
"$SMARTAI_VENV/bin/python" -m pip install "${SMARTAI_BUILD_ARGS[@]}" -r "$SMARTAI_CODE_DIR/requirements.txt"
SMARTAI_REQ_HASH="$("$SMARTAI_VENV/bin/python" -c 'import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$SMARTAI_CODE_DIR/requirements.txt")"
printf '%s\n' "$SMARTAI_REQ_HASH" > "$SMARTAI_VENV/.smartai-deps-ready"
echo "Dependencies installed. Launch SmartAI.app or Launch_SmartAI_macOS.command."
'''
    for name, content in (("launch_studio.sh", launch), ("Install_Dependencies.command", install)):
        path = os.path.join(app_code_dir, name)
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
        os.chmod(path, 0o755)


def _build_macos_native_launcher(executable, runtime):
    """Embed the selected CPython without giving the GUI Python's app identity."""
    if platform.system() != "Darwin":
        raise RuntimeError("The native Mac application launcher must be built on macOS.")
    runtime = Path(runtime)
    headers = list(runtime.glob("include/python*/Python.h"))
    if len(headers) != 1:
        raise RuntimeError("The packaged Python must contain one matching set of embedding headers.")
    include = headers[0].parent
    library = "lib" + include.name + ".dylib"
    if not (runtime / "lib" / library).is_file():
        raise RuntimeError("The packaged Python is missing its embedding library: " + library)
    source = Path(__file__).resolve().parent / "packaging/macos_launcher.c"
    subprocess.run([
        "xcrun", "--sdk", "macosx", "clang", "-O2", "-Wall", "-Wextra", "-Werror",
        "-mmacosx-version-min=12.0", "-I", str(include),
        '-DSMARTAI_PYTHON_LIBRARY="' + library + '"', str(source),
        "-framework", "CoreFoundation", "-o", str(executable),
    ], check=True)
    with open(executable, "rb") as handle:
        if handle.read(4) not in {b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf"}:
            raise RuntimeError("The Mac launcher compiler did not produce a native executable.")
    os.chmod(executable, 0o755)


def create_macos_bundle(dist_dir: str, app_name: str):
    """Creates a native macOS .app bundle and compiles a .dmg disk image installer."""
    print(f"[*] Assembling macOS {app_name}.app Application Bundle...")
    app_bundle = os.path.join(dist_dir, f"{app_name}.app")
    contents_dir = os.path.join(app_bundle, "Contents")
    macos_dir = os.path.join(contents_dir, "MacOS")
    resources_dir = os.path.join(contents_dir, "Resources")
    app_code_dir = os.path.join(resources_dir, "app")

    # A release's GUI must remain in a native .app executable. An AppleScript
    # applet that backgrounds bare Python loses the Dock/menu application name.
    native_launcher = bool(os.getenv("SMARTAI_EMBEDDED_RUNTIME"))
    if native_launcher and os.path.exists(app_bundle):
        shutil.rmtree(app_bundle)
    # Retain the source-only launcher for bundles without a packaged runtime.
    if not native_launcher and shutil.which("osacompile"):
        applescript = f"""
on run
    set myPath to POSIX path of (path to me)
    set resDir to myPath & "Contents/Resources/app"
    set logFile to "/tmp/smartai_launch.log"
    set shScript to "/bin/bash " & quoted form of (resDir & "/launch_studio.sh") & " > " & quoted form of logFile & " 2>&1 &"
    try
        do shell script shScript
    on error errMsg
        display dialog ("Could not launch Smart AI Studio: " & errMsg) buttons {{"OK"}} default button "OK" with icon stop
    end try
end run
"""
        if os.path.exists(app_bundle):
            shutil.rmtree(app_bundle, ignore_errors=True)
        subprocess.run(["osacompile", "-o", app_bundle, "-e", applescript], check=True)

    os.makedirs(macos_dir, exist_ok=True)
    os.makedirs(app_code_dir, exist_ok=True)

    # 2. Copy application source trees & icons
    for item in ["app_gui.py", "main.py", "master_4000_eval_suite.py", "run_studio_complete.py", "config", "core", "memory", "consolidation", "eval", "accelerator_runtime.py", "tools/prepare_speculative_runtime.py", *_RECURRENT_PACKAGE_FILES, "docs/ternary-speedups.md", "docs/bonsai25-models.md", "docs/local-model-api.md", "docs/eagle4-acceleration.md", "docs/qwen4-presets.md", "app_icon.png", "AppIcon.icns", "requirements.txt", "pyproject.toml"]:
        src = os.path.abspath(item)
        dst = os.path.join(app_code_dir, item)
        if os.path.isdir(src):
            if os.path.exists(dst):
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
        elif os.path.isfile(src):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)

    _embed_runtime(app_code_dir)
    _write_macos_runtime_scripts(app_code_dir)
    if native_launcher:
        _build_macos_native_launcher(os.path.join(macos_dir, "applet"),
                                     os.path.join(app_code_dir, "runtime", "python"))

    if os.path.exists("AppIcon.icns"):
        shutil.copy2("AppIcon.icns", os.path.join(resources_dir, "AppIcon.icns"))
        shutil.copy2("AppIcon.icns", os.path.join(resources_dir, "applet.icns"))

    # 3. Write Info.plist
    plist_content = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>English</string>
    <key>CFBundleDisplayName</key>
    <string>Smart AI Studio</string>
    <key>CFBundleExecutable</key>
    <string>applet</string>
    <key>CFBundleIconFile</key>
    <string>applet</string>
    <key>CFBundleIdentifier</key>
    <string>com.smartai.studio</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>Smart AI Studio</string>
    {'<key>SmartAINativeLauncher</key><integer>1</integer>' if native_launcher else ''}
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleSignature</key>
    <string>aplt</string>
    <key>CFBundleShortVersionString</key>
    <string>{_project_version()}</string>
    <key>CFBundleVersion</key>
    <string>2</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>LSMinimumSystemVersion</key>
    <string>12.0</string>
    <key>LSApplicationCategoryType</key>
    <string>public.app-category.developer-tools</string>
    <key>NSHumanReadableCopyright</key>
    <string>Copyright © 2026 Smart AI Studio Contributors. All rights reserved.</string>
    <key>NSSupportsAutomaticGraphicsSwitching</key>
    <true/>
</dict>
</plist>
"""
    with open(os.path.join(contents_dir, "Info.plist"), "w", encoding="utf-8", newline="\n") as f:
        f.write(plist_content)

    # 4. Clear macOS quarantine attributes
    if platform.system() == "Darwin":
        try:
            subprocess.run(["xattr", "-cr", app_bundle], capture_output=True)
        except Exception:
            pass

    print(f"[✓] macOS Application Bundle created at: {app_bundle}")

    # 4. Generate .dmg disk image installer
    if shutil.which("hdiutil") and os.getenv("SMARTAI_PACKAGE_ASSEMBLY_ONLY") != "1":
        dmg_path = os.path.join(dist_dir, f"{app_name}-macOS-arm64.dmg")
        if os.path.exists(dmg_path):
            os.remove(dmg_path)

        dmg_temp = os.path.join(dist_dir, "dmg_staging")
        if os.path.exists(dmg_temp):
            shutil.rmtree(dmg_temp, ignore_errors=True)
        os.makedirs(dmg_temp, exist_ok=True)
        shutil.copytree(app_bundle, os.path.join(dmg_temp, f"{app_name}.app"))
        
        # Copy quick launchers and helper scripts
        for helper in ["Fix_Mac_Permissions.command", "README.md"]:
            helper_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), helper)
            if os.path.exists(helper_path):
                dest = os.path.join(dmg_temp, helper)
                shutil.copy2(helper_path, dest)
                if helper.endswith(".command"):
                    os.chmod(dest, 0o755)

        for name, target in (("Launch_SmartAI_macOS.command", "launch_studio.sh"),
                             ("Install_Dependencies.command", "Install_Dependencies.command")):
            dest = os.path.join(dmg_temp, name)
            with open(dest, "w", encoding="utf-8", newline="\n") as handle:
                handle.write('#!/usr/bin/env bash\nset -e\n'
                             'SMARTAI_PACKAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n'
                             f'exec /bin/bash "$SMARTAI_PACKAGE_DIR/{app_name}.app/Contents/Resources/app/{target}" "$@"\n')
            os.chmod(dest, 0o755)

        if os.path.exists(dmg_path):
            try:
                os.remove(dmg_path)
            except Exception:
                pass

        print(f"[*] Compiling DMG disk image installer: {dmg_path}...")
        cmd = [
            "hdiutil", "create",
            "-volname", f"{app_name}",
            "-srcfolder", dmg_temp,
            "-ov",
            "-format", "UDZO",
            dmg_path
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)

        # Create the ordinary portable zip unless CI will replace it with the
        # streamed Bonsai-2 bundled archive (which is too large for one GitHub asset).
        zip_path = os.path.join(dist_dir, f"{app_name}-macOS-arm64.zip")
        bundle_release = os.getenv("SMARTAI_MODEL_BUNDLE_RELEASE", "0") == "1"
        if not bundle_release:
            if os.path.exists(zip_path):
                try:
                    os.remove(zip_path)
                except Exception:
                    pass
            shutil.make_archive(os.path.join(dist_dir, f"{app_name}-macOS-arm64"), "zip", dmg_temp)
            if os.path.exists(zip_path):
                zsize = os.path.getsize(zip_path) / (1024 * 1024)
                print(f"[✓] SUCCESS: macOS Portable Zip Bundle generated: {zip_path} ({zsize:.2f} MB)")
        else:
            print("[*] CI model-bundle mode: normal macOS zip deferred to streamed multipart builder.")
        shutil.rmtree(dmg_temp, ignore_errors=True)


def create_windows_bundle(dist_dir: str, app_name: str):
    """Creates standalone Windows application package with .exe / .vbs launcher."""
    print(f"[*] Assembling Windows {app_name} standalone package...")
    win_dir = os.path.join(dist_dir, f"{app_name}-Windows")
    os.makedirs(win_dir, exist_ok=True)

    # Copy application source trees
    for item in ["app_gui.py", "main.py", "master_4000_eval_suite.py", "run_studio_complete.py", "config", "core", "memory", "consolidation", "eval", "accelerator_runtime.py", "tools/prepare_speculative_runtime.py", *_MLX_PACKAGE_FILES, *_RECURRENT_PACKAGE_FILES, "docs/ternary-speedups.md", "docs/bonsai25-models.md", "docs/local-model-api.md", "docs/eagle4-acceleration.md", "docs/qwen4-presets.md", "app_icon.png", "requirements.txt", "pyproject.toml"]:
        src = os.path.abspath(item)
        dst = os.path.join(win_dir, item)
        if os.path.isdir(src):
            if os.path.exists(dst):
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
        elif os.path.isfile(src):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)

    # 1. Create Windows Batch Launcher (SmartAI.bat)
    _embed_runtime(win_dir)
    # Release builds also get SmartAI.exe, a native launcher for package managers.
    if os.getenv("SMARTAI_EMBEDDED_RUNTIME") and platform.system() == "Windows":
        build_windows_launcher(win_dir)
    bat_content = f"""@echo off
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"
if exist "%~dp0runtime\\python\\python.exe" (
    "%~dp0runtime\\python\\python.exe" "%~dp0bootstrap_runtime.py" %*
    exit /b !ERRORLEVEL!
)
set "SMARTAI_ENV=%LOCALAPPDATA%\\SmartAI\\python"
set "SMARTAI_PYTHON=%SMARTAI_ENV%\\Scripts\\python.exe"
if not exist "%SMARTAI_PYTHON%" (
    echo First launch: preparing private Smart AI Studio Python environment...
    where py >nul 2>&1 && py -3 -m venv "%SMARTAI_ENV%"
    if not exist "%SMARTAI_PYTHON%" (
        where python >nul 2>&1 && python -m venv "%SMARTAI_ENV%"
    )
    if not exist "%SMARTAI_PYTHON%" (
        echo Python is not installed. Trying the official winget installer...
        where winget >nul 2>&1 && winget install --id Python.Python.3.12 --exact --silent --accept-package-agreements --accept-source-agreements
        where py >nul 2>&1 && py -3.12 -m venv "%SMARTAI_ENV%"
    )
)
if not exist "%SMARTAI_PYTHON%" (
    echo Unable to install Python 3.10+ automatically. Install Python and rerun SmartAI.bat.
    pause
    exit /b 1
)
"%SMARTAI_PYTHON%" -c "import sys,tkinter;assert sys.version_info >= (3,10)" >nul 2>&1
if errorlevel 1 (
    echo Python 3.10+ with Tkinter is required. Install or update Python, then rerun.
    pause
    exit /b 1
)
for /f %%H in ('"%SMARTAI_PYTHON%" -c "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" "%~dp0requirements.txt"') do set "SMARTAI_REQ_HASH=%%H"
set "SMARTAI_READY_HASH="
if exist "%SMARTAI_ENV%\\.smartai-deps-ready" (
    set /p SMARTAI_READY_HASH=<"%SMARTAI_ENV%\\.smartai-deps-ready"
)
if not "!SMARTAI_READY_HASH!"=="!SMARTAI_REQ_HASH!" (
    echo Installing or updating Smart AI Studio dependencies in a user-owned environment...
    "%SMARTAI_PYTHON%" -m pip install -r "%~dp0requirements.txt"
    if errorlevel 1 (
        echo Dependency setup failed. Check the messages above, then retry.
        pause
        exit /b 1
    )
    > "%SMARTAI_ENV%\\.smartai-deps-ready" echo !SMARTAI_REQ_HASH!
)
"%SMARTAI_PYTHON%" "%~dp0app_gui.py" %*
exit /b %ERRORLEVEL%
"""
    with open(os.path.join(win_dir, f"{app_name}.bat"), "w") as f:
        f.write(bat_content)

    # 2. Create Windowed Silent VBS Launcher (SmartAI.vbs)
    vbs_content = f"""Set WshShell = CreateObject("WScript.Shell")
Set FSO = CreateObject("Scripting.FileSystemObject")
Root = FSO.GetParentFolderName(WScript.ScriptFullName)
If FSO.FileExists(Root & "\\SmartAI.exe") Then
    WshShell.Run Chr(34) & Root & "\\SmartAI.exe" & Chr(34), 0, False
ElseIf FSO.FileExists(Root & "\\runtime\\python\\python.exe") Then
    WshShell.Run Chr(34) & Root & "\\runtime\\python\\python.exe" & Chr(34) & " " & Chr(34) & Root & "\\bootstrap_runtime.py" & Chr(34) & " --gui-launch", 0, False
Else
    MsgBox "Open SmartAI.bat once to prepare this source installation.", 48, "Smart AI Studio"
End If
"""
    with open(os.path.join(win_dir, f"{app_name}.vbs"), "w") as f:
        f.write(vbs_content)

    # 3. Create Windows Setup script
    setup_bat = f"""@echo off
echo Smart AI Studio will install dependencies automatically on first run.
call "%~dp0SmartAI.bat"
"""

    with open(os.path.join(win_dir, "Install_Dependencies.bat"), "w") as f:
        f.write(setup_bat)

    # Zip Windows package
    if os.getenv("SMARTAI_PACKAGE_ASSEMBLY_ONLY") == "1":
        return

    shutil.make_archive(win_dir, "zip", root_dir=dist_dir, base_dir=f"{app_name}-Windows")
    print(f"[✓] SUCCESS: Windows standalone package generated at: {win_dir}.zip")


def create_linux_bundle(dist_dir: str, app_name: str):
    """Creates Linux AppDir, desktop shortcut, AppRun, and tar.gz package."""
    print(f"[*] Assembling Linux {app_name} AppDir & standalone package...")
    linux_dir = os.path.join(dist_dir, f"{app_name}-Linux")
    appdir = os.path.join(linux_dir, f"{app_name}.AppDir")
    usr_bin = os.path.join(appdir, "usr", "bin")
    os.makedirs(usr_bin, exist_ok=True)

    # Copy application code into AppDir
    for item in ["app_gui.py", "main.py", "master_4000_eval_suite.py", "run_studio_complete.py", "config", "core", "memory", "consolidation", "eval", "accelerator_runtime.py", "tools/prepare_speculative_runtime.py", *_MLX_PACKAGE_FILES, *_RECURRENT_PACKAGE_FILES, "docs/ternary-speedups.md", "docs/bonsai25-models.md", "docs/local-model-api.md", "docs/eagle4-acceleration.md", "docs/qwen4-presets.md", "app_icon.png", "requirements.txt", "pyproject.toml"]:
        src = os.path.abspath(item)
        dst = os.path.join(usr_bin, item)
        if os.path.isdir(src):
            if os.path.exists(dst):
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
        elif os.path.isfile(src):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)

    # 1. Create AppRun script
    _embed_runtime(os.path.join(appdir, "usr", "bin"))
    apprun_content = f"""#!/bin/sh
set -eu
HERE="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
SMARTAI_CODE_DIR="$HERE/usr/bin"
if [ -x "$SMARTAI_CODE_DIR/runtime/python/bin/python3" ]; then
    exec "$SMARTAI_CODE_DIR/runtime/python/bin/python3" "$SMARTAI_CODE_DIR/bootstrap_runtime.py" "$@"
fi
SMARTAI_ENV="${{XDG_DATA_HOME:-$HOME/.local/share}}/SmartAI/python"
elevate() {{
    if [ "$(id -u)" -eq 0 ]; then "$@"
    elif command -v sudo >/dev/null 2>&1; then sudo "$@"
    else return 1
    fi
}}
if ! command -v python3 >/dev/null 2>&1; then
    echo "Python 3.10+ is required. Install the operating-system Python package." >&2
    exit 1
fi
if ! python3 -c 'import sys,tkinter; assert sys.version_info >= (3,10)' 2>/dev/null; then
    echo "Installing the missing Tkinter system package for the GUI..."
    if command -v apt-get >/dev/null 2>&1; then
        elevate apt-get update && elevate apt-get install -y python3-tk python3-venv || exit 1
    elif command -v dnf >/dev/null 2>&1; then
        elevate dnf install -y python3-tkinter || exit 1
    elif command -v pacman >/dev/null 2>&1; then
        elevate pacman -S --needed --noconfirm tk || exit 1
    else
        echo "Python 3.10+ with Tkinter is required; install your distribution's tkinter package." >&2
        exit 1
    fi
fi
if [ ! -x "$SMARTAI_ENV/bin/python" ]; then
    if ! python3 -m venv "$SMARTAI_ENV"; then
        if command -v apt-get >/dev/null 2>&1; then
            elevate apt-get install -y python3-venv || exit 1
            python3 -m venv "$SMARTAI_ENV" || exit 1
        else
            echo "Python venv is missing. Install the OS python3-venv package." >&2
            exit 1
        fi
    fi
fi
SMARTAI_REQ_HASH="$("$SMARTAI_ENV/bin/python" -c 'import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$SMARTAI_CODE_DIR/requirements.txt")"
SMARTAI_READY_HASH="$(cat "$SMARTAI_ENV/.smartai-deps-ready" 2>/dev/null || true)"
if [ "$SMARTAI_REQ_HASH" != "$SMARTAI_READY_HASH" ]; then
    echo "Installing or updating Smart AI Studio dependencies..."
    "$SMARTAI_ENV/bin/python" -m pip install -r "$SMARTAI_CODE_DIR/requirements.txt" || exit 1
    printf '%s\n' "$SMARTAI_REQ_HASH" > "$SMARTAI_ENV/.smartai-deps-ready"
fi
exec "$SMARTAI_ENV/bin/python" "$SMARTAI_CODE_DIR/app_gui.py" "$@"
"""
    apprun_path = os.path.join(appdir, "AppRun")
    with open(apprun_path, "w") as f:
        f.write(apprun_content)
    os.chmod(apprun_path, os.stat(apprun_path).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    # 2. Create .desktop file
    desktop_content = f"""[Desktop Entry]
Name={app_name}
Exec=AppRun
Icon=smartai
Type=Application
Categories=Development;Science;ArtificialIntelligence;
Comment=Smart AI 27B Autonomous Reasoning System
Terminal=false
"""
    with open(os.path.join(appdir, f"{app_name}.desktop"), "w") as f:
        f.write(desktop_content)

    # 3. Create root launcher in linux_dir
    launcher_sh = f"""#!/usr/bin/env bash
DIR="$( cd "$( dirname "${{BASH_SOURCE[0]}}" )" >/dev/null 2>&1 && pwd )"
cd "$DIR/{app_name}.AppDir"
./AppRun "$@"
"""
    launcher_path = os.path.join(linux_dir, f"{app_name}.sh")
    with open(launcher_path, "w") as f:
        f.write(launcher_sh)
    os.chmod(launcher_path, os.stat(launcher_path).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    # 4. Create Linux/Unix Dependency Setup script
    install_sh = f"""#!/usr/bin/env bash
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
echo "Smart AI Studio sets up its private dependencies automatically on first launch."
exec "$HERE/{app_name}.sh" "$@"
"""
    install_path = os.path.join(linux_dir, "install_dependencies.sh")
    with open(install_path, "w") as f:
        f.write(install_sh)
    os.chmod(install_path, os.stat(install_path).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    if os.getenv("SMARTAI_PACKAGE_ASSEMBLY_ONLY") == "1":
        return

    # Create Linux x86_64 tar.gz archive
    tar_path = shutil.make_archive(
        base_name=os.path.join(dist_dir, f"{app_name}-Linux-x86_64"),
        format="gztar",
        root_dir=dist_dir,
        base_dir=f"{app_name}-Linux"
    )
    print(f"[✓] SUCCESS: Linux standalone package generated: {tar_path}")

    # Create Generic Unix / POSIX tar.gz archive (BSD / Solaris / Generic Unix)
    unix_tar_path = shutil.make_archive(
        base_name=os.path.join(dist_dir, f"{app_name}-Unix-POSIX"),
        format="gztar",
        root_dir=dist_dir,
        base_dir=f"{app_name}-Linux"
    )
    print(f"[✓] SUCCESS: Unix/POSIX standalone package generated: {unix_tar_path}")


def main():
    dist_dir = os.path.abspath("dist")
    app_name = "SmartAI"

    if os.path.exists(dist_dir):
        shutil.rmtree(dist_dir)
    os.makedirs(dist_dir, exist_ok=True)

    print("=" * 75)
    print("  SMART AI: MULTI-PLATFORM PACKAGING (DMG, EXE/ZIP, APPIMAGE/TAR)")
    print("=" * 75 + "\n")

    # 1. macOS .app & .dmg
    create_macos_bundle(dist_dir, app_name)

    # 2. Windows package
    create_windows_bundle(dist_dir, app_name)

    # 3. Linux package
    create_linux_bundle(dist_dir, app_name)

    print("\n" + "=" * 75)
    print("  ALL SMART AI PACKAGES GENERATED SUCCESSFULLY")
    print(f"  Target directory: {dist_dir}")
    for item in sorted(os.listdir(dist_dir)):
        p = os.path.join(dist_dir, item)
        size_str = f"{os.path.getsize(p)/(1024*1024):.2f} MB" if os.path.isfile(p) else "Directory"
        print(f"  ► {item:<35} [{size_str}]")
    print("=" * 75 + "\n")


if __name__ == "__main__":
    main()
