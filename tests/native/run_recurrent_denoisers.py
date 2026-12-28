"""Run the four real, tiny denoisers locally against an existing Linux CPU Ninja build.

    python -m tools.native_depth.build_media_worker --backend cpu --work-dir WORK --destination WORK/bin
    python tests/native/run_recurrent_denoisers.py WORK/build

This links the fixture to the same internal GGML implementation as the worker.
It downloads no weights and creates the executable and receipts in a temporary directory.
"""
import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile


def run(build):
    cache = (build / "CMakeCache.txt").read_text()
    ninja = next((line.partition("=")[2] for line in cache.splitlines()
                  if line.startswith("CMAKE_MAKE_PROGRAM:FILEPATH=")), None) or shutil.which("ninja")
    if not ninja:
        raise RuntimeError("A Ninja build of the recurrent CPU worker is required")
    # Use Ninja's database as CMake's compile_commands.json is optional.
    entries = json.loads(subprocess.check_output([ninja, "-t", "compdb"], cwd=build))
    unit = next(entry for entry in entries if entry["file"].endswith("/integrations/qwen_image.cpp"))
    compile_options = shlex.split(unit["command"])
    compile_options = compile_options[:compile_options.index("-o")]
    # Do not rewrite the build's original compiler dependency files.
    flags, it = [], iter(compile_options)
    for arg in it:
        if arg in {"-MT", "-MF", "-MQ"}:
            next(it)
        elif arg not in {"-MD", "-MMD"}:
            flags.append(arg)
    target = "bin/libstable-diffusion.so"
    commands = subprocess.check_output([ninja, "-t", "commands", target], cwd=build, text=True)
    link = shlex.split(commands.splitlines()[-1])
    objects = link[link.index(target) + 1:]
    if "&&" in objects:
        objects = objects[:objects.index("&&")]
    with tempfile.TemporaryDirectory(prefix="studio-denoisers-") as temp:
        obj, binary = Path(temp)/"fixture.o", Path(temp)/"fixture"
        source = Path(__file__).resolve().with_name("recurrent_denoisers.cpp")
        subprocess.run([*flags, "-O0", "-g0", "-c", str(source), "-o", str(obj)], cwd=build, check=True)
        subprocess.run([flags[0], "-o", str(binary), str(obj), *objects], cwd=build, check=True)
        for family in ("qwen_image", "qwen_image_2_1", "z_image", "wan"):
            subprocess.run([str(binary), family, str(Path(temp)/(family+".receipt"))], check=True)


if __name__ == "__main__":
    if os.environ.get("GITHUB_ACTIONS"):
        sys.exit("This numerical fixture runs locally only")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    run(parser.parse_args().build.resolve())
