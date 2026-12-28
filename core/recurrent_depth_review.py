"""Pro visual review on the resident decoder or an exact local MLX-VLM snapshot."""
from contextlib import ExitStack
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from time import monotonic
from types import SimpleNamespace

from core.recurrent_depth import UnsupportedRecurrenceError


def _resident(backend, path, kind, prompt, passes, cancelled):
    from core.native_speed import runtime_lock
    from core.recurrent_depth_python import _installed_depth
    report = dict(requested_passes=passes, status="active", executed=False)
    with runtime_lock(backend), _installed_depth(
        backend, passes, cancelled, report=report, require_vision=kind in ("image", "video")
    ):
        result = backend.review_media_input(path=path, kind=kind, prompt=prompt)
        if not isinstance(result, dict) or not result.get("perception_available"):
            reason = result.get("reason") if isinstance(result, dict) else ""
            raise RuntimeError(reason or "The loaded model could not inspect the supplied media")
    report["status"] = "completed"
    return dict(result, recurrent_depth=report)


def _snapshot(backend):
    from core.mlx_engine import _local_artifact_stamp
    path = getattr(backend, "model_path", None)
    adapter = getattr(backend, "adapter_path", None)
    stamps = (_local_artifact_stamp(path), _local_artifact_stamp(adapter))
    if (not getattr(backend, "_prompt_disk_pristine", False)
            or id(backend.model) != getattr(backend, "_prompt_disk_model_id", None)
            or id(backend.tokenizer) != getattr(backend, "_prompt_disk_tokenizer_id", None)
            or None in stamps or stamps != getattr(backend, "_prompt_load_stamps", None)
            or not path or not Path(path).is_dir()):
        raise UnsupportedRecurrenceError("Isolated visual review cannot reproduce the resident model/adapter snapshot")
    info = getattr(backend, "model_info", {})
    if info.get("bonsai25_mtp") or info.get("controller_runtime") in ("mlx_repo_vlm", "jang_vlm"):
        # Packed projections and managed adapters must stay on their publisher's
        # resident loader, not mlx_vlm.load's standard checkpoint conversion.
        raise UnsupportedRecurrenceError("Publisher-packed visual review requires the loaded publisher VLM")
    return str(Path(path).resolve()), str(Path(adapter).resolve()) if adapter else None


def _isolated(backend, path, kind, prompt, passes, cancelled):
    from core.native_speed import runtime_lock
    review = ((str(prompt or "").strip() or f"Inspect this {kind}.")
              + "\nReturn JSON only with keys description, score, reasoning. "
              "score must be a number from 0 to 100 for how well the actual media satisfies the request. "
              "Do not infer content you cannot directly perceive.")
    with runtime_lock(backend), tempfile.TemporaryDirectory(prefix="smartai-review-") as directory:
        model, adapter = _snapshot(backend)
        receipt = Path(directory) / "execution.json"
        args = [sys.executable, "-m", "core.recurrent_depth_review", str(passes),
                str(receipt), kind, "--model", model, "--prompt", review,
                "--max-tokens", "768", "--temperature", "0.0", "--" + kind, str(Path(path).resolve())]
        if adapter:
            args.extend(["--adapter-path", adapter])
        stop = monotonic() + 300
        with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as process:
            try:
                while True:
                    if cancelled and cancelled():
                        raise InterruptedError("Pro visual review cancelled")
                    if monotonic() >= stop:
                        raise TimeoutError("Pro visual review exceeded five minutes")
                    try:
                        output, error = process.communicate(timeout=.25)
                        break
                    except subprocess.TimeoutExpired:
                        continue
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate()
        if process.returncode:
            raise RuntimeError((error or output or "MLX-VLM review worker failed").strip()[-2000:])
        _snapshot(backend)
        record = json.loads(receipt.read_text(encoding="utf-8"))
        if record.get("executed") is not True or record.get("actual_passes") != passes:
            raise RuntimeError("The visual review worker did not confirm the requested neural passes")
        if kind in ("image", "video") and record.get("vision", {}).get("actual_passes") != passes:
            raise RuntimeError("The visual review worker did not confirm vision encoder recurrence")
    parsed = {}
    left, right = output.rfind("{"), output.rfind("}")
    if 0 <= left < right:
        try:
            parsed = json.loads(output[left:right + 1])
        except ValueError:
            pass
    result = dict(perception_available=True, description=str(parsed.get("description") or output[-4000:]),
                  analysis=str(parsed.get("reasoning") or ""), backend="mlx-vlm", recurrent_depth=record)
    if isinstance(parsed.get("score"), (float, int)):
        result["score"] = max(0., min(100., float(parsed["score"])))
    return result


def review_python_media(engine, backend, path, kind, prompt, passes, cancelled=None):
    """Caller selects only Pro requests. Propagate all post-entry errors."""
    if type(passes) is not int or passes < 2:
        raise ValueError("Recurrent media review requires at least two passes")
    if not Path(path).is_file():
        raise ValueError("Media input file is missing")
    if cancelled and cancelled():
        raise InterruptedError("Pro visual review cancelled")
    hook = getattr(backend, "review_media_input", None)
    checker = getattr(backend, "supports_media_input", None)
    if callable(hook) and (not callable(checker) or checker(kind)):
        owner = getattr(backend, "_mlx_owner", None)
        args = (backend, path, kind, prompt, passes, cancelled)
        return owner.call(_resident, *args) if owner is not None else _resident(*args)
    if engine.active_backend == "mlx":
        return _isolated(backend, path, kind, prompt, passes, cancelled)
    raise UnsupportedRecurrenceError("The resident decoder has no media inspection entry point")


def _main():
    from mlx_vlm.generate import dispatch
    from core.recurrent_depth_python import _installed_depth
    passes, receipt, kind = int(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    del sys.argv[1:4]
    original = dispatch.load
    report = dict(requested_passes=passes, executed=False)
    with ExitStack() as stack:
        stack.callback(setattr, dispatch, "load", original)
        def load(*args, **kwargs):
            model, processor = original(*args, **kwargs)
            stack.enter_context(_installed_depth(SimpleNamespace(model=model), passes, None,
                                report=report, require_vision=kind in ("image", "video")))
            return model, processor
        dispatch.load = load
        dispatch.main()
    report["status"] = "completed"
    receipt.write_text(json.dumps(report), encoding="utf-8")


if __name__ == "__main__":
    _main()
