"""One optional, verified native disk prefix for a clean desktop restart.

The transcript remains the source of truth. Missing, incompatible or interrupted
checkpoints never prevent an exact re-prefill of the saved conversation.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
import tempfile


log = logging.getLogger(__name__)


def _paths(archive):
    root = Path(archive.path).resolve().parent / "native_restart_cache"
    key = hashlib.sha256(archive.tab.encode()).hexdigest()
    return root, root / (key + ".bin"), root / (key + ".json")


def _digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _identity(backend):
    fn = getattr(backend, "_slot_checkpoint_identity", None)
    identity = fn() if callable(fn) else None
    if identity is None or not getattr(backend, "_native_disk_prompt_cache_enabled", False):
        return None
    # The server may have been replaced at the same path by a release update.
    # An exact runtime executable identity is required in addition to the
    # existing model/precision/profile slot identity.
    binary = Path(backend.server_path)
    return identity, json.loads(json.dumps(identity, default=str)), _digest(binary)


def discard(archive):
    if not hasattr(archive, "stream_watermark"):
        return
    for path in _paths(archive)[1:]:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            log.debug("Could not discard native restart cache", exc_info=True)


def save(backend, archive):
    """Reuse the existing native slot serializer only when disk cache is enabled."""
    if not hasattr(archive, "stream_watermark"):
        return False
    save_slot = getattr(backend, "save_media_prefix", None)
    if not callable(save_slot):
        return False
    try:
        identity = _identity(backend)
        if identity is None:
            return False
        root, target, record = _paths(archive)
        root.mkdir(parents=True, exist_ok=True)
        mark = archive.stream_watermark()
        with tempfile.TemporaryDirectory(prefix="save-", dir=root) as stage:
            checkpoint = save_slot(stage)
            if not checkpoint:
                return False
            slot_identity, source, tokens, size = checkpoint
            source = Path(source)
            if slot_identity != identity[0] or source.stat().st_size != size or archive.stream_watermark() != mark:
                return False
            metadata = {"schema": 1, "tab": archive.tab, "epoch": mark[0], "seq": mark[1],
                        "identity": identity[1], "binary": identity[2], "tokens": tokens,
                        "size": size, "sha256": _digest(source)}
            tmp_record = Path(stage) / "metadata.json"
            with tmp_record.open("w", encoding="utf-8") as f:
                json.dump(metadata, f, allow_nan=False); f.flush(); os.fsync(f.fileno())
            # Same-volume renames, not a second copy of the slot in RAM.
            source.replace(target)
            tmp_record.replace(record)
        return True
    except (OSError, ValueError, TypeError, RuntimeError, AttributeError):
        log.warning("Native restart prefix not saved; archived context remains available", exc_info=True)
        return False


def restore(backend, archive):
    if not hasattr(archive, "stream_watermark"):
        return False
    restore_slot = getattr(backend, "restore_media_prefix", None)
    if not callable(restore_slot):
        return False
    _, target, record = _paths(archive)
    if not target.is_file() or not record.is_file():
        return False
    try:
        identity = _identity(backend)
        if identity is None:
            return False
        if record.is_symlink() or target.is_symlink() or record.stat().st_size > 32768:
            return False
        data = json.loads(record.read_text(encoding="utf-8"))
        epoch, seq = archive.stream_watermark()
        if (data.get("schema") != 1 or data.get("tab") != archive.tab or data.get("epoch") != epoch
                or type(data.get("seq")) is not int or not 0 <= data["seq"] <= seq
                or data.get("identity") != identity[1] or data.get("binary") != identity[2]
                or type(data.get("tokens")) is not int or data["tokens"] <= 0
                or type(data.get("size")) is not int or data["size"] <= 0
                or target.stat().st_size != data["size"] or _digest(target) != data.get("sha256")):
            discard(archive)
            return False
        # Native restore consumes the file. Prefix reuse still compares the
        # incoming exact prompt, including the newly appended user message.
        return bool(restore_slot((identity[0], target, data["tokens"], data["size"])))
    except (OSError, ValueError, TypeError, RuntimeError, AttributeError):
        log.warning("Native restart prefix unavailable; re-prefilling archived context", exc_info=True)
        return False
    finally:
        if not target.exists():
            try:
                record.unlink(missing_ok=True)
            except OSError:
                pass
