"""Read the selected publisher's tile recipe for packed ternary projections."""
import configparser
from pathlib import Path

from core.gguf_metadata import _single, MAX_HEADER_BYTES
from core.recurrent_depth import UnsupportedRecurrenceError


# Dimensions and block sizes from the pinned setup_env.py / codegen_tl{1,2}.py.
_FAMILIES = {
    "large": ((1536,4096,256,128,32,96), (1536,1536,128,64,64,192), (4096,1536,256,128,32,96)),
    "3b": ((3200,8640,160,64,32,96), (3200,3200,320,128,64,96), (8640,3200,320,64,32,96)),
    "llama3": ((14336,4096,256,128,32,96), (4096,14336,128,64,64,96),
               (1024,4096,256,128,32,96), (4096,4096,128,64,64,96)),
}


def _recipe(config):
    values = configparser.ConfigParser(interpolation=None)
    if config.stat().st_size > 64 * 1024:
        raise ValueError("oversized tile recipe")
    values.read_string(config.read_text(encoding="utf-8"))
    table = {}
    for section in values.values():
        if not section:
            continue
        m, k, bm, bk, bmm = (section.getint(field) for field in ("m", "k", "bm", "bk", "bmm"))
        if (m, k) in table:
            raise ValueError("duplicate packed projection shape")
        table[m, k] = (bm, bk, bmm)
    return table


def _publisher_recipe(owner, kind):
    repo = str(getattr(owner, "hf_repo_id", "") or getattr(owner, "original_model_path", "")).lower()
    family = {"1bitllm/bitnet_b1_58-large": "large", "1bitllm/bitnet_b1_58-3b": "3b",
              "microsoft/bitnet-b1.58-2b-4t": "3b", "hf1bitllm/llama3-8b-1.58-100b-tokens": "llama3"}.get(repo)
    if repo.startswith("tiiuae/falcon3-") and repo.endswith("-1.58bit"):
        family = "llama3"
    return {(m, k): (bm, bk, bmm) if kind == 38 else (bm, bk2, 32)
            for m, k, bm, bk, bmm, bk2 in _FAMILIES.get(family, ())}


def packed_tile_layout(owner, info):
    types = set(info["quantization_types"]) & {38, 42}
    if not types:
        return ""
    if len(types) != 1:
        raise UnsupportedRecurrenceError("A mixed TL1/TL2 checkpoint requires separate packing recipes")
    kind = types.pop()
    directory = Path(info["model_path"]).parent
    short = "tl1" if kind == 38 else "tl2"
    # The converter does not encode its tile layout in GGUF. Prefer the
    # checkpoint's own conversion recipe over a documented publisher default.
    candidates = [directory / ("kernel_config_" + short + ".ini"), directory / "kernel_config.ini"]
    config = next((path for path in candidates if path.is_file()), None)
    try:
        table = _recipe(config) if config else _publisher_recipe(owner, kind)
        used = {}
        for member in info["files"]:
            header = _single(Path(member), MAX_HEADER_BYTES)
            if header.get("metadata", {}).get("general.alignment", 32) != 32:
                raise ValueError("the pinned exporter uses 32-byte aligned ternary scales")
            for tensor in header["tensors"]:
                if tensor["type"] != kind:
                    continue
                dims = tensor["shape"]
                if len(dims) != 2 or not tensor["name"].startswith("blk.") or not tensor["name"].endswith(".weight"):
                    raise ValueError("only packed transformer projection matrices are supported")
                k, m = dims
                bm, bk, bmm = table[m, k]
                if min(m, k, bm, bk, bmm) <= 0 or max(m, k) > 1048576 or m % bm or bm % bmm:
                    raise ValueError("invalid publisher tile dimensions")
                if kind == 38:
                    if bmm not in (32, 64) or k % bk or bk % (256 // bmm):
                        raise ValueError("incompatible TL1 encoding")
                    payload = m*k//4
                else:
                    if bmm != 32 or bk % 24 or k < 256 or k % bk % 32:
                        raise ValueError("incompatible TL2 triplet/remainder encoding")
                    payload = (k-256)*m//3*5//8 + 256*m//4
                    prefix = k - k % bk
                    if m*prefix//6 + m*prefix//24 + m*(k-prefix)//4 > payload:
                        raise ValueError("TL2 tile payload exceeds the selected format")
                if (payload + 31)//32*32 + 32 > tensor["bytes"]:
                    raise ValueError("truncated packed weights/scale")
                used[m, k] = (bm, bk, bmm)
        if not used or len(used) > 128:
            raise ValueError("missing or excessive packed shape entries")
        return ";".join(",".join(map(str, shape + sizes)) for shape, sizes in sorted(used.items()))
    except (ValueError, TypeError, KeyError, OSError, configparser.Error) as exc:
        raise UnsupportedRecurrenceError("Cannot verify the original BitNet " + short.upper() +
              " tile layout; use the matching publisher kernel_config.ini beside the checkpoint: " + str(exc)) from exc
