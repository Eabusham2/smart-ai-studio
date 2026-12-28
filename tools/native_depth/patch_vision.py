"""Extend the pinned mtmd graph on the selected native vision projector."""
from pathlib import Path


def _once(text, old, new):
    if text.count(old) != 1:
        raise ValueError("Unrecognized pinned vision graph near " + old[:80])
    return text.replace(old, new, 1)


def _loop(text, family, depth="n_layer"):
    old = f"    for (int il = 0; il < {depth}; il++) {{"
    text = _once(text, old, f"    studio_vision::graph depth({depth});\n"
                 "    for (int slot = 0; slot < depth.count; ++slot) {\n"
                 "        const int il = depth.source(slot);\n"
                 "        depth.enter(slot, inpL);")
    tail = "        inpL = cur;\n    }"
    if family == "qwen3vl":
        # A deepstack tap contributes once to the decoder's original feature
        # slots. Take the final visit of its physical block, after refinement.
        text = _once(text, "        if (layer.has_deepstack()) {", '        cur = depth.leave(ctx0, slot, cur, "qwen3vl");\n'
                     "        if (depth.last_visit(slot) && layer.has_deepstack()) {")
    else:
        text = text.replace(tail, f'        inpL = depth.leave(ctx0, slot, cur, "{family}");\n    }}', 1)
        if f'depth.leave(ctx0, slot, cur, "{family}")' not in text:
            raise ValueError("Missing native vision residual output")
    if family == "llava":
        text = _once(text, "if (hparams.is_feature_layer(il))", "if (depth.last_visit(slot) && hparams.is_feature_layer(il))")
    if family == "vit":
        text = _once(text, "if (opts.callback_layer_out)", "if (depth.last_visit(slot) && opts.callback_layer_out)")
    return text


def patch_vision(root, stock):
    base = root / "tools/mtmd"
    header = '#include "studio-vision-depth.h"\n'
    changes = {base / "studio-vision-depth.h": Path(__file__).with_name("vision-depth.h").read_text(encoding="utf-8")}
    for family in ("llava", "qwen2vl", "qwen3vl"):
        path = base / "models" / (family + ".cpp")
        changes[path] = '#include "../studio-vision-depth.h"\n' + _loop(
            path.read_text(encoding="utf-8"), family, "max_feature_layer" if family == "llava" else "n_layer")
    vit = base / ("mtmd-graph.cpp" if stock else "clip.cpp")
    source = vit.read_text(encoding="utf-8")
    start = source.index("::build_vit(")
    end = source.index("\n}\n", start)
    changes[vit] = header + source[:start] + _loop(source[start:end], "vit") + source[end:]
    limit = base / ("mtmd-subcontext.h" if stock else "clip.cpp")
    source = changes.get(limit) or header + limit.read_text(encoding="utf-8")
    changes[limit] = _once(source, "int max_nodes = 8192;", "int max_nodes = studio_vision::capacity(8192);")
    compute = base / ("mtmd-subcontext.cpp" if stock else "clip.cpp")
    source = changes.get(compute) or header + compute.read_text(encoding="utf-8")
    call = "ggml_backend_sched_graph_compute(" + ("backends.sched.get()" if stock else "ctx->sched.get()") + ", gf);"
    target = call + "\n    if (status != GGML_STATUS_SUCCESS)"
    changes[compute] = _once(source, target, call +
        "\n    if (status == GGML_STATUS_SUCCESS && !studio_vision::record(gf)) {\n"
        '        LOG_ERR("%s: recurrent vision graph evidence is missing or invalid\\n", __func__);\n'
        "        return false;\n    }\n    if (status != GGML_STATUS_SUCCESS)")
    return changes
