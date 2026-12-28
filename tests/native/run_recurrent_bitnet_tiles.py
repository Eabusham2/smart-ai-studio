"""Local numerical comparison of Microsoft TL1/TL2 and the same ternary FP32 weights.

Pass --source for the pinned Microsoft BitNet checkout (including its llama.cpp
submodule) and --worker for a locally built recurrent BitNet llama-server.
The script creates private tiny models, starts only loopback servers, then removes them.
"""
import argparse
import ast
from contextlib import chdir
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


PARENT = "0b341e582afbf9e1011f24744b554c96a3477eb5"
LLAMA = "390c307752ab78fd8189f359d6954c9ba1be74af"
VOCAB = 260
SHAPES = ((256, 256), (512, 256), (256, 512))


def publisher_packers(source):
    # Import just the publisher's five array transforms, avoiding its HF
    # converter CLI/dependencies. Get their bytes from the pinned Git object.
    checkout = subprocess.check_output(["git", "-C", str(source / "3rdparty/llama.cpp"),
                                        "rev-parse", "HEAD"], text=True).strip()
    if checkout != LLAMA:
        raise ValueError("Use the pinned BitNet llama.cpp submodule")
    code = subprocess.check_output(["git", "-C", str(source), "show",
                                    PARENT + ":utils/convert-hf-to-gguf-bitnet.py"], text=True)
    names = {"process_tl1", "preprocess_weights_tl1", "preprocess_weights_tl2",
             "preprocess_two_weights_tl2", "preprocess_three_weights_tl2"}
    functions = [node for node in ast.parse(code).body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(functions) == len(names)
    namespace = {"np": np, "Tuple": tuple}
    exec(compile(ast.Module(body=functions, type_ignores=[]), "pinned-bitnet-packer", "exec"), namespace)
    return namespace


def checkpoint(gguf, packers, directory, kind):
    directory.mkdir()
    (directory / "include").mkdir()
    bk = 96 if kind == "TL2" else 64
    config = "".join(f"[Kernels_{i}]\nm={m}\nk={k}\nbm=64\nbk={bk}\nbmm=32\n"
                     for i, (m, k) in enumerate(SHAPES))
    (directory / "include/kernel_config.ini").write_text(config)
    (directory / "kernel_config.ini").write_text(config)
    path = directory / "test.gguf"
    w = gguf.GGUFWriter(str(path), "bitnet-b1.58")
    w.add_name("Deterministic packed BitNet fixture")
    w.add_embedding_length(256)
    w.add_block_count(8)
    w.add_context_length(512)
    w.add_head_count(1)
    w.add_head_count_kv(1)
    w.add_feed_forward_length(512)
    w.add_rope_dimension_count(256)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_tokenizer_model("llama")
    w.add_token_list(["<unk>", "<s>", "</s>"] + [f"<0x{i:02X}>" for i in range(256)] + ["▁"])
    w.add_token_types([2, 3, 3] + [6] * 256 + [1])
    w.add_token_scores([0.0] * VOCAB)
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_unk_token_id(0)
    rng = np.random.default_rng(730)
    embedding = (rng.standard_normal((VOCAB, 256)) / 16).astype("f4")
    w.add_tensor("token_embd.weight", embedding)
    w.add_tensor("output_norm.weight", np.ones(256, dtype="f4"))
    # Microsoft's converter reads include/kernel_config.ini from its own cwd.
    with chdir(directory):
        for i in range(8):
            prefix = f"blk.{i}."
            for norm in ("attn_norm", "ffn_norm", "attn_sub_norm", "ffn_sub_norm"):
                w.add_tensor(prefix + norm + ".weight", np.ones(512 if norm == "ffn_sub_norm" else 256, dtype="f4"))
            for op in ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"):
                shape = SHAPES[1] if op in {"ffn_gate", "ffn_up"} else SHAPES[2] if op == "ffn_down" else SHAPES[0]
                raw = (rng.standard_normal(shape) / np.sqrt(shape[-1])).astype("f4")
                scale = np.abs(raw).mean().astype("f4")
                ternary = np.rint(raw / scale).clip(-1, 1).astype("i1")
                name = prefix + op + ".weight"
                if kind == "F32":
                    w.add_tensor(name, (ternary * scale).astype("f4"))
                else:
                    data = packers["preprocess_weights_" + kind.lower()](ternary).reshape(-1)
                    w.add_tensor(name, data, raw_shape=shape, raw_dtype=getattr(gguf.GGMLQuantizationType, kind))
                    w.add_tensor(name + "_scale", np.array([scale], dtype="f4"))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path, ";".join(f"{m},{k},64,{bk},32" for m, k in SHAPES)


def predictions(request, port):
    def generate(tokens, count):
        return request(port, "/completion", {"prompt": [1, 8, 22] + tokens, "n_predict": count,
            "temperature": 0., "return_tokens": True, "cache_prompt": False, "ignore_eos": True,
            "n_probs": VOCAB, "post_sampling_probs": False,
            "logit_bias": [[i, False] for i in range(VOCAB) if not 35 <= i < 127]})

    def scores(step):
        return {entry["id"]: entry["logprob"] for entry in step["top_logprobs"]}

    sequence = generate([], 3)
    full_scores = []
    for position, token in enumerate(sequence["tokens"]):
        fresh = generate(sequence["tokens"][:position], 1)
        assert fresh["tokens"] == [token]
        cached = scores(sequence["completion_probabilities"][position])
        replay = scores(fresh["completion_probabilities"][0])
        assert cached.keys() == replay.keys() and len(cached) >= VOCAB - 4
        ids = sorted(replay)
        np.testing.assert_allclose([cached[i] for i in ids], [replay[i] for i in ids], atol=.002, rtol=0)
        full_scores.append([cached[i] for i in ids])
    assert len(full_scores) == 3
    return np.asarray(full_scores)


def main():
    if os.environ.get("GITHUB_ACTIONS") == "true":
        raise SystemExit("The synthetic model integration runs only on a local machine")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--worker", type=Path, required=True)
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    worker = args.worker.resolve(strict=True)
    sys.path.insert(0, str(source / "3rdparty/llama.cpp/gguf-py"))
    import gguf
    from run_recurrent_text_families import request, server
    packers = publisher_packers(source)
    with tempfile.TemporaryDirectory(prefix="bitnet-recurrent-") as tmp:
        root = Path(tmp)
        dense = {}
        for kind in ("F32", "TL1", "TL2"):
            model, layout = checkpoint(gguf, packers, root / kind, kind)
            os.environ["SMARTAI_BITNET_TILE_LAYOUT"] = layout
            for passes in (1, 3):
                with server(worker, model, root, passes) as (port, _receipt):
                    outcome = predictions(request, port)
                if kind == "F32":
                    dense[passes] = outcome
                else:
                    maximum = np.max(np.abs(outcome - dense[passes]))
                    print(f"{kind} B={passes} max log-probability difference vs FP32: {maximum:.6f}")
                    np.testing.assert_allclose(outcome, dense[passes], atol=.002, rtol=0)
        assert not np.allclose(dense[1], dense[3])


if __name__ == "__main__":
    main()
