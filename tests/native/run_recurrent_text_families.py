"""Local decoder and projector integration check. No downloads.

Run with gguf-py from the worker's pinned sources, NumPy, Pillow, and one
or more --worker paths to locally compiled recurrent llama-server binaries.
"""
import argparse
import base64
from contextlib import contextmanager
import http.client
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time

import gguf
import numpy as np
from PIL import Image


DEPTH = 8
WIDTH = 32
VOCAB = 262
FEATURE_LAYERS = (0, 2, 3, 4, 7)


class Fixture:
    def __init__(self, path, architecture):
        self.writer = gguf.GGUFWriter(str(path), architecture)
        self.random = np.random.default_rng(9103)

    def weight(self, name, *shape):
        data = self.random.normal(size=shape) / np.sqrt(shape[-1])
        self.writer.add_tensor(name, data.astype(np.float32))

    def affine(self, name, size):
        self.writer.add_tensor(name + ".weight", np.ones(size, dtype=np.float32))
        self.writer.add_tensor(name + ".bias", np.zeros(size, dtype=np.float32))

    def linear(self, name, output_size, input_size):
        self.weight(name + ".weight", output_size, input_size)
        self.writer.add_tensor(name + ".bias", np.zeros(output_size, dtype=np.float32))

    def save(self):
        self.writer.write_header_to_file()
        self.writer.write_kv_data_to_file()
        self.writer.write_tensors_to_file()
        self.writer.close()


def decoder(path, architecture):
    fixture = Fixture(path, architecture)
    writer = fixture.writer
    writer.add_name(f"Native recurrence {architecture} fixture")
    writer.add_embedding_length(WIDTH)
    writer.add_block_count(DEPTH)
    writer.add_context_length(256)
    writer.add_head_count(2)
    writer.add_head_count_kv(2 if architecture == "olmoe" else 1)
    writer.add_feed_forward_length(64)
    writer.add_rope_dimension_count(WIDTH // 2)
    if architecture == "cohere2":
        writer.add_layer_norm_eps(1e-5)
        writer.add_sliding_window(4)
        writer.add_sliding_window_pattern(4)
        writer.add_logit_scale(1.)
    else:
        writer.add_layer_norm_rms_eps(1e-5)
    if architecture == "qwen3vl":
        writer.add_num_deepstack_layers(len(FEATURE_LAYERS))
        writer.add_rope_dimension_sections([2, 3, 3, 0])
    if architecture == "olmoe":
        writer.add_expert_count(4)
        writer.add_expert_used_count(2)
    writer.add_tokenizer_model("llama")
    tokens = ["<unk>", "<s>", "</s>"] + [f"<0x{i:02X}>" for i in range(256)]
    writer.add_token_list(tokens + ["▁", "<|vision_start|>", "<|vision_end|>"])
    writer.add_token_types([2, 3, 3] + [6] * 256 + [1, 3, 3])
    writer.add_token_scores([0.] * VOCAB)
    writer.add_bos_token_id(1)
    writer.add_eos_token_id(2)
    writer.add_unk_token_id(0)
    fixture.weight("token_embd.weight", VOCAB, WIDTH)
    if architecture != "cohere2":
        fixture.weight("output.weight", VOCAB, WIDTH)
    ones = np.ones(WIDTH, dtype=np.float32)
    writer.add_tensor("output_norm.weight", ones)
    for index in range(DEPTH):
        prefix = f"blk.{index}."
        writer.add_tensor(prefix + "attn_norm.weight", ones)
        if architecture != "cohere2":
            writer.add_tensor(prefix + "ffn_norm.weight", ones)
        for projection in ("attn_q", "attn_k", "attn_v", "attn_output"):
            grouped = architecture != "olmoe" and projection in ("attn_k", "attn_v")
            fixture.weight(prefix + projection + ".weight", WIDTH // 2 if grouped else WIDTH, WIDTH)
        if architecture != "cohere2":
            width = WIDTH if architecture == "olmoe" else WIDTH // 2
            for name in ("attn_k_norm", "attn_q_norm"):
                writer.add_tensor(prefix + name + ".weight", np.ones(width, dtype=np.float32))
        if architecture == "olmoe":
            fixture.weight(prefix + "ffn_gate_inp.weight", 4, WIDTH)
            for name in ("ffn_gate_exps", "ffn_up_exps"):
                fixture.weight(prefix + name + ".weight", 4, 64, WIDTH)
            fixture.weight(prefix + "ffn_down_exps.weight", 4, WIDTH, 64)
        else:
            for name in ("ffn_gate", "ffn_up"):
                fixture.weight(prefix + name + ".weight", 64, WIDTH)
            fixture.weight(prefix + "ffn_down.weight", WIDTH, 64)
    fixture.save()


def projector(path):
    fixture = Fixture(path, "clip")
    writer = fixture.writer
    writer.add_name("Native Qwen3-VL deepstack projector fixture")
    writer.add_string("clip.projector_type", "qwen3vl_merger")
    writer.add_bool("clip.has_vision_encoder", True)
    writer.add_bool("clip.use_gelu", True)
    fields = {"embedding_length": 16, "feed_forward_length": 32, "block_count": DEPTH,
              "projection_dim": WIDTH, "image_size": 16, "patch_size": 4, "attention.head_count": 2}
    for name, value in fields.items():
        writer.add_uint32("clip.vision." + name, value)
    writer.add_float32("clip.vision.attention.layer_norm_epsilon", 1e-5)
    writer.add_array("clip.vision.image_mean", [.5, .5, .5])
    writer.add_array("clip.vision.image_std", [.5, .5, .5])
    writer.add_vision_is_deepstack_layers([i in FEATURE_LAYERS for i in range(DEPTH)])
    for name in ("v.patch_embd.weight", "v.patch_embd.weight.1"):
        fixture.weight(name, 16, 3, 4, 4)
    writer.add_tensor("v.patch_embd.bias", np.zeros(16, dtype=np.float32))
    fixture.weight("v.position_embd.weight", 16, 16)
    fixture.affine("v.post_ln", 16)
    for index in range(DEPTH):
        prefix = f"v.blk.{index}."
        for norm in ("ln1", "ln2"):
            fixture.affine(prefix + norm, 16)
        for name, dims in (("attn_qkv", (48, 16)), ("attn_out", (16, 16)),
                           ("ffn_up", (32, 16)), ("ffn_down", (16, 32))):
            fixture.linear(prefix + name, *dims)
        if index in FEATURE_LAYERS:
            prefix = f"v.deepstack.{index}."
            fixture.affine(prefix + "norm", 64)
            fixture.linear(prefix + "fc1", 64, 64)
            fixture.linear(prefix + "fc2", WIDTH, 64)
    fixture.linear("mm.0", 64, 64)
    fixture.linear("mm.2", WIDTH, 64)
    fixture.save()


def request(port, endpoint, data=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    try:
        conn.request("GET" if data is None else "POST", endpoint,
                     None if data is None else json.dumps(data), {"Content-Type": "application/json"})
        response = conn.getresponse()
        payload = json.load(response)
        if response.status != 200:
            raise RuntimeError(f"{endpoint} returned {response.status}: {payload}")
        return payload
    finally:
        conn.close()


@contextmanager
def server(worker, model, directory, passes, vision=False):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    log = directory / "server.log"
    receipt = directory / "projector.tsv"
    receipt.unlink(missing_ok=True)
    args = [str(worker), "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
            "-c", "256", "-t", "2", "-np", "1", "--no-warmup", "--fit", "off", "--spec-type", "none"]
    if vision:
        args.extend(["--mmproj", str(directory / "projector.gguf"), "--image-min-tokens", "8",
                     "--image-max-tokens", "16"])
    env = {**os.environ, "SMARTAI_TARGET_DEPTH_PASSES": str(passes), "SMARTAI_DEPTH_VISION_RECEIPT": str(receipt),
           "LLAMA_MEDIA_MARKER": "<__media__>"}
    with log.open("wb") as out, subprocess.Popen(args, stdout=out, stderr=out, env=env) as process:
        try:
            until = time.monotonic() + 30
            while time.monotonic() < until and process.poll() is None:
                try:
                    properties = request(port, "/props")
                    break
                except (OSError, RuntimeError):
                    time.sleep(.05)
            else:
                raise RuntimeError(log.read_text()[-3300:])
            expected = f"studio-anchored-depth-v1/{passes}/{DEPTH + 2 * (passes - 1)}"
            assert expected in properties["build_info"], properties["build_info"]
            yield port, receipt
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    process.kill()


def replay(port, prompt_for):
    def completion(continuation, length):
        return request(port, "/completion", {
            "prompt": prompt_for(continuation), "n_predict": length, "return_tokens": True,
            "temperature": 0, "cache_prompt": False, "ignore_eos": True, "n_probs": VOCAB,
            "post_sampling_probs": False,
            "logit_bias": [[i, False] for i in range(VOCAB) if not 68 <= i <= 93],
        })

    result = completion([], 3)
    tokens = result["tokens"]
    assert len(tokens) == 3
    distributions = []
    for step, token in enumerate(tokens):
        full = completion(tokens[:step], 1)
        assert full["tokens"] == [token]
        def scores(probs):
            return {entry["id"]: entry["logprob"] for entry in probs["top_logprobs"]}
        incremental = scores(result["completion_probabilities"][step])
        whole = scores(full["completion_probabilities"][0])
        assert incremental.keys() == whole.keys() and len(whole) >= VOCAB - 4
        np.testing.assert_allclose(list(incremental.values()), [whole[i] for i in incremental], atol=2e-3, rtol=0)
        distributions.append(np.array([incremental[i] for i in sorted(incremental)]))
    return distributions[0]


def image_prompt(color):
    stream = io.BytesIO()
    Image.new("RGB", (24, 24), color).save(stream, format="PNG")
    data = base64.b64encode(stream.getvalue()).decode()

    def with_tokens(continuation):
        # The fixture's ASCII letter tokens are byte+3, giving a lossless
        # continuation string inside the native multimodal request.
        text = "<__media__>Describe." + "".join(chr(i - 3) for i in continuation)
        return {"prompt_string": text, "multimodal_data": [data]}

    return with_tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, action="append", required=True)
    args = parser.parse_args()
    if os.getenv("GITHUB_ACTIONS") == "true":
        parser.error("Real inference fixtures run on the local checkout.")
    with tempfile.TemporaryDirectory(prefix="studio-text-graphs-") as job:
        directory = Path(job)
        projector(directory / "projector.gguf")
        for arch in ("cohere2", "olmoe", "qwen3vl"):
            path = directory / f"{arch}.gguf"
            decoder(path, arch)
            for worker in args.worker:
                outcomes = []
                pictures = []
                for passes in (1, 3):
                    with server(worker, path, directory, passes, arch == "qwen3vl") as (port, receipt):
                        outcomes.append(replay(port, lambda suffix: [1, 29, 42, 92, 68, 67, 84, 39, 76] + suffix))
                        if arch == "qwen3vl":
                            first = replay(port, image_prompt((210, 41, 29)))
                            second = replay(port, image_prompt((13, 57, 239)))
                            assert not np.allclose(first, second)
                            pictures.append(first)
                            if passes > 1:
                                assert set(receipt.read_text().splitlines()) == {f"qwen3vl {DEPTH} 3 2 {passes}"}
                assert not np.allclose(outcomes[0], outcomes[1])
                if pictures:
                    assert not np.allclose(pictures[0], pictures[1])
                print(f"{worker} {arch} passed cached/full-prefix replay at B=1 and B=3", flush=True)


if __name__ == "__main__":
    main()
