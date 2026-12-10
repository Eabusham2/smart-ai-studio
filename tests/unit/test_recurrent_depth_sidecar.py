"""Checkpoint, process lifetime and ordinary-path coverage for the Pro-only switch."""
import os
from unittest.mock import Mock

import pytest

from core.recurrent_depth import UnsupportedRecurrenceError
from core.recurrent_depth_sidecar import sidecar_depth_scope
from tests.unit.test_tensorfold_mlx_engine import sidecar


def test_one_pass_preserves_loaded_tensorfold_process(sidecar):
    owner, _ = sidecar
    pid = owner.owned_process_ids()
    with sidecar_depth_scope(owner, 1) as target:
        assert target is owner
        assert target.generate_branches("ab", 1) == ["AB"]
    assert owner.owned_process_ids() == pid


def test_reject_custom_model_script_before_unloading(sidecar):
    owner, directory = sidecar
    pid = owner.owned_process_ids()
    (directory / "config.json").write_text('{"model_file":"untrusted.py"}')
    with pytest.raises(UnsupportedRecurrenceError, match="custom MLX"):
        with sidecar_depth_scope(owner, 3):
            pytest.fail("A model script must never run to switch depth.")
    assert owner.owned_process_ids() == pid


def test_restore_when_model_load_fails(sidecar, monkeypatch):
    from core import recurrent_depth_sidecar as depth
    owner, directory = sidecar
    pid = owner.owned_process_ids()
    monkeypatch.setattr(depth, "_mlx_runtime", lambda path: object())
    monkeypatch.setattr(depth._MLXCheckpoint, "load", Mock(side_effect=ValueError("bad weights")))
    monkeypatch.setattr(depth._MLXCheckpoint, "close", lambda self: None)
    with pytest.raises(UnsupportedRecurrenceError, match="bad weights"):
        with sidecar_depth_scope(owner, 2):
            pytest.fail("A failed load cannot produce candidates.")
    assert owner.owned_process_ids() and owner.owned_process_ids() != pid
    assert owner.loaded_snapshot == str(directory.resolve())
    assert owner.generate_branches("ab", 1) == ["AB"]


def test_restore_when_original_suspend_partially_fails(sidecar, monkeypatch):
    from core import recurrent_depth_sidecar as depth
    owner, directory = sidecar
    unload = owner.unload_model
    def fail_once():
        monkeypatch.setattr(owner, "unload_model", unload)
        unload()
        raise RuntimeError("interrupted suspend")
    monkeypatch.setattr(owner, "unload_model", fail_once)
    monkeypatch.setattr(depth, "_mlx_runtime", lambda path: object())
    monkeypatch.setattr(depth._MLXCheckpoint, "close", lambda self: None)
    with pytest.raises(RuntimeError, match="interrupted suspend"):
        with sidecar_depth_scope(owner, 2):
            pytest.fail("A failed suspension cannot serve requests.")
    assert owner.loaded_snapshot == str(directory.resolve()) and owner.owned_process_ids()


@pytest.fixture
def packed_sidecar(sidecar):
    import json
    if os.environ.get("GITHUB_ACTIONS") == "true":
        pytest.skip("Real-model inference is validated locally.")
    mx = pytest.importorskip("mlx.core")
    from mlx_import_compat import load_mlx_lm
    try:
        load_mlx_lm()
    except ImportError:
        pytest.skip("Native MLX-LM is required for the packed checkpoint test.")
    from mlx_lm.models.llama import Model, ModelArgs
    from mlx.utils import tree_flatten
    import mlx.nn as nn
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    owner, directory = sidecar
    # Model parameters are native packed affine 4-bit weights, created without downloads.
    config = dict(model_type="llama", hidden_size=64, num_hidden_layers=4, intermediate_size=64,
                  num_attention_heads=2, num_key_value_heads=2, rms_norm_eps=1e-5, vocab_size=128,
                  tie_word_embeddings=False, max_position_embeddings=200)
    model = Model(ModelArgs.from_dict(config))
    nn.quantize(model, group_size=64, bits=4)
    mx.save_safetensors(str(directory / "model.safetensors"), dict(tree_flatten(model.parameters())))
    config.update(quantization={"group_size": 64, "bits": 4}, eos_token_id=2)
    (directory / "config.json").write_text(json.dumps(config))
    words = {chr(i) if 33 <= i < 127 else f"special{i}": i for i in range(128)}
    tok = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel(words, unk_token="special0")),
                                  unk_token="special0", eos_token="special2")
    tok.save_pretrained(str(directory))
    return owner


def test_packed_mlx_checkpoint_runs_in_private_stage_and_restores_sidecar(packed_sidecar):
    import mlx.core as mx
    owner = packed_sidecar
    pid = owner.owned_process_ids()
    with sidecar_depth_scope(owner, 3) as target:
        assert owner.owned_process_ids() == [] and target.runtime == "mlx_lm"
        assert target.model.model.layers[0].self_attn.q_proj.weight.dtype == mx.uint32
        answers = target.generate_branches("a", 2, 2, 0.0)
        assert len(answers) == 2
        assert target.last_branch_usage["prompt_tokens"] == 2
        assert target.last_branch_usage["completion_tokens"] >= 2
    assert owner.owned_process_ids() and owner.owned_process_ids() != pid
    assert owner.generate_branches("ab", 1) == ["AB"]


def test_cancel_and_explicit_unload_distinguish_lifetime(packed_sidecar):
    owner = packed_sidecar
    with sidecar_depth_scope(owner, 3) as target:
        target.cancel_current_request()
        assert target.generate_branches("a", 1, 2, 0.0) == []
    assert owner.is_loaded and owner.owned_process_ids()
    with sidecar_depth_scope(owner, 3) as target:
        target.unload_model()
    assert not owner.is_loaded and not owner.owned_process_ids()


def test_mlx_rejects_source_token_mismatch_and_restores_sidecar(packed_sidecar):
    owner = packed_sidecar
    with pytest.raises(ValueError, match="disagree"):
        with sidecar_depth_scope(owner, 3) as target:
            target.api_prompt_count("ab")  # WordLevel has one unknown token. The sidecar fixture supplies two IDs.
    assert owner.is_loaded and owner.generate_branches("ab", 1) == ["AB"]


def test_strata_resolves_only_prepared_shard_and_ple_in_owned_session(tmp_path):
    from core.strata_runtime import RELEASE, StrataRuntime, _write_json
    manager = StrataRuntime.__new__(StrataRuntime)
    manager.root = tmp_path
    manager.session = tmp_path / "sessions" / "owned"
    manager._data_dir = tmp_path / "models"
    manager.model_key = "q2_0"
    manager._result = {"model_id": "selected"}
    manager._data_dir.mkdir()
    first, ple = [manager._data_dir / f"test-{i:05d}-of-00002.gguf" for i in (1, 2)]
    first.write_bytes(b"main")
    ple.write_bytes(b"table")
    config = manager.session / "profile.json"
    _write_json(config, {"model_name": "selected", "args": ["--native", str(first), "--ple-gguf", str(ple)]})
    _write_json(tmp_path / "prepared/q2_0.json", {
        "release": RELEASE, "model_key": "q2_0", "model_id": "selected", "config": str(config)})
    selection = {"strata_files": [{"path": first.name, "bytes": 4}, {"path": ple.name, "bytes": 5}]}
    assert manager.prepared_gguf(selection, "selected") == first
    ple.write_bytes(b"no")
    with pytest.raises(UnsupportedRecurrenceError, match="PLE shard"):
        manager.prepared_gguf(selection, "selected")
    ple.write_bytes(b"table")
    other = tmp_path / "unrelated.gguf"
    other.write_bytes(b"other")
    _write_json(config, {"model_name": "selected", "args": ["--native", str(first), "--ple-gguf", str(other)]})
    with pytest.raises(UnsupportedRecurrenceError, match="PLE shard"):
        manager.prepared_gguf(selection, "selected")


def test_strata_captures_live_template_sampler_and_rope(tmp_path):
    from core.strata_runtime import RELEASE, StrataRuntime, _write_json
    from pathlib import Path
    manager = StrataRuntime.__new__(StrataRuntime)
    manager.root = tmp_path
    manager.session = tmp_path / "session"
    manager.model_key = "gyro"
    manager._result = {"model_id": "selected"}
    config = manager.session / "profile.json"
    _write_json(config, {"model_name": "selected", "args": ["--rope-scaling", "yarn", "--rope-scale", "2.5"]})
    _write_json(tmp_path / "prepared/gyro.json", {
        "release": RELEASE, "model_key": "gyro", "model_id": "selected", "config": str(config)})
    settings = {"n_predict": -1, "seed": 23, "top_k": 20, "repeat_penalty": 1.15}
    props = {"model_alias": "selected", "chat_template": "{{ messages[0].content }}",
             "default_generation_settings": {"params": settings}}
    manager._http_json = Mock(return_value=props)
    profile = manager.recurrent_source_profile("selected", tmp_path)
    manager._http_json.assert_called_once_with("/props")
    assert Path(profile["chat_template_file"]).read_text() == props["chat_template"]
    assert profile["sampling"] == {"min_p": 0, "repeat_penalty": 1.15, "presence_penalty": 0,
                                   "frequency_penalty": 0, "top_k": 20, "repeat_last_n": 64, "seed": 23}
    assert profile["rope"] == {"scaling": "yarn", "scale": 2.5}
    props["model_alias"] = "another"
    with pytest.raises(UnsupportedRecurrenceError, match="active model"):
        manager.recurrent_source_profile("selected", tmp_path)


@pytest.mark.skipif(os.environ.get("GITHUB_ACTIONS") == "true" or not os.environ.get("SMARTAI_TEST_STRATA_GGUF"),
                    reason="Runs locally with a small native Qwen4Exp fixture.")
def test_strata_real_recurrent_worker_through_sidecar_scope(tmp_path):
    from config.strata_models import make_local_strata_selection
    from core.engines.strata_engine import StrataReasoningBackend
    from core.strata_runtime import RELEASE, StrataRuntime, _write_json

    path = os.environ["SMARTAI_TEST_STRATA_GGUF"]
    selection = make_local_strata_selection(path, metadata={"architecture": "qwen4exp"})
    owner = StrataReasoningBackend(path, selection)
    owner._loaded_context = owner.context_budget_tokens = 128
    owner.source_identity = {"id": selection["strata_source_id"]}
    owner.model_id, owner.is_loaded = "fixture", True
    manager = StrataRuntime.__new__(StrataRuntime)
    owner._manager = manager
    manager.root, manager.model_key = tmp_path, owner.model_key
    manager.session, manager._result = tmp_path / "session", {"model_id": "fixture"}
    config = manager.session / "profile.json"
    _write_json(config, {"model_name": "fixture", "args": ["--native", path]})
    _write_json(tmp_path / "prepared" / (manager.model_key + ".json"), {
        "release": RELEASE, "model_key": manager.model_key, "model_id": "fixture", "config": str(config)})
    template = "{% for m in messages %}{{ m.role }}_{{ m.content }} {% endfor %}assistant_"
    manager._http_json = Mock(return_value={"model_alias": "fixture", "chat_template": template,
                               "default_generation_settings": {"params": {"top_k": 20, "seed": 5}}})
    owner.unload_model = Mock(side_effect=lambda: setattr(owner, "is_loaded", False))
    owner.load_model = Mock(return_value=True)
    with sidecar_depth_scope(owner, 3) as target:
        assert target.owned_process_ids() and target.recurrent_source_runtime == "strata"
        assert not owner.is_loaded and target.receipt["passes"] == 3
        rendered = target.prepare_chat_prompt([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}])
        assert rendered == "system_s user_u assistant_"
        assert "stop" not in target._completion_payload(rendered, 2, 0, .9)
        assert len(target.generate_branches(rendered, 1, 2, 0.0)) == 1
        assert target.last_generation["usage"]["completion_tokens"] > 0
    owner.unload_model.assert_called_once()
    owner.load_model.assert_called_once()
