# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from safetensors.torch import save_file
from vllm.config import CUDAGraphMode, DeviceConfig, MultiModalConfig, VllmConfig, set_current_vllm_config
from vllm.config.engram import EngramConfig
from vllm.distributed import parallel_state
from vllm.model_executor.model_loader import default_loader, weight_utils
from vllm.models.hy_v4.common import vl_model as upstream_vl
from vllm.models.hy_v4_flash.configs import HYV4FlashConfig

from vllm_ascend import ascend_config
from vllm_ascend import engram_node_shared as shared
from vllm_ascend.ascend_config import SharedEngramConfig
from vllm_ascend.models.hy_v4_flash import engram, native_model
from vllm_ascend.models.hy_v4_flash.vl_model import HYV4FlashVLForConditionalGeneration
from vllm_ascend.patch.worker import patch_external_weight_filter  # noqa: F401

LAYOUT = dict(
    engram_layer_ids=[1],
    engram_n_embed_per_ngram=4,
    engram_n_head_per_ngram=2,
    engram_layer_head_vocab_sizes={"1": [[3, 5], [7, 11]]},
)
BASE = "model.layers.0.engram_layer."
EMBEDDING = BASE + "multi_head_embedding.embedding."
LOOKUP = BASE + "lookup_table"


def save_checkpoint(root, weights, text):
    (root / "config.json").write_text(json.dumps({"text_config": text}))
    shard = "mixed.safetensors"
    save_file(weights, root / shard)
    index = {"weight_map": {name: shard for name in weights}}
    (root / "model.safetensors.index.json").write_text(json.dumps(index))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn, torch.int8])
def test_head_aligned_shards_cover_weights_and_scales(tmp_path, dtype):
    prefix = "language_model.model." + EMBEDDING
    weights = {prefix + "weight": torch.arange(52).view(26, 2).to(dtype)}
    if dtype == torch.float8_e4m3fn:
        weights[prefix + "weight_scale_inv"] = torch.arange(26).bfloat16()
    elif dtype == torch.int8:
        weights[prefix + "scale"] = torch.arange(26).float().view(26, 1)
    save_checkpoint(tmp_path, weights, LAYOUT)
    layout = shared.checkpoint_layout(tmp_path, 2)
    assert layout["fingerprint"] != shared.checkpoint_layout(tmp_path)["fingerprint"]
    assert layout["allocation_bytes"] == sum(t.nbytes for t in weights.values())
    # The nearest complete head ends at row 15, not at the midpoint (13).
    for rank, (first, end) in enumerate(((0, 15), (15, 26))):
        parts = layout["tables"][f"{EMBEDDING[:-1]}:tp{rank}"]
        assert {p["name"] for p in parts.values()} == set(weights)
        for part in parts.values():
            with open(part["shard"], "rb") as f:
                f.seek(part["offset"])
                assert f.read(part["size"]) == weights[part["name"]][first:end].view(torch.uint8).numpy().tobytes()


@pytest.mark.parametrize(
    "dtype, scale, message",
    [
        (torch.float8_e4m3fn, {}, "weight_scale_inv"),
        (torch.float8_e4m3fn, {"weight_scale_inv": torch.ones(26)}, "FP8 Engram row scale"),
        (torch.bfloat16, {"weight_scale_inv": torch.ones(26).bfloat16()}, "Unexpected BF16"),
        (torch.int8, {"scale": torch.ones(26, 3)}, "INT8 Engram group"),
    ],
)
def test_invalid_scales_fail_before_owner_allocation(tmp_path, dtype, scale, message):
    tensors = {"weight": torch.ones(26, 2).to(dtype), **scale}
    save_checkpoint(tmp_path, {EMBEDDING + k: v for k, v in tensors.items()}, LAYOUT)
    with pytest.raises(ValueError, match=message):
        shared.NodeTableOwner("/unused", "test", tmp_path, 2)


@pytest.fixture
def tiny_model(tmp_path, monkeypatch):
    text = HYV4FlashConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=16,
        bos_token_id=0,
        eos_token_id=1,
        pad_token_id=0,
        num_hidden_layers=1,
        mlp_layer_types=["dense"],
        engram_pad_id=0,
        **LAYOUT,
    )
    monkeypatch.setattr(engram, "HAS_TRITON", False)
    group = SimpleNamespace(world_size=1, rank_in_group=0, is_first_rank=True, is_last_rank=True)
    monkeypatch.setattr(parallel_state, "_TP", group)
    monkeypatch.setattr(parallel_state, "_PP", group)
    ascend = ascend_config.AscendConfig(sparse_kv_offload_config=ascend_config.SparseKVOffloadConfig())
    monkeypatch.setattr(ascend_config, "_ASCEND_CONFIG", ascend)
    monkeypatch.setattr(
        native_model.AscendHYV4FlashDecoderLayer,
        "attention_cls",
        Mock(return_value=SimpleNamespace(layer_name="attention", use_cann_prefill=False)),
    )
    vc = VllmConfig(device_config=DeviceConfig("cpu"))
    vc.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
    vc.engram_config = EngramConfig(cpu_offload=True, dp_shared_memory=False)
    vc.cache_config.cache_dtype = "fp8"
    vc.model_config = SimpleNamespace(
        hf_config=text,
        hf_text_config=text,
        dtype=torch.bfloat16,
        quantization=None,
        enforce_eager=True,
        model=str(tmp_path),
        revision=None,
        head_dtype=None,
        is_moe=False,
        multimodal_config=None,
    )
    with set_current_vllm_config(vc):
        yield vc, ascend


def mock_owner(ascend, tmp_path, monkeypatch, tp=1, fail_scale=False):
    # Model a local descriptor transfer in memory. Keep the real lazy loader,
    # checkpoint audit, TP layout, lookup and close paths.
    layout = shared.checkpoint_layout(tmp_path, tp)
    monkeypatch.setattr(
        shared, "_read_ready", lambda endpoint: dict(generation="example", fingerprint=layout["fingerprint"])
    )
    ascend.shared_engram = SharedEngramConfig(backend="a5", endpoints=["/run/owner.sock"])
    events = []

    class Lease:
        def __init__(self, key, **kwargs):
            parts = layout["tables"][key]
            self.metadata = dict(parts=parts, inodes=[1])
            self.fds = []
            for part in parts.values():
                with open(part["shard"], "rb") as f:
                    f.seek(part["offset"])
                    self.fds.append(bytearray(f.read(part["size"])))

        def release(self):
            events.append("release")

    class Mapping:
        def __init__(self, fd, shape, dtype, device):
            assert device is None
            if fail_scale and len(shape) == 1:
                raise RuntimeError("Injected scale mapping failure")
            self.tensor = torch.frombuffer(fd, dtype=dtype).reshape(shape)
            self.ptrs = None

        def close(self):
            events.append("unmap")

    monkeypatch.setattr(engram, "NodeTableLease", Lease)
    monkeypatch.setattr(engram, "NodeUvaBuffer", Mapping)
    return events


def wrap_vl(vc, text_model, monkeypatch):
    mm_config = MultiModalConfig(limit_per_prompt={"image": 0, "video": 0})
    vc.model_config.multimodal_config = mm_config
    vc.model_config.get_multimodal_config = lambda: mm_config
    vc.model_config.hf_config = SimpleNamespace(
        text_config=vc.model_config.hf_text_config,
        vision_config=SimpleNamespace(num_attention_heads=1),
        image_token_id=61,
        video_token_id=62,
    )
    monkeypatch.setattr(upstream_vl, "init_vllm_registered_model", lambda **kw: text_model)
    return HYV4FlashVLForConditionalGeneration(vllm_config=vc)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn, torch.int8])
def test_mixed_checkpoint_reuses_only_attached_tensors(tiny_model, tmp_path, monkeypatch, dtype):
    vc, ascend = tiny_model
    cold = native_model.AscendHYV4FlashForCausalLM(vllm_config=vc)
    weights = {name: torch.ones_like(p) for name, p in cold.named_parameters()}
    weights[LOOKUP] = torch.arange(63, -1, -1)
    tables = {EMBEDDING + "weight": torch.arange(52).reshape(26, 2).to(dtype)}
    if dtype == torch.float8_e4m3fn:
        tables[EMBEDDING + "weight_scale_inv"] = torch.arange(1, 27).bfloat16()
    elif dtype == torch.int8:
        tables[EMBEDDING + "scale"] = torch.arange(1, 27).float().view(26, 1)
    weights.update(tables)
    save_checkpoint(tmp_path, weights, LAYOUT)
    loader = default_loader.DefaultModelLoader(vc.load_config)
    # With no owner, the loader must not open every shard for an extra filter pass.
    with patch.object(weight_utils, "safe_open", wraps=weight_utils.safe_open) as opened:
        loader.load_weights(cold, vc.model_config)
        opened.assert_called_once()

    wrapped = dtype == torch.bfloat16
    raw_prefix = "language_model.model." if wrapped else ""
    if wrapped:
        save_checkpoint(tmp_path, {raw_prefix + k: v for k, v in weights.items()}, LAYOUT)
        # An unrelated conversion may leave a second index in the directory.
        # The lazy loader selects only shards listed in the standard index.
        name = raw_prefix + EMBEDDING + "weight"
        save_file({name: torch.zeros(26, 2).bfloat16()}, tmp_path / "other.safetensors")
        (tmp_path / "quant_model_weights.safetensors.index.json").write_text(
            json.dumps({"weight_map": {name: "other.safetensors"}})
        )
    events = mock_owner(ascend, tmp_path, monkeypatch)
    real_open = weight_utils.safe_open
    read: list[str] = []

    @contextmanager
    def tracked_open(*a, **kw):
        with real_open(*a, **kw) as handle:
            wrapper = Mock(wraps=handle, spec=handle)
            yield wrapper
            read.extend(call.args[0] for call in wrapper.get_tensor.call_args_list)

    monkeypatch.setattr(weight_utils, "safe_open", tracked_open)
    reused = native_model.AscendHYV4FlashForCausalLM(vllm_config=vc)
    target = wrap_vl(vc, reused, monkeypatch) if wrapped else reused
    loader.load_weights(target, vc.model_config)
    assert set(read) == {raw_prefix + k for k in weights.keys() - tables.keys()}
    hashes = torch.tensor([[0, 3, 8, 15], [2, 7, 14, 25]])
    embedding = reused.model.layers[0].engram_layer.multi_head_embedding
    expected = cold.model.layers[0].engram_layer.multi_head_embedding(hashes)
    torch.testing.assert_close(embedding(hashes), expected, rtol=0, atol=0)
    torch.testing.assert_close(reused.model.engram_hash.multipliers, cold.model.engram_hash.multipliers)
    with pytest.raises(ValueError, match="Cannot overwrite"):
        embedding.load_weight("weight", weights[EMBEDDING + "weight"])
    with pytest.raises(ValueError, match="lookup_table"):
        reused.load_weights((k, v) for k, v in weights.items() if k not in tables and k != LOOKUP)
    embedding.close_host_offload()
    assert events == ["unmap"] * len(tables) + ["release"]


def test_duplicate_embedding_in_indexed_shards_still_fails(tiny_model, tmp_path, monkeypatch):
    vc, ascend = tiny_model
    name = EMBEDDING + "weight"
    weight = torch.ones(26, 2).bfloat16()
    save_checkpoint(tmp_path, {name: weight}, LAYOUT)
    save_file({name: weight, LOOKUP: torch.arange(64)}, tmp_path / "other.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {name: "mixed.safetensors", LOOKUP: "other.safetensors"}})
    )
    loader = default_loader.DefaultModelLoader(vc.load_config)
    for reuse in (False, True):
        if reuse:
            mock_owner(ascend, tmp_path, monkeypatch)
        target = native_model.AscendHYV4FlashForCausalLM(vllm_config=vc)
        with pytest.raises(ValueError, match="Duplicate Flash checkpoint weight"):
            loader.load_weights(target, vc.model_config)
        target.model.layers[0].engram_layer.multi_head_embedding.close_host_offload()


@pytest.mark.parametrize(
    ("failure", "message", "cleanup"),
    [
        ("scale", "scale mapping", ["unmap", "release"]),
        ("other_generation", "same generation", ["unmap", "unmap", "release"]),
        ("wrong_rank", "TP slice", []),
    ],
)
def test_partial_attachment_releases_before_retry(failure, message, cleanup, tiny_model, tmp_path, monkeypatch):
    vc, ascend = tiny_model
    group = SimpleNamespace(rank_in_group=0, world_size=2, cpu_group=object())
    vc.parallel_config.tensor_parallel_size = 2
    monkeypatch.setattr(parallel_state, "_TP", group)
    monkeypatch.setattr(engram, "in_the_same_node_as", lambda group: [True, True])
    tables = {
        EMBEDDING + "weight": torch.ones(26, 2).to(torch.float8_e4m3fn),
        EMBEDDING + "weight_scale_inv": torch.ones(26).bfloat16(),
    }
    save_checkpoint(tmp_path, tables, LAYOUT)

    def agree(peers, value, group):
        peers[:] = [value, value]

    monkeypatch.setattr(engram.dist, "all_gather_object", agree)
    with monkeypatch.context() as failing:
        events = mock_owner(ascend, tmp_path, failing, tp=2, fail_scale=failure == "scale")
        if failure == "other_generation":

            def stale(peers, value, group):
                peers[:] = [value, ("stale", value[1])]

            failing.setattr(engram.dist, "all_gather_object", stale)
        if failure == "wrong_rank":
            failing.setattr(engram, "get_tensor_model_parallel_rank", lambda: 1)
        with pytest.raises((ValueError, RuntimeError), match=message):
            native_model.AscendHYV4FlashForCausalLM(vllm_config=vc)
        assert events == cleanup
    events = mock_owner(ascend, tmp_path, monkeypatch, tp=2)
    retry = native_model.AscendHYV4FlashForCausalLM(vllm_config=vc)
    embedding = retry.model.layers[0].engram_layer.multi_head_embedding
    torch.testing.assert_close(embedding(torch.tensor([[1, 4, 8, 15]])), torch.ones(1, 3, 2))
    embedding.close_host_offload()
    assert events == ["unmap", "unmap", "release"]
