# SPDX-License-Identifier: Apache-2.0
"""Engram backend selection and checkpoint loading through the V4.1 model."""

import json
import runpy
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from vllm_ascend.ascend_config import SharedEngramConfig
from vllm_ascend.models.host_offload import track_host_offload_owners

ROOT = Path(__file__).resolve().parents[3] / "vllm_ascend/models/deepseek_v41"


@pytest.mark.parametrize(
    "options,message",
    [
        ({"remote_reader": object(), "shared_pool_endpoint": ["owner:1"]}, "mutually exclusive"),
        ({"remote_reader": object(), "cpu_offload": True}, "dp_shared_memory"),
        ({"remote_reader": object(), "dp_shared_memory": True}, "cpu_offload"),
        (
            {
                "remote_reader": object(),
                "cpu_offload": True,
                "dp_shared_memory": True,
                "storage_dtype": torch.bfloat16,
            },
            "INT8 or FP8",
        ),
    ],
)
def test_embedding_rejects_invalid_backend_options(options, message):
    from vllm_ascend.models.deepseek_v41.engram.embedding import AscendParallelEngramEmbedding

    with pytest.raises(ValueError, match=message):
        AscendParallelEngramEmbedding(32, 256, (32,), 0, **options)


@pytest.fixture
def node_model_factory(tmp_path, monkeypatch):
    """Keep the V4.1 constructors and loaders real, with one CPU decoder slot."""
    from vllm.config import EngramConfig, LoadConfig
    from vllm.distributed import parallel_state
    from vllm.model_executor.layers import logits_processor, vocab_parallel_embedding
    from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41Config

    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.device.hardware_profile import get_hardware_profile
    from vllm_ascend.models.deepseek_v41 import deepgemm_lmhead, dspark, model
    from vllm_ascend.models.deepseek_v41.engram import edp_buffer, embedding
    from vllm_ascend.ops.fused_moe import moe_comm_method

    config = dict(
        vocab_size=4,
        hidden_size=32,
        index_topk=1,
        hc_mult=1,
        num_attention_heads=1,
        num_hidden_layers=1,
        n_routed_experts=0,
        rms_norm_eps=1e-5,
        engram_layer_ids=[0],
        engram_num_embeddings=[4],
        engram_head_dim=32,
        engram_max_ngram_size=2,
        engram_n_heads=1,
        engram_vocab_size=2,
        engram_compressed_vocab_size=4,
        engram_pad_token_id=0,
    )
    weights = {
        "layers.0.engram.embed.weight": torch.zeros(4, 32, dtype=torch.float8_e4m3fn),
        "layers.0.engram.embed.scale": torch.full((4, 1), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu),
        "head.weight": torch.ones(4, 32),
    }
    shard = tmp_path / "model.safetensors"
    save_file(weights, shard)
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(weights, shard.name)})
    )
    hf = DeepseekV41Config(text_config=config)
    model_config = SimpleNamespace(hf_config=hf, hf_text_config=hf, model=str(tmp_path), revision=None)
    vc = SimpleNamespace(
        model_config=model_config,
        quant_config=None,
        cache_config=None,
        speculative_config=None,
        additional_config={},
        attention_config=SimpleNamespace(backend=None),
        engram_config=EngramConfig(cpu_offload=True, dp_shared_memory=True),
        parallel_config=SimpleNamespace(use_sequence_parallel_moe=False, use_ubatching=True),
        load_config=LoadConfig(load_format="safetensors"),
        compilation_config=SimpleNamespace(max_cudagraph_capture_size=0),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=1),
    )
    shared = SharedEngramConfig(backend="a5", endpoints=["/run/owner.sock"], timeout_seconds=45)
    cfg = SimpleNamespace(shared_engram=shared, multistream_engram_overlap=False)
    layer = torch.nn.Module()
    layer.mlp = torch.nn.Identity()
    layer.engram = torch.nn.Module()
    layer.self_attn = SimpleNamespace(dsa_attn=SimpleNamespace(swa_cache_layer=None))
    for module in (model, dspark):
        monkeypatch.setattr(module, "get_ascend_config", lambda: cfg)
    for module in (model, dspark, embedding):
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: 1)
    for module in (model, vocab_parallel_embedding):
        monkeypatch.setattr(module, "ParallelLMHead", lambda v, h, **kw: torch.nn.Linear(h, v, bias=False))
    for module in (model, logits_processor):
        monkeypatch.setattr(module, "LogitsProcessor", lambda _: torch.nn.Identity())
    monkeypatch.setattr(deepgemm_lmhead, "configure_deepgemm_lmhead", lambda *a: None)
    monkeypatch.setattr(model, "RMSNorm", lambda *a, **kw: torch.nn.Identity())
    monkeypatch.setattr(model, "current_platform", SimpleNamespace(device_type="cpu"))
    monkeypatch.setattr(model, "get_pp_group", lambda: SimpleNamespace(is_first_rank=False, is_last_rank=True))
    monkeypatch.setattr(model, "make_layers", lambda *a, **k: (0, 1, torch.nn.ModuleList([layer])))
    monkeypatch.setattr(model, "make_pp_cache_transport", lambda *a: None)
    monkeypatch.setattr(model, "make_pp_empty_intermediate_tensors", lambda *a, **k: None)
    monkeypatch.setattr(model, "build_layer_plan", lambda _: SimpleNamespace(candidate_topk_blocks=1))
    monkeypatch.setattr(model, "create_engram_hash_state", lambda *a, **k: None)
    monkeypatch.setattr(moe_comm_method, "get_moe_comm_method", lambda _: None)
    monkeypatch.setattr(
        edp_buffer, "get_current_hardware_profile", lambda: pytest.fail("explicit pool must suppress DeepEP discovery")
    )
    monkeypatch.setattr(embedding, "get_tp_group", lambda: SimpleNamespace(cpu_group=None))
    monkeypatch.setattr(embedding, "in_the_same_node_as", lambda _: [True])
    monkeypatch.setattr(
        model,
        "resolve_node_table",
        lambda ep, fp, **kw: dict(endpoint=ep, generation="gen", fingerprint=fp, timeout=2, **kw),
    )
    lease = Mock(
        fds=[10, 11], metadata={"parts": {"codes": {"shape": [4, 32]}, "scales": {"shape": [4, 1]}}, "inodes": [4, 5]}
    )
    monkeypatch.setattr(embedding, "NodeTableLease", lambda *a, **kw: lease)
    monkeypatch.setattr(
        embedding, "NodeUvaBuffer", lambda fd, shape, dtype, device: Mock(tensor=torch.zeros(shape, dtype=dtype))
    )

    def build(pool=shared, local_sharing=False):
        cfg.shared_engram = pool
        profile = get_hardware_profile(AscendDeviceType[pool.backend.upper()] if pool else AscendDeviceType.A2)
        monkeypatch.setattr(model, "get_current_hardware_profile", lambda: profile)
        group = SimpleNamespace(cpu_group=None, world_size=2, rank_in_group=0) if local_sharing else None
        monkeypatch.setattr(parallel_state, "_ENGRAM_DP", group)
        with monkeypatch.context() as device:
            cpu = torch.device("cpu")
            device.setattr(torch, "device", lambda *a, **kw: cpu)
            return model.AscendDeepseekV41LLMForCausalLM(vllm_config=vc)

    return build, vc, lease


@pytest.fixture
def backend_model(node_model_factory, monkeypatch):
    from vllm_ascend.models.deepseek_v41.engram import common, embedding, shared_pool, shared_rdma

    build, _, _ = node_model_factory
    clients = {}
    for module, names in (
        (shared_rdma, ("RemoteReader", "ShardedRemoteReader")),
        (shared_pool, ("SharedPoolClient", "ShardedPoolClient")),
    ):
        for name in names:
            clients[name] = Mock(spec=getattr(module, name))
            monkeypatch.setattr(module, name, clients[name])
    clients["RemoteReader"].return_value.shard = {"index": 0, "count": 1}
    clients["SharedPoolClient"].return_value.manifest = {}
    for name in ("SharedPoolClient", "ShardedPoolClient"):
        clients[name].return_value.view.side_effect = lambda key, start, end, *, rows, width, dtype: Mock(
            tensor=torch.zeros(end - start, width, dtype=dtype)
        )
    monkeypatch.setattr(common, "warmup_shared_engram_aicpu", lambda: None)

    def buffer(shape, dtype, *args, **kwargs):
        return Mock(tensor=torch.zeros(shape, dtype=dtype))

    monkeypatch.setattr(embedding, "HostUvaBuffer", buffer)
    monkeypatch.setattr(embedding, "SharedUvaBuffer", buffer)

    def create(backend, owners, local_sharing):
        endpoints = [f"owner{i}:29500" for i in range(owners)]
        pool = SharedEngramConfig(backend=backend, endpoints=endpoints) if backend else None
        return build(pool, local_sharing)

    return create, clients


@pytest.mark.parametrize("backend,owners", [("a2", 1), ("a5", 2)])
def test_hixl_requires_local_sharing_before_connecting(backend_model, backend, owners):
    build, clients = backend_model
    with pytest.raises(ValueError, match="local DP sharing enabled"):
        build(backend, owners, False)
    assert not any(client.called for client in clients.values())


@pytest.mark.parametrize(
    "backend,owners,local_sharing,expected",
    [
        (None, 0, False, None),
        (None, 0, True, None),
        ("a2", 1, True, "RemoteReader"),
        ("a2", 2, True, "ShardedRemoteReader"),
        ("a3", 1, False, "SharedPoolClient"),
        ("a3", 1, True, "SharedPoolClient"),
        ("a3", 2, False, "ShardedPoolClient"),
        ("a3", 2, True, "ShardedPoolClient"),
        ("a5", 1, True, "RemoteReader"),
        ("a5", 2, True, "ShardedRemoteReader"),
    ],
)
def test_model_selects_and_loads_one_backend(backend_model, backend, owners, local_sharing, expected, tmp_path):
    build, clients = backend_model
    hixl = backend in ("a2", "a5")
    target = build(backend, owners, local_sharing)
    calls = {name: client.call_count for name, client in clients.items() if client.called}
    assert calls == ({expected: 1} if expected else {})
    table = target.model.layers[0].engram.embed_tokens
    reader = clients[expected].return_value if hixl else None
    assert target.model._engram_remote_reader is table._remote_reader is reader
    assert table._shared_pool_client is (clients[expected].return_value if backend == "a3" else None)
    assert target.is_unused_checkpoint_weight("model.layers.0.engram.embed.weight") == hixl
    assert not target.is_unused_checkpoint_weight("model.layers.2.engram.embed.weight")

    key = "layers.0.engram.embed.weight"
    if backend is None and not local_sharing:
        table.weight.fill_(1)
        table.load_checkpoint(str(tmp_path), key)
        assert not table.weight.count_nonzero()
    elif backend is not None:
        table.load_checkpoint(str(tmp_path / "missing"), key)
        if backend == "a3":
            with pytest.raises(ValueError, match="checkpoint key mismatch"):
                table.load_checkpoint(str(tmp_path), "layers.2.engram.embed.weight")
    target.close_shared_engram()


def test_partial_registration_keeps_lease_until_cleanup(node_model_factory, monkeypatch):
    from vllm_ascend.models.deepseek_v41.engram import embedding, npu, shared_pool

    build, _, lease = node_model_factory
    codes, scales = Mock(), Mock()
    error = npu.HostUvaBufferCleanupError(scales, ValueError("get device pointer"), RuntimeError("unregister"))
    monkeypatch.setattr(embedding, "NodeUvaBuffer", Mock(side_effect=[codes, error]))
    scales.close.side_effect = [RuntimeError("unregister"), None]
    monkeypatch.setattr(shared_pool, "_failed_startup_cleanups", [])
    with track_host_offload_owners() as owners, pytest.raises(npu.HostUvaBufferCleanupError):
        build()
    lease.release.assert_not_called()
    assert len(owners) == 1
    owners[0].close_host_offload()
    codes.close.assert_called_once_with()
    assert scales.close.call_count == 2
    assert not shared_pool._failed_startup_cleanups
    lease.release.assert_called_once_with()


def test_model_init_failure_releases_attached_table(node_model_factory, monkeypatch):
    from vllm_ascend.models.deepseek_v41 import model

    build, _, lease = node_model_factory
    monkeypatch.setattr(model, "ParallelLMHead", Mock(side_effect=RuntimeError("head failed")))
    with pytest.raises(RuntimeError, match="head failed"):
        build()
    lease.release.assert_called_once_with()


@pytest.fixture
def node_model(node_model_factory):
    build, vc, lease = node_model_factory
    with track_host_offload_owners() as owners:
        target = build()
    table = target.model.layers[0].engram.embed_tokens
    try:
        assert owners == [table]
        yield target, vc, table
    finally:
        table.close_host_offload()
        lease.release.assert_called_once_with()


def test_padded_node_table_is_a_read_only_view(node_model, monkeypatch):
    from vllm_ascend.models.deepseek_v41.engram import embedding

    target, _, table = node_model
    # Only the first two hash rows of the four-row checkpoint belong to the model.
    assert table.weight.shape == (2, 32) and table.weight.data_ptr() == table._codes_uva.tensor.data_ptr()
    assert (
        table.weight_scale_inv.shape == (2, 1)
        and table.weight_scale_inv.data_ptr() == table._scales_uva.tensor.data_ptr()
    )
    assert all(not hasattr(param, embedding.HOST_OFFLOAD_STORAGE_ATTR) for param in table.parameters())
    with pytest.raises(NotImplementedError, match="Node-shared Engram"):
        target.model.validate_weight_reload()
    monkeypatch.setattr(embedding, "weight_update_active", lambda: True)
    with pytest.raises(NotImplementedError, match="Node-shared Engram"):
        table.weight.weight_loader(table.weight, torch.ones(2, 32))
    assert not table.weight.view(torch.uint8).any()
    table.close_host_offload()
    with pytest.raises(RuntimeError, match="not attached"):
        target.load_weights(())


def test_node_shared_mixed_shard_loading(node_model, monkeypatch, tmp_path):
    from vllm.model_executor.model_loader import default_loader, weight_utils

    from vllm_ascend.models.deepseek_v41 import dspark

    target, vc, _ = node_model
    shard = tmp_path / "model.safetensors"

    # Scope the worker's backport to a private subclass for this test.
    class Loader(default_loader.DefaultModelLoader):
        pass

    monkeypatch.setattr(default_loader, "DefaultModelLoader", Loader)
    runpy.run_path(str(ROOT.parents[1] / "patch/worker/patch_external_weight_filter.py"))
    loader = Loader(vc.load_config)
    draft_layers = torch.nn.Module()
    draft_layers.vllm_config = vc
    draft_layers.layers = torch.nn.ModuleDict()
    draft_layers.num_dspark_layers = 1
    draft_layers.get_expert_mapping = lambda: []
    monkeypatch.setattr(dspark, "DeepseekV41DSparkModel", lambda **kw: draft_layers)
    # A draft may spell the same directory differently from the target.
    draft_config = SimpleNamespace(hf_text_config=vc.model_config.hf_text_config, model=f"{tmp_path}/.", revision=None)
    vc.speculative_config = SimpleNamespace(draft_model_config=draft_config, target_model_config=vc.model_config)
    draft = dspark.DSparkDeepseekV41ForCausalLM(vllm_config=vc)
    # Observe get_tensor itself. Skipping names later in load_weights still reads the host table.
    with safe_open(shard, framework="pt") as f, monkeypatch.context() as reads:
        handle = Mock(wraps=f, spec=f)
        reads.setattr(weight_utils, "safe_open", lambda *args, **kw: nullcontext(handle))
        for model, config in ((target, vc.model_config), (draft, draft_config)):
            loaded = model.load_weights(loader.get_all_weights(config, model))
            if model is target:
                assert loaded == {
                    "lm_head.weight",
                    "model.layers.0.engram.embed_tokens.weight",
                    "model.layers.0.engram.embed_tokens.weight_scale_inv",
                }
            else:
                assert loaded == {"lm_head.weight"}
            assert torch.all(model.lm_head.weight == 1)
        with pytest.raises(RuntimeError, match="Node-shared Engram"):
            target.load_weights(loader.get_all_weights(vc.model_config, target))
        assert handle.get_tensor.call_args_list == [call("head.weight"), call("head.weight")]
        for model in (target, draft):
            assert not model.is_unused_checkpoint_weight("other.layers.0.engram.embed.weight")
    # A separately packaged draft owns its own weights, even for identical key names.
    draft_dir = shard.parent / "draft"
    draft_dir.mkdir()
    (draft_dir / shard.name).write_bytes(shard.read_bytes())
    draft_config.model = str(draft_dir)
    separate = dspark.DSparkDeepseekV41ForCausalLM(vllm_config=vc)
    assert {name for name, _ in loader.get_all_weights(draft_config, separate)} == {
        "head.weight",
        "layers.0.engram.embed.weight",
        "layers.0.engram.embed.scale",
    }
