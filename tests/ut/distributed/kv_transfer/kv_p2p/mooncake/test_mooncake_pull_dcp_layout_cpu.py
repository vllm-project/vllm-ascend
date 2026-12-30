# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for Mooncake layout selection, without the NPU runtime."""

import ast
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

SOURCE = Path(__file__).resolve().parents[6] / "vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake"


class FullAttentionManager:
    pass


class CircularBufferManager:
    pass


class SlidingWindowManager:
    class Params:
        pass


class MambaManager:
    class Params:
        pass


def full_group(sharded):
    return SimpleNamespace(
        manager_cls=FullAttentionManager,
        manager_config=SimpleNamespace(params=None),
        block_size=16,
        dcp_sharded=sharded,
    )


class AttentionSpec(SimpleNamespace):
    pass


class MLAAttentionSpec(AttentionSpec):
    pass


class AscendSlidingWindowMLASpec(AttentionSpec):
    pass


class AscendSFAIndexerCacheSpec(MLAAttentionSpec):
    indexer_cp_size = 1
    sfa_dcp_replicated_indexer_size = 1


class MambaSpec(SimpleNamespace):
    pass


def load_class(filename, name, methods, dependencies=None):
    tree = ast.parse((SOURCE / filename).read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name)
    cls.bases = []
    cls.body = [node for node in cls.body if not isinstance(node, ast.FunctionDef) or node.name in methods]
    scope = dict(
        globals(),
        math=math,
        prod=math.prod,
        dataclass=dataclass,
        field=field,
        is_circular_kv_cache_spec=lambda spec: False,
        cdiv=lambda a, b: -(-a // b),
    )
    scope.update(dependencies or {})
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), cls], type_ignores=[]
    )
    exec(compile(ast.fix_missing_locations(module), str(SOURCE / filename), "exec"), scope)
    return scope[name]


def load_helper(filename, name):
    path = SOURCE / filename
    tree = ast.parse(path.read_text())
    node = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
    scope = dict(globals())
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
    return scope[node.name]


def test_handshake_merge_preserves_layout_by_layer_and_rejects_rank_mismatch():
    metadata_types = {
        name: load_class(
            "metadata.py",
            name,
            {"__post_init__"},
            {"_validate_layer_dcp_sizes": load_helper("metadata.py", "_validate_layer_dcp_sizes")},
        )
        for name in (
            "MooncakeTransferMetadata",
            "MooncakePPTransferMetadata",
            "MooncakePCPTransferMetadata",
            "MooncakeTPTransferMetadata",
        )
    }
    cls = load_class("base_scheduler.py", "MooncakeMetadataThread", {"_merge_metadata_by_pp_rank"}, metadata_types)
    scheduler = cls()
    scheduler.engine_id = "p"
    scheduler.pp_size = scheduler.pcp_size = 1
    scheduler.tp_size = 2
    scheduler.use_kv_pp = False
    first = metadata_types["MooncakeTransferMetadata"](
        engine_id="p",
        te_rpc_port=1,
        block_size=16,
        num_blocks=4,
        layer_names=["z", "a"],
        layer_dcp_sizes=[1, 2],
        layer_block_sizes=[16, 16],
        group_indices=[0, 1],
        kv_caches_base_addr=[[1000], [2000]],
        block_strides=[[128], [128]],
        block_lens=[[128], [128]],
        block_shapes=[[(1, 16, 4)], [(1, 16, 4)]],
        block_size_scales=[[1], [1]],
        cp_kv_cache_interleave_size=16,
        indexer_replication_sizes=[0, 0],
        dcp_sharded=[False, True],
    )
    merged = scheduler._merge_metadata_by_pp_rank({0: first, 1: first})[0]
    assert merged.layer_names == ["a", "z"]
    assert merged.dcp_sharded == [True, False]
    assert merged.layer_dcp_sizes == [2, 1]
    with pytest.raises(ValueError, match="mismatch in.*dcp_sharded"):
        scheduler._merge_metadata_by_pp_rank({0: first, 1: replace(first, dcp_sharded=[True, True])})


@pytest.fixture
def worker():
    def single_pcp_dcp_rank(worker_rank, pcp_size, dcp_size):
        assert pcp_size == 1
        return worker_rank % dcp_size

    cls = load_class(
        "pull_worker.py",
        "MooncakePullRecvingThread",
        {
            "_get_attention_dcp_sizes",
            "_get_layer_remote_tp_rank_groups",
            "_is_circular_layer",
            "_infer_total_num_kv_heads",
            "_get_attention_remote_tp_rank_groups",
            "_get_head_interval",
            "_compute_group_block_ids",
            "_expand_block_ids",
            "_select_remote_tp_rank",
        },
        dependencies={
            "worker_rank_to_dcp_rank": single_pcp_dcp_rank,
            "get_spec_dcp_size": load_helper("utils.py", "get_spec_dcp_size"),
            "get_spec_dcp_rank": load_helper("utils.py", "get_spec_dcp_rank"),
        },
    )
    mixin = load_class("base_worker.py", "MooncakeTransferAddressMixin", {"_validate_nhd_tp"})
    cls._validate_nhd_tp = mixin._validate_nhd_tp
    worker = cls()
    worker.layer_names = ["attention"]
    worker.group_indices = [0]
    worker.kv_cache_config = SimpleNamespace(kv_cache_groups=[full_group(True)])
    worker.tp_size = 4
    worker.tp_rank = 0
    worker.pcp_size = 1
    worker.pcp_rank = 0
    worker.dcp_size = 2
    worker.dcp_rank = 0
    worker.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=16))
    return worker


@pytest.mark.parametrize("spec_type", [AttentionSpec, MLAAttentionSpec, AscendSlidingWindowMLASpec])
@pytest.mark.parametrize("heads", [1, 4])
@pytest.mark.parametrize("local_sharded", [False, True])
@pytest.mark.parametrize("remote_sharded", [False, True])
def test_layout_uses_independent_endpoint_flags(worker, spec_type, heads, local_sharded, remote_sharded):
    spec = spec_type(dcp_sharded=local_sharded)
    worker.block_shapes = [[(heads, 16, 4)]]
    remote = SimpleNamespace(layer_dcp_sizes=[4 if remote_sharded else 1], block_shapes=[[(heads, 16, 4)]])
    assert worker._get_attention_dcp_sizes(spec, 0, remote) == (
        2 if local_sharded else 1,
        4 if remote_sharded else 1,
    )


@pytest.mark.parametrize(
    "local_sharded,remote_sharded,local_heads,remote_heads,expected",
    [
        (False, False, 1, 1, [[0]]),
        (True, True, 2, 2, [[0, 1]]),
        (True, False, 2, 1, [[0], [1]]),
        (False, True, 1, 2, [[0, 1]]),
    ],
)
def test_routing_and_block_mapping_follow_layout(
    worker, local_sharded, remote_sharded, local_heads, remote_heads, expected
):
    spec = AttentionSpec(dcp_sharded=local_sharded)
    worker.block_shapes = [[(local_heads, 16, 4)]]
    remote = SimpleNamespace(layer_dcp_sizes=[2 if remote_sharded else 1], block_shapes=[[(remote_heads, 16, 4)]])
    remote.layer_names, remote.nhd_layers = ["attention"], ()
    groups = worker._get_layer_remote_tp_rank_groups(0, 0, spec, remote, 1, 4, 2)
    assert groups == expected
    local_size, remote_size = worker._get_attention_dcp_sizes(spec, 0, remote)
    result = worker._compute_group_block_ids(
        "request",
        groups,
        remote_size,
        0,
        16,
        16,
        [10, 11],
        [10, 11],
        [20, 21, 22, 23],
        65 if local_sharded else 33,
        64 if local_sharded else 32,
        0,
        1,
        1,
        spec,
        0,
        remote_interleave_size=16,
        local_dcp_size=local_size,
    )
    if local_sharded and not remote_sharded:
        assert result == [(0, [10, 11], [20, 22]), (1, [10, 11], [20, 22])]
    elif remote_sharded and not local_sharded:
        assert result == [(0, [10], [20]), (1, [11], [20])]
    else:
        assert result == [(0, [10, 11], [20, 21])]


def test_circular_policy_overrides_sharded_attention_layout(worker):
    spec = AttentionSpec(dcp_sharded=True)
    remote = SimpleNamespace(layer_dcp_sizes=[1], block_shapes=[[(1, 16, 4)]])
    worker.block_shapes = [[(1, 16, 4)]]
    worker.kv_cache_config.kv_cache_groups[0].manager_cls = CircularBufferManager
    assert worker._get_layer_remote_tp_rank_groups(0, 0, spec, remote, 1, 4, 1) == [[0, 1, 2, 3]]


@pytest.mark.parametrize("sharded,expected", [(False, [0, 1, 2, 3]), (True, [0, 1])])
def test_scheduler_prompt_blocks_follow_layout(sharded, expected):
    cls = load_class("base_scheduler.py", "MooncakeBaseConnectorScheduler", {"_get_transfer_block_ids"})
    scheduler = cls()
    scheduler.dcp_size = 2
    scheduler.kv_cache_groups = [full_group(sharded)]
    assert scheduler._get_transfer_block_ids(([0, 1, 2, 3, 4],), 64) == (expected,)


def test_handshake_rejects_missing_layer_flags():
    cls = load_class(
        "metadata.py",
        "MooncakeTransferMetadata",
        {"__post_init__"},
        {"_validate_layer_dcp_sizes": load_helper("metadata.py", "_validate_layer_dcp_sizes")},
    )
    with pytest.raises(ValueError, match="dcp_sharded"):
        cls(
            engine_id="p",
            te_rpc_port=1,
            block_size=16,
            num_blocks=4,
            layer_names=["layer"],
            layer_dcp_sizes=[1],
            layer_block_sizes=[16],
            group_indices=[0],
            kv_caches_base_addr=[[1000]],
            block_strides=[[128]],
            block_lens=[[128]],
            block_shapes=[[(1, 16, 4)]],
            block_size_scales=[[1]],
            cp_kv_cache_interleave_size=16,
            indexer_replication_sizes=[0],
            dcp_sharded=[],
        )


@pytest.mark.parametrize("local_replicas", [1, 2])
@pytest.mark.parametrize("remote_replicas", [1, 2])
@pytest.mark.parametrize("remote_scale", [1, 4])
def test_indexer_replication_uses_explicit_metadata(worker, local_replicas, remote_replicas, remote_scale):
    spec = AscendSFAIndexerCacheSpec(dcp_sharded=True, sfa_dcp_replicated_indexer_size=local_replicas)
    remote = SimpleNamespace(
        dcp_sharded=[True],
        layer_dcp_sizes=[1 if remote_replicas > 1 else 4],
        indexer_replication_sizes=[remote_replicas],
        block_size_scales=[[remote_scale]],
    )
    assert worker._get_attention_dcp_sizes(spec, 0, remote) == (
        1 if local_replicas > 1 else 2,
        1 if remote_replicas > 1 else 4,
    )


def test_layerwise_pp_empty_mamba_group_keeps_state_ids():
    cls = load_class(
        "../mooncake_layerwise_connector.py",
        "MooncakeLayerwiseConnectorWorker",
        {"_align_remote_block_ids", "_get_kernel_block_ids"},
    )
    worker = cls.__new__(cls)
    worker.kv_cache_config = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(manager_cls=FullAttentionManager, kv_cache_specs={"attn": AttentionSpec()}),
            SimpleNamespace(manager_cls=MambaManager, kv_cache_specs={}),
        ]
    )
    worker.num_kv_cache_groups = 2
    worker.kernel_block_size_scale = [2, 2]
    worker.pcp_size = worker.dcp_size = 1
    worker.block_size = [16, 16]
    req = SimpleNamespace(remote_block_size=[32, 32], remote_block_ids=[[3], [7]], remote_pcp_size=1, remote_dcp_size=1)
    worker._align_remote_block_ids(req)
    assert req.remote_block_ids == [[6, 7], [7]]
    assert worker._get_kernel_block_ids([[4], [8]]) == [[8, 9], [8]]


def test_layerwise_mamba_send_uses_selected_layer_in_group():
    cls = load_class(
        "../mooncake_layerwise_connector.py",
        "KVCacheSendingLayerThread",
        {"get_transfer_meta"},
        {"get_dtype_size": lambda dtype: dtype},
    )
    worker = cls.__new__(cls)
    worker.kv_cache_specs = [
        {
            "first": MambaSpec(shapes=((2, 3), (4,)), dtypes=(2, 2)),
            "second": MambaSpec(shapes=((1, 3), (8,)), dtypes=(2, 2)),
        }
    ]
    worker.mamba_cache_mode = "align"
    worker.num_speculative_tokens = 1
    worker.tp_size, worker.tp_rank = 2, 1
    hf = SimpleNamespace(
        linear_key_head_dim=1, linear_num_key_heads=2, linear_value_head_dim=1, linear_num_value_heads=2
    )
    worker.vllm_config = SimpleNamespace(model_config=SimpleNamespace(hf_text_config=hf))
    metadata = SimpleNamespace(block_stride=[128, 128], block_len=[6, 16], kv_caches_base_addr=[100, 200])
    worker.layer_metadata = {"second": metadata}
    req = SimpleNamespace(
        remote_layer_metadata={"second": metadata},
        remote_block_ids=[[5, 6, 7]],
        local_block_ids=[[1, 2, 3]],
        remote_tp_size=1,
    )
    # The second layer has one conv row and a 16-byte SSM shard. The last
    # block is speculative on both sides.
    assert worker.get_transfer_meta(None, "req", req, "second", 0) == (
        [356, 358, 360, 456],
        [870, 874, 878, 984],
        [2, 2, 2, 16],
    )
