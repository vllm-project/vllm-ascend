# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for Mooncake pull layout selection, without the NPU runtime."""

import ast
import math
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheGroup,
    MambaSpec,
    MLAAttentionSpec,
)

from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec

SOURCE = Path(__file__).resolve().parents[6] / "vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake"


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
        cdiv=lambda a, b: -(-a // b),
        CircularBufferManager=CircularBufferManager,
        FullAttentionManager=FullAttentionManager,
        MambaManager=MambaManager,
        SlidingWindowManager=SlidingWindowManager,
        AttentionSpec=AttentionSpec,
        MambaSpec=MambaSpec,
        MLAAttentionSpec=MLAAttentionSpec,
        AscendSFAIndexerCacheSpec=AscendSFAIndexerCacheSpec,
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
    worker = cls()
    worker.tp_size = 4
    worker.tp_rank = 0
    worker.pcp_size = 1
    worker.pcp_rank = 0
    worker.dcp_size = 2
    worker.dcp_rank = 0
    worker.group_indices = [0]
    worker.spec_index_to_group_index = {0: 0}
    worker.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=16))
    return worker


@pytest.mark.parametrize("spec_type", [AttentionSpec, MLAAttentionSpec])
@pytest.mark.parametrize("heads", [1, 4])
@pytest.mark.parametrize("local_sharded", [False, True])
@pytest.mark.parametrize("remote_sharded", [False, True])
def test_layout_uses_independent_endpoint_flags(worker, spec_type, heads, local_sharded, remote_sharded):
    spec = spec_type(block_size=16, num_kv_heads=heads, head_size=4, dtype=torch.float16, dcp_sharded=local_sharded)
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
    spec = AttentionSpec(
        block_size=16,
        num_kv_heads=local_heads,
        head_size=4,
        dtype=torch.float16,
        dcp_sharded=local_sharded,
    )
    worker.kv_cache_config = SimpleNamespace(
        kv_cache_groups=[
            KVCacheGroup(
                kv_cache_specs={"layer": spec},
                manager_config=FullAttentionManager.config(),
                block_size=16,
                dcp_sharded=local_sharded,
            )
        ]
    )
    worker.block_shapes = [[(local_heads, 16, 4)]]
    remote = SimpleNamespace(layer_dcp_sizes=[2 if remote_sharded else 1], block_shapes=[[(remote_heads, 16, 4)]])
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


@pytest.mark.parametrize("sharded,expected", [(False, [0, 1, 2, 3]), (True, [0, 1])])
def test_scheduler_prompt_blocks_follow_layout(sharded, expected):
    cls = load_class("base_scheduler.py", "MooncakeBaseConnectorScheduler", {"_get_transfer_block_ids"})
    scheduler = cls()
    scheduler.dcp_size = 2
    spec = AttentionSpec(block_size=16, num_kv_heads=1, head_size=4, dtype=torch.float16, dcp_sharded=sharded)
    scheduler.kv_cache_groups = [
        KVCacheGroup(
            kv_cache_specs={"layer": spec},
            manager_config=FullAttentionManager.config(),
            block_size=16,
            dcp_sharded=sharded,
        )
    ]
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
    spec = AscendSFAIndexerCacheSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=4,
        dtype=torch.float16,
        dcp_sharded=True,
        sfa_dcp_replicated_indexer_size=local_replicas,
    )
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
