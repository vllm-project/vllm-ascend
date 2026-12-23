# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for Mooncake transfer layout selection, without the NPU runtime."""

import ast
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

SOURCE = Path(__file__).resolve().parents[6] / "vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake"


class FullAttentionSpec(SimpleNamespace):
    pass


class MLAAttentionSpec(FullAttentionSpec):
    pass


class SlidingWindowSpec(SimpleNamespace):
    pass


class SlidingWindowMLASpec(SlidingWindowSpec):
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
    scope = dict(globals(), is_circular_kv_cache_spec=lambda spec: False)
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
    worker.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=16))
    return worker


@pytest.mark.parametrize("spec_type", [FullAttentionSpec, MLAAttentionSpec, SlidingWindowSpec, SlidingWindowMLASpec])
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
    spec = FullAttentionSpec(dcp_sharded=local_sharded)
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
    scheduler.group_unique_specs = [[FullAttentionSpec(dcp_sharded=sharded)]]
    scheduler.group_block_size = [16]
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


@pytest.mark.parametrize("depth", [1, 3])
def test_mamba_asymmetric_prefill_and_decode_blocks(worker, depth):
    # Both engines configure MTP, but only D reserves verification scratch.
    scheduler = load_class("base_scheduler.py", "MooncakeBaseConnectorScheduler", {"_get_transfer_block_ids"})
    producer, consumer = scheduler(), scheduler()
    p_spec = MambaSpec(num_speculative_blocks=0)
    d_spec = MambaSpec(num_speculative_blocks=depth)
    for endpoint, spec in ((producer, p_spec), (consumer, d_spec)):
        endpoint.num_speculative_tokens = depth
        endpoint.group_unique_specs = [[spec]]
        endpoint.group_block_size = [16]

    p_blocks = [17, 91]
    d_blocks = [19, 87, *[16, 37, 29][:depth]]
    p_table = producer._get_transfer_block_ids((p_blocks,), 32)
    d_table = consumer._get_transfer_block_ids((d_blocks,), 32)
    assert p_table == ([17, 91],)
    assert d_table == ([19, 87],)

    # Pull receives the trimmed P table but indexes the full D allocation.
    worker.num_speculative_tokens = depth
    pairs = worker._compute_group_block_ids(
        "req",
        [[0]],
        1,
        0,
        16,
        16,
        d_blocks,
        d_blocks,
        p_table[0],
        32,
        32,
        0,
        1,
        1,
        d_spec,
        0,
        16,
        local_dcp_size=1,
    )
    assert pairs == [(0, [87], [91])]

    # Push receives two trimmed tables. Exercise the actual WRITE request builder.
    push = load_class(
        "push_worker.py",
        "MooncakePushConnectorWorker",
        {"_build_layer_transfer_request"},
        {
            "np": np,
            "LayerTransferRequest": load_class("push_worker.py", "LayerTransferRequest", set(), {"field": field}),
        },
    )()
    push._layer_indices = push.layer_name_to_spec_index = {"gdn": 0}
    push.kv_cache_specs = [p_spec]
    push.transfer_metadata = SimpleNamespace(group_indices=[0])
    pp = SimpleNamespace(layer_name_to_index={"gdn": 0}, group_indices=[0])
    state = SimpleNamespace(
        metadata=SimpleNamespace(local_block_ids=p_table, num_prompt_tokens=32),
        available_layers={"gdn": (32, None)},
    )
    destination = SimpleNamespace(
        transfer_params=dict(num_computed_tokens=0, num_external_tokens=32, consumer_rank=(0, 0, 0), block_ids=d_table),
        sent_tokens={},
    )
    request, _ = push._build_layer_transfer_request(
        "req", state, destination, "gdn", SimpleNamespace(metadata_by_pp_rank=[pp])
    )
    assert request.local_block_ids.tolist() == [91]
    assert request.remote_block_ids.tolist() == [87]
