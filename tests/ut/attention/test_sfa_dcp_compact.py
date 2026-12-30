# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.attention.context_parallel.sfa_cp import (
    AscendSFADCPImpl,
    AscendSFADCPMetadata,
    AscendSFAPCPDCPMetadataBuilder,
    DCPGatherContext,
)
from vllm_ascend.attention.context_parallel.sfa_dcp_utils import (
    _index_select_kv_blocks,
    build_sfa_dcp_compact_kv_metadata,
)
from vllm_ascend.attention.indexer import (
    AscendSFAIndexerBackend,
    AscendSFAIndexerMetadata,
    _make_indexer_history_gather,
)
from vllm_ascend.device.device_op import BaseDeviceAdaptor


@pytest.mark.parametrize("interleave", [128, 768])
@pytest.mark.parametrize("world", [2, 8])
def test_sfa_pcp_dcp_compact_kv_respects_interleave(interleave, world):
    builder = AscendSFAPCPDCPMetadataBuilder.__new__(AscendSFAPCPDCPMetadataBuilder)
    builder.kernel_block_size = 128
    builder.cp_kv_cache_interleave_size = interleave
    builder.arange_buffer = torch.arange(12 * world, dtype=torch.int32)
    builder.dcp_size = world
    # Requests share a physical prefix page, but have different history and
    # stale tails. Each PCP receiver can have a different request-row order.
    global_table = torch.tensor(
        [list(range(18, 24)) + list(range(42, 48)) + [999], list(range(18, 24)) + list(range(60, 66)) + [998]],
        dtype=torch.int32,
    )
    local_table = global_table[[1, 0], :12]
    ids, table = builder._build_compact_kv_gather_metadata(
        local_table,
        global_dcp_block_table=global_table,
        global_dcp_num_blocks=torch.tensor([12, 12], dtype=torch.int32),
    )
    assert ids.tolist() == list(range(18, 24)) + list(range(42, 48)) + list(range(60, 66))
    for request in range(2):
        expected = []
        for global_block in range(12 * world):
            position = global_block * 128
            owner = (position // interleave) % world
            local_position = position // (world * interleave) * interleave + position % interleave
            block_id = local_table[request, local_position // 128].item()
            expected.append(owner * len(ids) + ids.tolist().index(block_id))
        assert table[request].tolist() == expected


@pytest.mark.parametrize("interleave", [1, 192])
def test_sfa_compact_history_rejects_interleave_inside_kernel_blocks(interleave):
    with pytest.raises(NotImplementedError, match="multiple of the kernel block size"):
        build_sfa_dcp_compact_kv_metadata(
            torch.tensor([[0, 1]], dtype=torch.int32),
            torch.arange(4, dtype=torch.int32),
            2,
            128,
            interleave,
        )


@pytest.mark.parametrize("world", [2, 8])
@pytest.mark.parametrize("interleave", [128, 768])
def test_pcp_dcp_history_view_preserves_causal_topk_and_attention(world, interleave):
    torch.manual_seed(41)
    block_size, local_blocks, width = 128, 12, 8
    length = local_blocks * block_size * world
    # Two requests share a prefix page. Payloads differ across KV owners;
    # the receiver's query rows are deliberately not in global request order.
    global_table = torch.tensor([list(range(12)), list(range(6)) + list(range(12, 18))], dtype=torch.int32)
    requests = [1, 0, 1]
    ids, table = build_sfa_dcp_compact_kv_metadata(
        global_table[requests],
        torch.arange(local_blocks * world, dtype=torch.int32),
        world,
        block_size,
        interleave,
        global_dcp_block_table=global_table,
        global_dcp_num_blocks=torch.tensor([12, 12], dtype=torch.int32),
    )
    keys = torch.randn(world, 18, block_size, 1, width).to(torch.float8_e4m3fn)
    scales = torch.rand(world, 18, block_size, 1, 1) + 0.25
    gathered_key = torch.cat([_index_select_kv_blocks(key, ids).view(torch.uint8) for key in keys]).view(keys.dtype)
    gathered_scale = torch.cat([scale.index_select(0, ids) for scale in scales])
    positions = [world * interleave + 17, 127, world * interleave + 20]
    for row, request in enumerate(requests):
        # Build the oracle by assigning each owner's contiguous local token
        # stream to its global positions, independently of compact addresses.
        dense = torch.empty(length, width)
        all_positions = torch.arange(length)
        for owner in range(world):
            mask = all_positions // interleave % world == owner
            local_key = _index_select_kv_blocks(keys[owner], global_table[request]).float().reshape(-1, width)
            local_scale = scales[owner].index_select(0, global_table[request]).reshape(-1, 1)
            dense[mask] = local_key * local_scale
        restored_key = _index_select_kv_blocks(gathered_key, table[row]).float().reshape(-1, width)
        restored_scale = gathered_scale.index_select(0, table[row]).reshape(-1, 1)
        restored = restored_key * restored_scale
        torch.testing.assert_close(restored, dense, rtol=0, atol=0)
        query = torch.randn(width)
        outputs = []
        selections = []
        for history in (dense, restored):
            scores = history @ query
            scores[positions[row] + 1 :] = -torch.inf
            selected = scores.topk(16).indices
            selections.append(selected)
            outputs.append(scores[selected].softmax(-1) @ history[selected])
        torch.testing.assert_close(selections[0], selections[1], rtol=0, atol=0)
        torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)


@pytest.mark.parametrize(
    "partitioned,pending,history_gather,sharded_indexer,waits",
    [
        (False, True, True, True, False),
        (True, False, True, True, False),
        (True, True, False, False, False),
        (True, True, True, False, True),
        (True, True, False, True, True),
        (True, True, True, True, True),
    ],
    ids=["unpartitioned", "no-pending", "no-dependency", "history", "sharded-topk", "both"],
)
def test_pcp_indexer_waits_for_pending_gather(partitioned, pending, history_gather, sharded_indexer, waits):
    impl = AscendSFADCPImpl.__new__(AscendSFADCPImpl)
    impl._sharded_indexer = sharded_indexer
    handle = Mock()
    metadata = AscendSFADCPMetadata.__new__(AscendSFADCPMetadata)
    metadata.pcp_partitioned = partitioned
    metadata.dcp_context = SimpleNamespace(
        kv_gather_block_ids=torch.arange(2) if history_gather else None,
        gather_context=DCPGatherContext(torch.empty(0), handle, None, ()) if pending else None,
    )
    impl._before_indexer(metadata)
    assert handle.wait.call_count == int(waits)


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize(
    "key_dtype,width,scale_dtype,scale_shape",
    [
        (torch.int8, 128, torch.float16, (1,)),
        (torch.float8_e4m3fn, 128, torch.float32, (1,)),
        (torch.float8_e4m3fn, 128, torch.float8_e8m0fnu, (4,)),
        (torch.uint8, 64, torch.float8_e8m0fnu, (2, 2)),
        (torch.bfloat16, 128, None, ()),
        (torch.float16, 128, None, ()),
    ],
    ids=["int8", "fp8", "mxfp8", "mxfp4", "bf16", "fp16"],
)
def test_indexer_history_preserves_rank_order_and_bytes(key_dtype, width, scale_dtype, scale_shape, index_dtype):
    ids = torch.tensor([2, 0], dtype=index_dtype)

    def layer_cache():
        cache = [torch.empty(6, 128, 1, width, dtype=key_dtype)[::2]]
        if scale_dtype is not None:
            cache.append(torch.empty(6, 128, 1, *scale_shape, dtype=scale_dtype)[::2])
        for plane in cache:
            plane.view(torch.uint8).random_(0, 256)
        return tuple(cache)

    def gather(blocks, group, output):
        assert group is get_group.return_value
        # A second rank with distinct bytes, independent of how K and scales are packed.
        assert blocks.is_contiguous()
        raw = blocks.view(torch.uint8)
        output.view(torch.uint8).copy_(torch.cat((raw, ~raw)))
        return output, None

    with (
        patch("vllm_ascend.attention.indexer.get_dcp_group", return_value=SimpleNamespace(world_size=2)) as get_group,
        patch("vllm_ascend.attention.indexer.all_gather_async", side_effect=gather) as collective,
    ):
        layers = (layer_cache(), layer_cache())
        history = _make_indexer_history_gather(layers[0], ids)
        for cache in layers:
            actual, _ = history(cache)
            for src, result in zip(cache, actual, strict=True):
                local = src.view(torch.uint8)[[2, 0]]
                assert result.dtype == src.dtype
                assert result.is_contiguous() is (scale_dtype is None)
                assert torch.equal(result.view(torch.uint8), torch.cat((local, ~local)))
    first, second = collective.call_args_list
    assert first.args[0] is second.args[0]
    assert first.kwargs["output"] is second.kwargs["output"]


@pytest.mark.parametrize(
    "dtype,local_tokens,compute_topk,projection,history_events",
    [
        pytest.param(torch.int8, 4, False, "separate", [], id="cache-write-only"),
        pytest.param(torch.int8, 0, True, "separate", ["gather", "wait"], id="empty-receiver"),
        pytest.param(torch.int8, 4, True, "shared", ["gather", "q", "wait", "topk"], id="int8-shared-hidden"),
        pytest.param(
            torch.float8_e4m3fn,
            4,
            True,
            "separate",
            ["gather", "weights", "q", "wait", "topk"],
            id="fp8-separate-hidden",
        ),
        pytest.param(torch.int8, 4, True, "overlap", ["gather", "wait", "topk"], id="int8-qk-overlap"),
    ],
)
def test_indexer_history_collectives_follow_writes_and_include_empty_receivers(
    dtype, local_tokens, compute_topk, projection, history_events
):
    model = AscendSFAIndexerBackend.__new__(AscendSFAIndexerBackend)
    torch.nn.Module.__init__(model)
    scale_dtype = torch.float16 if dtype == torch.int8 else torch.float32
    caches = (torch.arange(12).reshape(3, 2, 1, 2).to(dtype), torch.ones(3, 2, 1, 1, dtype=scale_dtype))
    model.k_cache = SimpleNamespace(kv_cache=caches)
    model._sharded_dcp = True
    model.pcp_size = 2
    model._is_pcp_decode_sharded = False
    model.topk_tokens = 1024
    model.enable_sparse_li_c8 = True
    model.enable_sparse_li_c4 = model.use_torch_npu_lightning_indexer = False
    model._can_fuse_k_cache = Mock(return_value=False)
    model._q_stream = object() if projection == "overlap" else None
    model.head_dim = 2
    model.wq_b = Mock()
    hidden = torch.ones(4, 2)
    k_hidden = hidden.clone() if projection == "separate" else hidden
    keys, scales, weights = hidden, torch.ones(4, 1), torch.ones(4, 1)
    model.forward_k = Mock(return_value=(keys, scales, weights))
    slots = torch.arange(8)
    query = (torch.ones(4, 1, 2), torch.ones(4, 1), (4, 1, 2))
    events = []

    def project_weights(*args):
        events.append("weights")
        return torch.cat((hidden, weights), dim=-1), None

    def project_q(*args):
        events.append("q")
        return (*query, args[-1])

    model.wk_weights_proj = project_weights
    model._forward_q = project_q
    model._forward_qk = Mock(return_value=(query, keys, scales, weights))

    def write_cache(gathered_keys, gathered_scales, gathered_slots, _scatter_indices):
        events.append("write")
        torch.testing.assert_close(gathered_keys, torch.cat((keys, keys)))
        torch.testing.assert_close(gathered_scales, torch.cat((scales, scales)))
        torch.testing.assert_close(gathered_slots, slots)
        caches[0][2].fill_(7)

    model.write_cache = write_cache
    metadata = AscendSFAIndexerMetadata(
        num_actual_tokens=local_tokens,
        slot_mapping=slots,
        seq_lens=torch.tensor([4]),
        cum_query_lens=torch.tensor([4]),
        block_table=torch.arange(4).unsqueeze(0),
        sin=torch.empty(4, 0),
        cos=torch.empty(4, 0),
        actual_seq_lengths_query=torch.tensor([4]),
        actual_seq_lengths_key=torch.tensor([8]),
        pcp_partitioned=True,
        kv_gather_block_ids=torch.tensor([2, 0]),
    )
    pcp_group = SimpleNamespace(world_size=2)

    def gather(blocks, group, output=None):
        is_pcp = group is pcp_group
        events.append("pcp-gather" if is_pcp else "gather")
        expected = torch.cat((blocks, blocks))
        gathered = torch.empty_like(expected) if is_pcp else output

        def complete():
            events.append("pcp-wait" if is_pcp else "wait")
            gathered.copy_(expected)

        return gathered, SimpleNamespace(wait=complete)

    def select_topk(**kwargs):
        # Payloads become visible only at wait(), as with an asynchronous
        # collective. Checking at consumption catches a missing/late join.
        events.append("topk")
        for source, gathered in zip(caches, (kwargs["key"], kwargs["key_dequant_scale"].unsqueeze(2))):
            assert not gathered.is_contiguous()
            expected = source.view(torch.uint8)[[2, 0, 2, 0]]
            assert torch.equal(gathered.view(torch.uint8), expected)
        torch.testing.assert_close(kwargs["weights"], weights.to(kwargs["weights"].dtype))
        torch.testing.assert_close(kwargs["query"], query[0])
        torch.testing.assert_close(kwargs["query_dequant_scale"], query[1])
        return torch.arange(kwargs["sparse_count"], dtype=torch.int32).expand(local_tokens, 1, -1)

    with (
        patch("vllm_ascend.attention.indexer.get_pcp_group", return_value=pcp_group),
        patch("vllm_ascend.attention.indexer.get_dcp_group", return_value=SimpleNamespace(world_size=2)),
        patch("vllm_ascend.attention.indexer.all_gather_async", gather),
        # This fixture exercises the standard C8 operator. A5 uses a different
        # FP8-only interface that requires its own query and cache metadata.
        patch("vllm_ascend.attention.indexer.DeviceOperator", BaseDeviceAdaptor),
        patch("vllm_ascend.device.device_op.torch_npu.npu_quant_lightning_indexer", select_topk, create=True),
    ):
        actual = model(hidden, hidden, k_hidden, metadata, compute_topk=compute_topk)
    assert events == ["pcp-gather", "pcp-gather", "pcp-wait", "pcp-wait", "write", *history_events]
    assert model._forward_qk.call_count == int(projection == "overlap")
    if compute_topk and local_tokens:
        expected = torch.arange(model.topk_tokens, dtype=torch.int32).expand(local_tokens, 1, -1)
        torch.testing.assert_close(actual, expected)
    else:
        assert actual is None
