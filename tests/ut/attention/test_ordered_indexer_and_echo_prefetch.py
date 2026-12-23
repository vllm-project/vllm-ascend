# SPDX-License-Identifier: Apache-2.0
"""Unit tests for mixed-precision ordered indexer and Echo o_proj/Prolog split prefetch."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.ascend_config import AscendConfig, SparseKVOffloadConfig
from vllm_ascend.attention.ordered_indexer import (
    CUTOFF_BIT,
    _ensure_bf16_ordered_ops,
    encode_native,
    select_ordered_indexer,
    should_use_ordered_indexer,
    tag_cutoff,
)
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.echo_decode import (
    EchoDecode,
    EchoLoadSource,
    maybe_dispatch_echo_split_prefetch,
    maybe_wait_echo_oproj_prefetch,
    set_active_echo_decode,
)
from vllm_ascend.ops.triton.ordered_pack import pack_rows_reference, restore_slots_reference


def _make_vllm_config(
    *,
    tp_size: int = 1,
    index_topk: int = 2048,
    max_model_len: int = 200000,
    num_speculative_tokens: int = 3,
    is_kv_consumer: bool = True,
):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(index_topk=index_topk),
            max_model_len=max_model_len,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp_size,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            pipeline_parallel_size=1,
        ),
        speculative_config=(
            SimpleNamespace(num_speculative_tokens=num_speculative_tokens) if num_speculative_tokens else None
        ),
        kv_transfer_config=SimpleNamespace(
            has_connector=lambda name: False,
            is_kv_consumer=is_kv_consumer,
            is_kv_producer=False,
        ),
    )


def test_fp8_dynamic_indexer_layer_parsing():
    quant_config = SimpleNamespace(
        quant_description={
            "model.layers.0.self_attn.indexer.quant_type": "FLOAT",
            "model.layers.6.self_attn.indexer.quant_type": "FP8_DYNAMIC",
            "model.layers.10.self_attn.indexer.quant_type": "FP8_DYNAMIC",
            "model.layers.70.self_attn.indexer.quant_type": "FLOAT",
        }
    )
    layer_ids, layer_names = AscendConfig._parse_sparse_li_layers_from_quant_config(
        quant_config,
        ("INT8_DYNAMIC", "W8A8_MXFP8", "FP8_DYNAMIC"),
    )
    assert layer_ids == {6, 10}
    assert "model.layers.6.self_attn" in layer_names
    assert "model.layers.10.self_attn" in layer_names


def test_sparse_kv_offload_config_echo_validation():
    vc = _make_vllm_config()
    with patch("vllm_ascend.ascend_config.is_950", return_value=True):
        cfg = SparseKVOffloadConfig.from_additional_config(
            vc,
            {
                "enabled": True,
                "use_echo_decode": True,
                "use_ordered_indexer": True,
                "oproj_prefetch_aivs": 16,
                "prolog_prefetch_aivs": 16,
            },
        )
        assert cfg.enabled is True
        assert cfg.use_echo_decode is True
        assert cfg.use_fused_copy_sfa is False
        assert cfg.use_fused_overlap is False
        assert cfg.topk_buffer_size == 8192
        assert cfg.use_bf16_ordered_s2 is True
        assert cfg.oproj_split_pct == 100
        assert cfg.echo_prefetch_mode == "split_oproj_prolog"
        assert cfg.wait_oproj_prefetch_after_matmul is False

    with (
        patch("vllm_ascend.ascend_config.is_950", return_value=False),
        pytest.raises(ValueError, match="only supported on 950PR&950DT"),
    ):
        SparseKVOffloadConfig.from_additional_config(vc, {"enabled": True, "use_echo_decode": True})

    with pytest.raises(ValueError, match="mutually exclusive"):
        SparseKVOffloadConfig(enabled=True, use_echo_decode=True, use_fused_overlap=True)

    with pytest.raises(ValueError, match="oproj_split_pct"):
        SparseKVOffloadConfig(enabled=True, use_echo_decode=True, oproj_split_pct=101)

    with (
        patch("vllm_ascend.ascend_config.is_950", return_value=True),
        pytest.raises(ValueError, match="tensor_parallel_size=1"),
    ):
        SparseKVOffloadConfig.from_additional_config(
            _make_vllm_config(tp_size=2),
            {"enabled": True, "use_echo_decode": True},
        )


@pytest.mark.parametrize("width", [1, 4])
def test_ordered_dispatch_outside_vllm_config_context(width, monkeypatch):
    monkeypatch.delenv("KV_BF_ORDERED_S2", raising=False)
    cfg = SparseKVOffloadConfig(enabled=True, use_echo_decode=True, use_ordered_indexer=True)
    manager = SimpleNamespace(
        vllm_config=_make_vllm_config(num_speculative_tokens=width - 1),
        sparse_kv_offload_config=cfg,
        max_model_len=200000,
        decode_width=width,
    )
    with (
        patch("vllm_ascend.attention.ordered_indexer.get_ascend_config", return_value=manager),
        patch("vllm_ascend.attention.ordered_indexer.get_active_echo_decode") as active,
    ):
        active.return_value = None
        assert should_use_ordered_indexer(2048)[0] is False
        active.return_value = SimpleNamespace(manager=manager)
        assert should_use_ordered_indexer(2048) == (True, width, 200000, True)
        monkeypatch.setenv("KV_BF_ORDERED_S2", "0")
        assert should_use_ordered_indexer(2048) == (True, width, 200000, False)
        manager.vllm_config.parallel_config.tensor_parallel_size = 2
        assert should_use_ordered_indexer(2048)[0] is False


@pytest.mark.parametrize(
    "s2,namespace,env,ops",
    [
        (True, "bf_ordered_s2", "KV_BF_S2_SO", ("metadata", "ordered")),
        (False, "bf16_ordered_indexer", "KV_BF_ORDERED_SO", ("select_dual",)),
    ],
)
def test_bf16_loader_checks_registered_ops(s2, namespace, env, ops, monkeypatch):
    monkeypatch.setenv(env, "/tmp/dispatcher.so")
    ns = SimpleNamespace()
    monkeypatch.setattr(torch.ops, namespace, ns)
    with patch.object(torch.ops, "load_library") as load:
        _ensure_bf16_ordered_ops.__wrapped__(s2)
        load.assert_called_once_with("/tmp/dispatcher.so")
        for op in ops:
            setattr(ns, op, MagicMock())
        _ensure_bf16_ordered_ops.__wrapped__(s2)
        load.assert_called_once()


def test_tag_cutoff_and_encode_native_roundtrip_pack_restore():
    # Construct a native indexer row with two ascending runs (strictly above cutoff, then ties).
    k = 2048
    strong_positions = list(range(0, 1500 * 2, 2))  # 1500 ascending even positions
    tie_positions = list(range(1, 548 * 2, 2))  # 548 ascending odd positions
    native_row = torch.tensor(strong_positions + tie_positions, dtype=torch.int32).unsqueeze(0)

    # Encode native -> ascending with CUTOFF_BIT on tie_positions
    encoded = encode_native(native_row)
    stripped = encoded.bitwise_and(0x3FFFFFFF)
    assert torch.equal(stripped, stripped.sort(dim=-1).values)

    # Also verify tag_cutoff produces the exact same encoding given scores
    sorted_pos, perm = native_row.sort(dim=-1)
    scores = torch.full((1, k), 10.0, dtype=torch.float32)
    scores[0, 1500:] = 1.0  # cutoff tie score
    sorted_scores = scores.gather(-1, perm)
    tagged = tag_cutoff(sorted_pos, sorted_scores)
    assert torch.equal(tagged, encoded)

    # Pack & restore through pack_rows_reference / restore_slots_reference
    ids = torch.tensor([42], dtype=torch.int64)
    owners = torch.tensor([0], dtype=torch.int32)
    ends = torch.tensor([1], dtype=torch.int32)
    visible = torch.tensor([4096], dtype=torch.int32)
    pages = torch.arange(64, dtype=torch.int32).unsqueeze(0)
    packed, inverse = pack_rows_reference(
        encoded,
        ids,
        owners,
        ends,
        visible,
        pages,
        width=2,
        block=128,
        host_blocks=64,
        padding=8192,
    )
    # Simulate Echo assigning 1-based slot = position + 101 so we can check exact order restoration
    fake_slots = packed + 101
    restored = restore_slots_reference(fake_slots, inverse, owners, ends, width=2)
    expected_slots = native_row + 100
    assert torch.equal(restored, expected_slots)


def test_tag_cutoff_suppresses_tags_on_short_padded_rows():
    indices = torch.tensor([[0, 1, 2, -1]], dtype=torch.int32)
    scores = torch.tensor([[5.0, 1.0, 1.0, 0.0]], dtype=torch.float32)
    out = tag_cutoff(indices, scores)
    assert torch.equal(out, indices)


def test_select_ordered_indexer_dispatch_paths():
    q = torch.zeros((2, 64, 128), dtype=torch.float8_e4m3fn)
    q_scale = torch.ones((2, 64), dtype=torch.float32)
    k_fp8 = torch.zeros((4, 128, 1, 128), dtype=torch.float8_e4m3fn)
    k_scale = torch.ones((4, 128, 1, 1), dtype=torch.float32)
    weights = torch.ones((2, 64), dtype=torch.bfloat16)
    q_ends = torch.tensor([1, 2], dtype=torch.int32)
    k_lens = torch.tensor([3000, 3000], dtype=torch.int32)
    block_table = torch.zeros((2, 32), dtype=torch.int32)

    # 1. Mixed batch -> calls native_fallback and encodes decode prefix only
    mixed_meta = SimpleNamespace(num_decode_tokens=1, num_actual_tokens=2, block_table=block_table)
    native_out = torch.tensor([[10, 20, 5, 15], [9, 3, 7, 1]], dtype=torch.int32)
    out_mixed = select_ordered_indexer(
        q,
        q_scale,
        (2, 64, 128),
        weights,
        (k_fp8, k_scale),
        0,
        1,
        mixed_meta,
        q_ends,
        k_lens,
        True,
        width=1,
        max_model_len=200000,
        use_bf16_s2=False,
        native_fallback=lambda: native_out,
    )
    assert torch.equal(out_mixed[0], encode_native(native_out[:1])[0])
    assert torch.equal(out_mixed[1], native_out[1])

    # 2. Pure decode C8 -> calls ordered QLI V2 + tag_cutoff
    decode_meta = SimpleNamespace(num_decode_tokens=2, num_actual_tokens=2, block_table=block_table)
    raw_idx = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.int32)
    raw_scores = torch.tensor([[9.0, 2.0, 9.0, 2.0], [5.0, 5.0, 1.0, 8.0]], dtype=torch.float32)
    meta_op = MagicMock(return_value=torch.zeros(1024, dtype=torch.int32))
    comp_op = MagicMock(return_value=(raw_idx, raw_scores))
    with patch(
        "vllm_ascend.attention.ordered_indexer._load_ordered_qli_v2_ops",
        return_value=(meta_op, comp_op),
    ):
        out_c8 = select_ordered_indexer(
            q,
            q_scale,
            (2, 64, 128),
            weights,
            (k_fp8, k_scale),
            0,
            1,
            decode_meta,
            q_ends,
            k_lens,
            True,
            width=1,
            max_model_len=200000,
            use_bf16_s2=False,
            native_fallback=MagicMock(side_effect=AssertionError("should not fallback")),
        )
    assert torch.equal(out_c8, tag_cutoff(raw_idx, raw_scores))
    assert comp_op.call_args.kwargs["return_value"] == 1

    # 3. Pure decode via A5DeviceAdaptor.indexer_select_post_process
    from vllm_ascend.device.device_op import A5DeviceAdaptor
    with (
        patch(
            "vllm_ascend.attention.ordered_indexer.should_use_ordered_indexer",
            return_value=(True, 1, 200000, False),
        ),
        patch(
            "vllm_ascend.attention.ordered_indexer._load_ordered_qli_v2_ops",
            return_value=(meta_op, comp_op),
        ),
    ):
        out_adaptor = A5DeviceAdaptor.indexer_select_post_process(
            q,
            q_scale,
            (2, 64, 128),
            weights,
            (k_fp8, k_scale),
            0,
            1,
            decode_meta,
            q_ends,
            k_lens,
            True,
            False,
            False,
            topk=2048,
        )
    assert torch.equal(out_adaptor, tag_cutoff(raw_idx, raw_scores))


@pytest.mark.parametrize("group_size", [1, 3])
def test_echo_joins_bookkeeping_after_last_group_load(group_size):
    # MTP has its own single-layer plan. Target layers may share a plan.
    echo = EchoDecode.__new__(EchoDecode)
    echo.manager = SimpleNamespace(_get_offload_layer_id=int)
    echo.owner = dict.fromkeys(range(group_size), 0)
    echo.successor = {layer: layer + 1 for layer in range(group_size - 1)}
    group = MagicMock()
    echo.groups = {0: group}
    echo.pending = echo.prefetched = echo.partial_prefetched = None
    echo.load = MagicMock()
    echo.copy = MagicMock()
    rows = torch.zeros(1, dtype=torch.int32)
    for layer in range(group_size):
        group.plan.join_bookkeeping.assert_not_called()
        echo.onload(
            str(layer),
            num_tokens=1,
            num_reqs=1,
            block_table=rows,
            topk_indices_npu=rows,
            current_slots_npu=group.slots,
            req_ids_npu=rows,
            stable_prefix_lens_npu=rows,
            visible_seq_lens_npu=rows,
            token_to_req_npu=rows,
            query_ends=rows,
            capturing=True,
        )
    group.prepare.assert_called_once()
    assert echo.copy.call_count == group_size
    group.plan.join_bookkeeping.assert_called_once_with()
    assert echo.pending is None


def test_echo_two_stage_oproj_prolog_state_machine():
    # Build a minimal mock EchoDecode instance without touching real NPU streams
    echo = EchoDecode.__new__(EchoDecode)
    echo.device = torch.device("cpu")
    echo.split_prefetch_enabled = True
    echo.split_pct = 35
    echo.oproj_aivs = 16
    echo.prolog_aivs = 16
    echo.wait_oproj_after_matmul = True
    echo.model_layers = {3: 3, 4: 4}
    echo.successor = {3: 4}
    echo.split_o_proj_layers = {3}
    echo.split_prolog_layers = {4}
    echo.stage1_enqueued = 0
    echo.stage2_enqueued = 0
    echo.partial_prefetched = None
    echo.prefetched = None

    class _DummyEvent:
        def __init__(self):
            self.recorded = 0

        def record(self, stream=None):
            self.recorded += 1

    class _DummyStream:
        def __init__(self):
            self.waited = []

        def wait_event(self, ev):
            self.waited.append(ev)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    side_stream = _DummyStream()
    main_stream = _DummyStream()
    echo.side = side_stream
    echo.oproj_events = {4: (_DummyEvent(), _DummyEvent())}
    echo.events = {4: (_DummyEvent(), _DummyEvent())}
    echo.copy_slice = MagicMock()
    echo.copy = MagicMock()

    dummy_group = object()
    dummy_pages = torch.zeros((1, 4), dtype=torch.int32)
    echo.pending = (4, dummy_group, dummy_pages)

    oproj_layer = SimpleNamespace(prefix="model.layers.3.self_attn.o_proj")
    prolog_layer = SimpleNamespace(prefix="model.layers.4.self_attn.fused_qkv_a_proj")
    other_layer = SimpleNamespace(prefix="model.layers.3.mlp.gate_up_proj")

    fake_npu = SimpleNamespace(
        current_stream=lambda dev=None: main_stream,
        stream=lambda s: s,
    )
    set_active_echo_decode(echo)
    try:
        with patch.object(torch, "npu", fake_npu, create=True):
            # Unrelated layer does nothing
            assert maybe_dispatch_echo_split_prefetch(other_layer) == (0, -1)

            # Stage 1 on layer 3 o_proj -> 0..35% at 16 AIVs
            role1 = maybe_dispatch_echo_split_prefetch(oproj_layer)
            assert role1 == (1, 3)
            assert echo.partial_prefetched == 4
            assert echo.stage1_enqueued == 1
            echo.copy_slice.assert_called_once_with(4, dummy_group, dummy_pages, EchoLoadSource.HISTORY, 0, 35, 16)

            # Optional post-MatMul fence waits on oproj done event
            maybe_wait_echo_oproj_prefetch(role1)
            assert main_stream.waited[-1] is echo.oproj_events[4][1]

            # Stage 2 on layer 4 fused_qkv_a_proj -> 35..100% at 16 AIVs
            role2 = maybe_dispatch_echo_split_prefetch(prolog_layer)
            assert role2 == (2, 4)
            assert echo.partial_prefetched is None
            assert echo.prefetched == 4
            assert echo.stage2_enqueued == 1
            assert echo.copy_slice.call_count == 2
            assert echo.copy_slice.call_args.args == (4, dummy_group, dummy_pages, EchoLoadSource.HISTORY, 35, 100, 16)
            assert echo.events[4][1].recorded == 1
    finally:
        set_active_echo_decode(None)


def test_sparse_kv_offload_manager_echo_helpers_and_a5_gating():
    import vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager as mgr
    from vllm_ascend.utils import AscendDeviceType

    # 1. allocate_kv_offload_topk_buffer_pair uses max_num_seqs (not * decode_width) when use_echo_decode=True
    vllm_cfg = SimpleNamespace(
        speculative_config=SimpleNamespace(num_speculative_tokens=3),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(kv_lora_rank=512, qk_rope_head_dim=64)),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=64, max_num_seqs=8),
        cache_config=SimpleNamespace(block_size=128),
    )
    echo_cfg = SparseKVOffloadConfig(enabled=True, topk_buffer_size=256, use_echo_decode=True)
    real_empty = torch.empty
    with patch(
        "torch.empty",
        side_effect=lambda shape, dtype=None, device=None: real_empty(shape, dtype=dtype, device="cpu"),
    ):
        buf_k, buf_v = mgr.allocate_kv_offload_topk_buffer_pair(vllm_cfg, echo_cfg)
    assert tuple(buf_k.shape) == (8, 384, 1, 512)
    assert tuple(buf_v.shape) == (8, 384, 1, 64)

    # 2. allocate_kv_cache_tensors_for_sparse_kv_offload respects rank_local_host_pool on tp_rank != 0
    fake_cpu_pair = [torch.zeros(16, dtype=torch.int8), torch.zeros(8, dtype=torch.int8)]
    with patch.object(mgr, "empty_aligned_int8_cpu_tensors", return_value=fake_cpu_pair) as mock_alloc:
        res_local = mgr.allocate_kv_cache_tensors_for_sparse_kv_offload(
            16, 8, 64, tp_rank=1, keep_device_kv_cache=False, npu_kv_cache_allocate_func=MagicMock(),
            rank_local_host_pool=True,
        )
        res_shared = mgr.allocate_kv_cache_tensors_for_sparse_kv_offload(
            16, 8, 64, tp_rank=1, keep_device_kv_cache=False, npu_kv_cache_allocate_func=MagicMock(),
            rank_local_host_pool=False,
        )
    assert mock_alloc.call_count == 1
    assert res_local[2] is fake_cpu_pair[0] and res_local[3] is fake_cpu_pair[1]
    assert res_shared[2] is None and res_shared[3] is None

    # 3. init_sparse_kv_offload_manager A5 vs A3 gating
    with (
        patch.object(mgr, "_SPARSE_KV_OFFLOAD_MANAGER", None),
        patch.object(mgr, "get_ascend_device_type", return_value=AscendDeviceType.A3),
    ):
        with pytest.raises(RuntimeError, match="use_echo_decode is only supported on A5"):
            mgr.init_sparse_kv_offload_manager(vllm_cfg, None, echo_cfg)

    dummy_mgr = object()
    with (
        patch.object(mgr, "_SPARSE_KV_OFFLOAD_MANAGER", None),
        patch.object(mgr, "get_ascend_device_type", return_value=AscendDeviceType.A5),
        patch.object(mgr, "SparseKVOffloadManager", return_value=dummy_mgr) as mock_cls,
    ):
        out_mgr = mgr.init_sparse_kv_offload_manager(vllm_cfg, None, echo_cfg)
    assert out_mgr is dummy_mgr
    mock_cls.assert_called_once()

    non_echo_cfg = SparseKVOffloadConfig(enabled=True, use_echo_decode=False)
    with (
        patch.object(mgr, "_SPARSE_KV_OFFLOAD_MANAGER", None),
        patch.object(mgr, "get_ascend_device_type", return_value=AscendDeviceType.A5),
    ):
        with pytest.raises(RuntimeError, match="Sparse KV offload is only support on A3"):
            mgr.init_sparse_kv_offload_manager(vllm_cfg, None, non_echo_cfg)


def test_w8a8_mxfp8_apply_echo_split_prefetch_hooks():
    import vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 as mxfp8_mod

    method = mxfp8_mod.AscendW8A8MXFP8DynamicLinearMethod.__new__(mxfp8_mod.AscendW8A8MXFP8DynamicLinearMethod)
    method.group_size = 32

    call_order = []
    layer = SimpleNamespace(
        prefix="model.layers.3.self_attn.o_proj",
        weight=torch.zeros((4, 4), dtype=torch.int8),
        weight_scale=torch.ones((1, 4), dtype=torch.uint8),
    )
    x = torch.zeros((2, 4), dtype=torch.bfloat16)
    fake_q = torch.zeros((2, 4), dtype=torch.int8)
    fake_scale = torch.ones((2, 1), dtype=torch.uint8)
    fake_out = torch.ones((2, 4), dtype=torch.bfloat16)

    def _fake_qmm(*args, **kwargs):
        call_order.append("qmm")
        return fake_out

    def _fake_dispatch(lyr):
        call_order.append(("dispatch", lyr.prefix))
        return (1, 3) if lyr.prefix.endswith(".o_proj") else (2, 4)

    def _fake_wait(role):
        call_order.append(("wait", role))

    fake_torch_npu = SimpleNamespace(
        npu_quant_matmul=_fake_qmm,
        float8_e8m0fnu=torch.uint8,
    )
    with (
        patch.object(method, "_quantize_input", return_value=(fake_q, fake_scale)),
        patch.object(mxfp8_mod, "torch_npu", fake_torch_npu),
        patch.object(mxfp8_mod, "maybe_dispatch_echo_split_prefetch", side_effect=_fake_dispatch),
        patch.object(mxfp8_mod, "maybe_wait_echo_oproj_prefetch", side_effect=_fake_wait),
    ):
        out1 = method.apply(layer, x)
        assert out1 is fake_out
        assert call_order == [("dispatch", "model.layers.3.self_attn.o_proj"), "qmm", ("wait", (1, 3))]

        call_order.clear()
        layer2 = SimpleNamespace(
            prefix="model.layers.4.self_attn.fused_qkv_a_proj",
            weight=layer.weight,
            weight_scale=layer.weight_scale,
        )
        out2 = method.apply(layer2, x)
        assert out2 is fake_out
        assert call_order == [("dispatch", "model.layers.4.self_attn.fused_qkv_a_proj"), "qmm"]


def test_ordered_pack_direct_decode_slots_three_way_split():
    """Verify current-step T, recent-page ring, and historical miss routing."""
    width = 2
    block = 128
    capacity = 8192
    host_blocks = 64
    padding = 10000
    # One request with 2 query rows: stable=256, visible=[257, 258], recent_floor=200.
    # Row 0 selects: historical pos=10, recent pos=210, current-step pos=256.
    encoded = torch.full((2, 2048), -1, dtype=torch.int32)
    encoded[0, 0] = 10
    encoded[0, 1] = 210
    encoded[0, 2] = 256
    ids = torch.tensor([1], dtype=torch.int64)
    owners = torch.tensor([0, 0], dtype=torch.int64)
    ends = torch.tensor([2], dtype=torch.int32)
    visible = torch.tensor([257, 258], dtype=torch.int32)
    pages = torch.arange(16, dtype=torch.int32).view(1, 16)
    floor = torch.tensor([200], dtype=torch.int32)

    packed, inverse = pack_rows_reference(
        encoded,
        ids,
        owners,
        ends,
        visible,
        pages,
        width,
        block,
        host_blocks,
        padding,
        recent_floor=floor,
        capacity=capacity,
    )
    # Only historical token 10 should go to EchoPlan packed input.
    assert int(packed[0, 0].item()) == 10
    assert int(packed[0, 1].item()) == padding

    # Suppose EchoPlan assigns 1-based ordinary slot 38 to packed_col 0.
    echo_slots = torch.zeros_like(packed)
    echo_slots[0, 0] = 38
    restored = restore_slots_reference(echo_slots, inverse, owners, ends, width)
    # Historical -> 37; recent (210) -> capacity + 210 % 128 = 8274; current (256) -> capacity + block + 0 = 8320
    assert int(restored[0, 0].item()) == 37
    assert int(restored[0, 1].item()) == capacity + (210 % block)
    assert int(restored[0, 2].item()) == capacity + block
    assert int(restored[0, 3].item()) == -1


@pytest.mark.parametrize("width,limit,rows", [(1, 128, 2), (4, 128, 8), (4, 6, 6)])
def test_echo_resident_metadata_by_query_and_request(width, limit, rows):
    from vllm_ascend.distributed.kv_transfer.sparse_kv_offload import echo_decode
    from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager import SparseKVOffloadManager

    manager = SimpleNamespace(
        max_num_tokens=limit, max_num_reqs=2, max_num_topk_rows=2, decode_width=width,
        topk=2048, topk_buffer_size=2048, block_size=128,
    )
    with patch.object(echo_decode, "EchoDecode"), patch.object(echo_decode, "set_active_echo_decode"):
        SparseKVOffloadManager._init_echo_decode_backend(manager, torch.device("cpu"))
    assert manager.current_slots_npu.shape == (rows, 2048)
    assert manager.resident_query_lens_npu.tolist() == list(range(1, rows + 1))
    assert manager.resident_seq_lens_npu.tolist() == [2048] * rows
    assert manager.resident_block_table_npu.shape == (2, 16)


def test_direct_kv_resident_views_stride_and_bank():
    from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.direct_slots import DirectKV

    rows, cap, page, width = 2, 256, 128, 4
    stride = cap + page
    resident_rows = rows * stride
    bank_rows = ((rows * width + page - 1) // page) * page
    raw_k = torch.empty((resident_rows + bank_rows) * 512, dtype=torch.bfloat16)
    raw_v = torch.empty((resident_rows + bank_rows) * 64, dtype=torch.bfloat16)
    buf_k = raw_k[: resident_rows * 512].view(rows, stride, 1, 512)
    buf_v = raw_v[: resident_rows * 64].view(rows, stride, 1, 64)
    mgr = SimpleNamespace(
        topk_buffers_k=[buf_k],
        topk_buffers_v=[buf_v],
        block_size=page,
        topk_buffer_size=cap,
        decode_width=width,
        current_slots_npu=torch.zeros((8, 2048), dtype=torch.int32),
        resident_query_lens_npu=torch.ones(8, dtype=torch.int32),
        resident_seq_lens_npu=torch.ones(8, dtype=torch.int32),
    )
    direct = DirectKV(mgr, load_library=False)
    k, v, slots, pages, qlens, slens = direct.resident_views(0, 4, 2)
    # 2 requests * (256 + 128) / 128 = 6 pages + 1 shared bank page = 7 pages
    assert k.shape == (7, 128, 1, 512)
    assert v.shape == (7, 128, 1, 64)
    assert pages.shape == (2, 4)
    assert pages[0].tolist() == [0, 1, 2, 6]
    assert pages[1].tolist() == [3, 4, 5, 6]
