# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import weakref
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch

from vllm_ascend.models import configure_kv_transfer
from vllm_ascend.models.minimax_m3 import minimax_m3
from vllm_ascend.models.minimax_m3.fp8_wire_cache import WireCache, create_cache, wire_capacity
from vllm_ascend.models.minimax_m3.minimax_m3 import MiniMaxM3SparseAttention
from vllm_ascend.models.minimax_m3.msa_m3 import (
    minimax_m3_fused_sparse_forward,
    minimax_m3_fused_sparse_forward_fake,
)

_PD = {"kv_connector": "MooncakeConnectorV2"}
_POOL = {"kv_connector": "AscendStoreConnector", "kv_connector_extra_config": {"use_layerwise": True}}


@pytest.mark.parametrize(
    "transfer, compact",
    [
        (None, True),
        (SimpleNamespace(**_PD), True),
        (SimpleNamespace(**_PD, kv_connector_module_path="custom"), False),
        (SimpleNamespace(**_POOL), False),
        (SimpleNamespace(kv_connector="MultiConnector", kv_connector_extra_config={"connectors": [_PD]}), True),
        (
            SimpleNamespace(
                kv_connector="MultiConnector",
                kv_connector_extra_config={"connectors": [_PD, {"kv_connector": "AscendStoreConnector"}]},
            ),
            True,
        ),
        (SimpleNamespace(kv_connector="MultiConnector", kv_connector_extra_config={"connectors": [_PD, _POOL]}), True),
        (SimpleNamespace(kv_connector="MultiConnector", kv_connector_extra_config={"connectors": [_POOL, _PD]}), True),
    ],
)
def test_compact_cache_transfer_selection(monkeypatch, transfer, compact):
    monkeypatch.setattr(minimax_m3, "get_ascend_device_type", lambda: minimax_m3.AscendDeviceType.A5)
    monkeypatch.setattr(minimax_m3, "is_draft_config_context", lambda: False)
    config = SimpleNamespace(
        kv_transfer_config=transfer,
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1, decode_context_parallel_size=1),
        model_config=SimpleNamespace(dtype=torch.bfloat16, hf_text_config=SimpleNamespace(num_hidden_layers=60)),
    )
    formats = [
        minimax_m3._resolve_main_kv_cache_format(config, f"model.layers.{i}.self_attn", 128, torch.float8_e4m3fn, 128)
        for i in range(60)
    ]
    expected = ["fp8_fallback"] * 4 + ["a8c4"] * 52 + ["fp8_fallback"] * 4
    assert formats == (expected if compact else ["native"] * 60)


@pytest.mark.parametrize(
    "children, module_path",
    [
        ([_PD, _POOL], "custom"),
        ([_PD, {**_POOL, "kv_connector_module_path": "custom"}], None),
        ([{**_PD, "kv_connector_module_path": "custom"}, _POOL], None),
        ([_PD, {"kv_connector": "UnknownConnector"}], None),
        ([_PD, {**_POOL, "kv_connector_extra_config": {"discard_partial_chunks": False}}], None),
        ([_PD, {**_POOL, "kv_connector_extra_config": None}], None),
        ([_POOL], None),
        ([_PD, None], None),
        ([], None),
        (None, None),
    ],
)
def test_compact_cache_rejects_unsupported_multi_connector(children, module_path):
    transfer = SimpleNamespace(
        kv_connector="MultiConnector",
        kv_connector_extra_config={"connectors": children},
        kv_connector_module_path=module_path,
    )
    assert not minimax_m3._supports_compact_a8c4_transfer(SimpleNamespace(kv_transfer_config=transfer))


def _wire_producer_config(monkeypatch, pooled, normalized, pages=None):
    from vllm.config import KVTransferConfig

    from vllm_ascend.device import device_config

    monkeypatch.setattr(device_config, "get_ascend_device_type", lambda: minimax_m3.AscendDeviceType.A5)
    extra = {} if pages is None else {"minimax_fp8_wire_pages": pages}
    pull = {**_PD, "kv_role": "kv_producer", "kv_connector_extra_config": extra}
    store = {
        "kv_connector": "AscendStoreConnector",
        "kv_role": "kv_producer",
        "kv_connector_extra_config": {
            "backend": "memcache",
            "use_layerwise": True,
            "enable_lookup": True,
            "save_decode_cache": False,
        },
    }
    transfer = (
        KVTransferConfig(
            kv_connector="MultiConnector",
            kv_role="kv_producer",
            kv_connector_extra_config={"connectors": [pull, store]},
        )
        if pooled
        else KVTransferConfig(**pull)
    )
    text = SimpleNamespace(head_dim=128, num_key_value_heads=4, num_hidden_layers=60)
    if normalized:
        text.index_block_size = 128
        text.layer_types = ["minimax_m3_sparse"] * 60
    else:
        text.sparse_attention_config = {"sparse_block_size": 128, "sparse_attention_freq": [1] * 60}
    return SimpleNamespace(
        kv_transfer_config=transfer,
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            enforce_eager=True,
            max_model_len=133120,
            hf_config=SimpleNamespace(architectures=["MiniMaxM3SparseForConditionalGeneration"]),
            hf_text_config=text,
        ),
        cache_config=SimpleNamespace(cache_dtype="fp8", block_size=128, kv_cache_dtype_skip_layers=[]),
        scheduler_config=SimpleNamespace(max_num_seqs=16, max_num_batched_tokens=16384),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=4,
            pipeline_parallel_size=2,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
    )


# Cover every pair of connector, model format and page setting.
@pytest.mark.parametrize(
    "pooled,normalized,pages,expected",
    [
        (False, False, None, 2049),
        (True, True, None, 2049),
        (False, True, 0, 0),
        (True, False, 0, 0),
        (False, False, 4096, 4096),
        (True, True, 4096, 4096),
    ],
)
def test_m3_producer_wire_default(monkeypatch, pooled, normalized, pages, expected):
    from vllm.config import KVTransferConfig

    config = _wire_producer_config(monkeypatch, pooled, normalized, pages)
    transfer = config.kv_transfer_config
    original = transfer.kv_connector_extra_config
    snapshot = deepcopy(original)
    configure_kv_transfer(config)
    configure_kv_transfer(config)
    assert wire_capacity(transfer) == expected
    assert original == snapshot
    assert minimax_m3._supports_compact_a8c4_transfer(config)
    if pooled:
        child, resolved_store = transfer.kv_connector_extra_config["connectors"]
        assert transfer.kv_connector_module_path is None
        assert resolved_store == original["connectors"][1]
        transfer = KVTransferConfig(**child)
        assert wire_capacity(transfer) == expected
    if expected:
        from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

        from vllm_ascend.models.minimax_m3.fp8_wire_connector import MooncakeConnectorV2

        assert KVConnectorFactory.get_connector_class(transfer) is MooncakeConnectorV2
    else:
        assert transfer.kv_connector_module_path is None


@pytest.mark.parametrize("unsupported", ["model", "layers", "mixed", "frequency", "dtype", "skip", "order", "lookup"])
def test_m3_wire_default_skips_unsupported_configs(monkeypatch, unsupported):
    config = _wire_producer_config(monkeypatch, pooled=True, normalized=unsupported != "frequency")
    text = config.model_config.hf_text_config
    transfer = config.kv_transfer_config
    original = transfer.kv_connector_extra_config
    if unsupported == "model":
        config.model_config.hf_config.architectures = ["OtherForCausalLM"]
    elif unsupported == "layers":
        text.num_hidden_layers = 59
    elif unsupported == "mixed":
        text.layer_types[-1] = "full_attention"
    elif unsupported == "frequency":
        text.sparse_attention_config["sparse_attention_freq"][0] = 0
    elif unsupported == "dtype":
        config.cache_config.cache_dtype = "auto"
    elif unsupported == "skip":
        config.cache_config.kv_cache_dtype_skip_layers = ["1"]
    elif unsupported == "order":
        original["connectors"].reverse()
    elif unsupported == "lookup":
        original["connectors"][1]["kv_connector_extra_config"]["enable_lookup"] = False
    configure_kv_transfer(config)
    assert transfer.kv_connector_extra_config is original
    assert wire_capacity(transfer) == 0


@pytest.mark.parametrize("pooled,decode_tp", [(False, 1), (False, 2), (True, 1)])
@pytest.mark.parametrize("eager,pages", [(False, None), (True, 0), (True, None)])
def test_multi_head_pull_producer_dispatch(monkeypatch, pooled, decode_tp, eager, pages):
    config = _wire_producer_config(monkeypatch, pooled=pooled, normalized=True, pages=pages)
    config.model_config.enforce_eager = eager
    extra = config.kv_transfer_config.kv_connector_extra_config
    if pooled:
        extra = extra["connectors"][0]["kv_connector_extra_config"]
    extra["decode"] = {"tp_size": decode_tp}
    if eager and pages is None:
        configure_kv_transfer(config)
        assert wire_capacity(config.kv_transfer_config) == 2049
    else:
        with pytest.raises(ValueError, match="MiniMax multi-head Pull"):
            configure_kv_transfer(config)


@pytest.mark.parametrize("heads", [2, 4])
def test_multi_head_pull_registration_preserves_partial_pages(heads):
    from vllm_ascend.models.minimax_m3.fp8_wire import head_transfer_views

    worker = Mock()
    worker.vllm_config.compilation_config.static_forward_context = {
        "middle": SimpleNamespace(main_kv_cache_format="a8c4"),
        "outer": SimpleNamespace(main_kv_cache_format="fp8_bnbd"),
    }
    # Keep disjoint K/V planes and padding between consecutive physical pages.
    storage = torch.zeros(2, 2, heads * 128 * 128 + 32, dtype=torch.uint8)
    for layer, width, components in (("middle", 80, (64, 16)), ("outer", 128, (128,))):
        storage.zero_()
        expected = torch.zeros_like(storage)
        planes = storage[:, :, : heads * 128 * width].view(torch.float8_e4m3fn).view(2, 2, 128, heads, width)
        views = head_transfer_views(worker, {layer: planes.unbind()})[layer]
        assert len(views) == 2 * len(components)
        for i, view in enumerate(views):
            plane, component = divmod(i, len(components))
            size = components[component]
            assert view.dtype == {64: torch.uint8, 16: torch.bfloat16, 128: torch.float8_e4m3fn}[size]
            assert view.stride(0) * view.element_size() == storage.stride(1)
            base = sum(components[:component]) * heads * 128
            for head in range(heads):
                marker = 1 + i * heads + head
                view[1, head, :79].view(torch.uint8).fill_(marker)
                offset = base + head * 128 * size
                expected[plane, 1, offset : offset + 79 * size] = marker
        assert torch.equal(storage, expected)


@pytest.mark.parametrize("sequences,chunk,expected", [(1, 128, 1041), (8, 16640, 1041), (128, 16384, 8065)])
def test_wire_window_fits_one_prompt_and_bounds_batch_memory(monkeypatch, sequences, chunk, expected):
    config = _wire_producer_config(monkeypatch, pooled=False, normalized=True)
    config.scheduler_config = SimpleNamespace(max_num_seqs=sequences, max_num_batched_tokens=chunk)
    configure_kv_transfer(config)
    assert wire_capacity(config.kv_transfer_config) == expected


def test_wire_admission_counts_each_prompt_and_pins_shared_pages(monkeypatch):
    config = _wire_producer_config(monkeypatch, pooled=False, normalized=True, pages=4)
    config.model_config.max_model_len = 256
    cache = create_cache(
        SimpleNamespace(kv_transfer_config=config.kv_transfer_config, vllm_config=config, group_block_size=[128])
    )
    short = SimpleNamespace(request_id="s", num_prompt_tokens=128, block_hashes=[b"prefix"])
    long = SimpleNamespace(request_id="l", num_prompt_tokens=256, block_hashes=[b"prefix", b"end"])
    cache.admit(short)
    assert cache.can_admit(256)
    cache.admit(long)
    assert not cache.can_admit(1)
    output = SimpleNamespace(
        scheduled_new_reqs=[
            SimpleNamespace(req_id="s", block_ids=([42],), num_computed_tokens=0),
            SimpleNamespace(req_id="l", block_ids=([42, 43],), num_computed_tokens=128),
        ],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[], new_block_ids=[], num_computed_tokens=[]),
        num_scheduled_tokens={"s": 128, "l": 128},
    )
    assert cache.plan(output) == [(42, 1, 0, 128), (43, 2, 0, 128)]
    assert cache.export("s", ([42],), 128)[1] == [1]
    assert cache.export("l", ([42, 43],), 256)[1] == [1, 2]
    cache.release("s")
    assert cache.can_admit(128) and not cache.can_admit(129)
    cache.release("l")
    assert cache.can_admit(256)


def test_wire_cache_keeps_native_block_ids_and_pins_compact_slots_until_release():
    cache = WireCache(capacity=2)  # One usable slot and the reserved null page.
    request = SimpleNamespace(request_id="r", num_prompt_tokens=128, block_hashes=[b"prefix"])
    output = SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id="r", block_ids=([42],), num_computed_tokens=0)],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[], new_block_ids=[], num_computed_tokens=[]),
        num_scheduled_tokens={"r": 128},
    )
    cache.admit(request)
    assert cache.plan(output) == [(42, 1, 0, 128)]
    assert cache.export("r", ([42],), 128) == ([42], [1])
    assert not cache.can_admit(128)
    cache.release("r")
    assert cache.can_admit(128)
    cache.admit(request)
    assert cache.plan(output) == []  # Reuse the complete page without packing it again.


def test_layerwise_restore_repacks_prefix_when_native_block_changes():
    cache = WireCache(capacity=5)
    for rid, source, hit, expected_rows in (("cold", 42, 0, 129), ("restored", 73, 128, 129), ("reuse", 73, 128, 1)):
        cache.admit(SimpleNamespace(request_id=rid, num_prompt_tokens=129, block_hashes=[b"same-prefix"]))
        ids = ([source, 90],)
        output = SimpleNamespace(
            scheduled_new_reqs=[SimpleNamespace(req_id=rid, block_ids=ids, num_computed_tokens=hit)],
            scheduled_cached_reqs=SimpleNamespace(req_ids=[], new_block_ids=[], num_computed_tokens=[]),
            num_scheduled_tokens={rid: 129 - hit},
        )
        plan = cache.plan(output)
        assert sum(end - start for _, _, start, end in plan) == expected_rows
        assert cache.export(rid, ids, 129)[0] == ids[0]
        cache.release(rid)


@pytest.mark.parametrize("pending_ack", [False, True])
def test_wire_reset_invalidates_prefix_without_recycling_inflight_slots(pending_ack):
    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiConnector

    from vllm_ascend.models.minimax_m3.fp8_wire_connector import MooncakeConnectorV2

    producer = object.__new__(MooncakeConnectorV2)
    producer.connector_scheduler = Mock()
    producer.cache = cache = WireCache(5)

    def publish(rid):
        cache.admit(SimpleNamespace(request_id=rid, num_prompt_tokens=129, block_hashes=[b"same-prefix"]))
        ids = ([42, 43],)
        plan = cache.plan(
            SimpleNamespace(
                scheduled_new_reqs=[SimpleNamespace(req_id=rid, block_ids=ids, num_computed_tokens=0)],
                scheduled_cached_reqs=SimpleNamespace(req_ids=[], new_block_ids=[], num_computed_tokens=[]),
                num_scheduled_tokens={rid: 129},
            )
        )
        return cache.export(rid, ids, 129)[1], sum(end - start for _, _, start, end in plan)

    old, packed = publish("old")
    assert packed == 129
    if not pending_ack:
        cache.release("old")
    multi = object.__new__(MultiConnector)
    multi._connectors = [producer]
    assert multi.reset_cache()
    new, packed = publish("new")
    assert packed == 129
    if pending_ack:
        assert set(old).isdisjoint(new)
        assert not cache.can_admit(1)
        cache.release("old")
    cache.release("new")
    assert cache.can_admit(512)
    assert publish("repeat")[1] == 1


@pytest.mark.parametrize("stacked", [False, True])
def test_compact_views_follow_layer_cache_lifetime(stacked):
    from vllm.v1.worker.utils import clear_layer_kv_caches

    layer = MiniMaxM3SparseAttention.__new__(MiniMaxM3SparseAttention)
    torch.nn.Module.__init__(layer)

    def bind():
        cache = torch.empty((2, 2, 128, 2, 80), dtype=torch.float8_e4m3fn)
        layer.kv_cache = cache if stacked else list(cache.unbind())
        views = minimax_m3.cached_compact_a8c4_cache_views(layer, layer.kv_cache)
        assert views is minimax_m3.cached_compact_a8c4_cache_views(layer, layer.kv_cache)
        # Each page stores both heads' codes followed by both heads' BF16 scales.
        for plane, (codes, scales) in zip(cache, views, strict=True):
            assert codes.data_ptr() == plane.data_ptr()
            page = plane[1].data_ptr()
            assert codes[1, 1, 0].data_ptr() == page + 128 * 64
            assert scales[1, 1, 0].data_ptr() == page + 2 * 128 * 64 + 128 * 16
        return weakref.ref(cache.untyped_storage())

    first = bind()
    assert first() is not None
    second = bind()
    assert first() is None
    clear_layer_kv_caches([layer])
    assert second() is None


@pytest.mark.parametrize("split_heads", [False, True])
def test_wire_registration_advertises_compact_buffers_only_for_selected_layers(split_heads):
    from vllm_ascend.models.minimax_m3 import fp8_wire

    capacity = 4
    storage = torch.empty(fp8_wire.wire_shape(capacity), dtype=torch.uint8)
    buffer = MagicMock(shape=storage.shape, dtype=storage.dtype)
    buffer.device.type = "npu"
    buffer.__getitem__.side_effect = storage.__getitem__
    worker = Mock(block_size=128)
    worker.kv_cache_config.kv_cache_groups = [object()]
    worker.kv_cache_config.num_blocks = 17
    worker.vllm_config.compilation_config.static_forward_context = {"middle": SimpleNamespace(c4_wire=buffer)}
    native = [
        SimpleNamespace(shape=(17, 128, 1, 128), dtype=torch.float8_e4m3fn, device=buffer.device) for _ in range(2)
    ]
    caches = {"outer": object(), "middle": native, "indexer": object()}
    with patch.object(torch.npu, "Stream"):
        writer, view = fp8_wire.WireWriter.prepare(worker, capacity, caches)
    assert caches["middle"] is native
    assert view["outer"] is caches["outer"] and view["indexer"] is caches["indexer"]
    key, value = view["middle"]
    assert key.shape == value.shape == (capacity, 128, 1, 80)
    assert key.data_ptr() == storage.data_ptr()
    assert value.data_ptr() == key.data_ptr() + key[0].nbytes
    assert key.stride(0) == value.stride(0) == 2 * key[0].nbytes

    if split_heads:
        view = fp8_wire.head_transfer_views(worker, view)
        assert [t.data_ptr() - storage.data_ptr() for t in view["middle"]] == [0, 8192, 10240, 18432]
    components = view["middle"]
    metadata = SimpleNamespace(
        layer_names=["outer", "middle"],
        group_indices=[0, 0],
        block_size_scales=[[1, 1], [0] * len(components)],
        block_lens=[[16384, 16384], [t[0].nbytes for t in components]],
        block_strides=[[16384, 16384], [t.stride(0) * t.element_size() for t in components]],
    )
    writer.finalize_layout(metadata, split_heads=split_heads)
    assert metadata.group_indices == [0, 1]
    assert metadata.block_size_scales == [[1, 1], [1] * len(components)]
    metadata.block_strides[1] = [10240] * len(components)  # Reject the old planar stride.
    with pytest.raises(ValueError, match="incompatible transfer page"):
        writer.finalize_layout(metadata, split_heads=split_heads)


def test_store_completion_does_not_release_pending_pull_pages():
    from vllm_ascend.models.minimax_m3.fp8_wire_connector import MooncakeConnectorV2

    producer = object.__new__(MooncakeConnectorV2)
    producer.cache = WireCache(3)
    producer.connector_scheduler = Mock()
    for rid in ("pull", "store"):
        producer.cache.admit(SimpleNamespace(request_id=rid, num_prompt_tokens=128))
    output = SimpleNamespace(finished_sending={"store"})

    def complete_pull(result):
        result.finished_sending = {"pull"}

    producer.connector_scheduler.update_connector_output.side_effect = complete_pull
    producer.update_connector_output(output)
    assert set(producer.cache.live) == {"store"}
    assert output.finished_sending == {"pull", "store"}


def make_layer():
    norm = SimpleNamespace(variance_epsilon=1e-6, weight=torch.zeros(128))
    return SimpleNamespace(
        main_kv_cache_format="native",
        _tile_qk=False,
        use_dspark=False,
        kv_cache_torch_dtype=torch.bfloat16,
        indexer=SimpleNamespace(impl=SimpleNamespace(use_mxfp4=False)),
        indexer_proj=None,
        head_dim=128,
        idx_head_dim=128,
        rotary_emb=SimpleNamespace(is_neox_style=True, rotary_dim=64),
        q_norm=norm,
        k_norm=norm,
        index_q_norm=norm,
        index_k_norm=norm,
    )


@pytest.mark.parametrize(
    "unsupported",
    [None, "dtype", "cpu", "positions", "heads", "rope", "eps", "triton", "large_batch", "cache_dtype"],
)
@pytest.mark.parametrize("use_dspark", [False, True])
@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.float8_e4m3fn, torch.int8])
def test_fusion_guard(unsupported, use_dspark, cache_dtype):
    layer = make_layer()
    layer.use_dspark = use_dspark
    layer.kv_cache_torch_dtype = cache_dtype
    hidden = SimpleNamespace(device=SimpleNamespace(type="npu"), dtype=torch.bfloat16, shape=(4, 128))
    positions = torch.zeros(4, dtype=torch.int64)
    if unsupported == "dtype":
        hidden.dtype = torch.float16
    elif unsupported == "cpu":
        hidden.device.type = "cpu"
    elif unsupported == "positions":
        positions = positions.view(2, 2)
    elif unsupported == "heads":
        layer.idx_head_dim = 64
    elif unsupported == "rope":
        layer.rotary_emb.is_neox_style = False
    elif unsupported == "eps":
        layer.k_norm = SimpleNamespace(variance_epsilon=1e-5)
    elif unsupported == "large_batch":
        hidden.shape = (262145, 128)
    elif unsupported == "cache_dtype":
        layer.kv_cache_torch_dtype = torch.float8_e5m2
    with patch("vllm_ascend.models.minimax_m3.minimax_m3.HAS_TRITON", unsupported != "triton"):
        assert MiniMaxM3SparseAttention._can_fuse_sparse_prepare(layer, positions, hidden) == (unsupported is None)


def test_fused_forward_skips_materialized_prepare_and_insert():
    hidden = torch.randn(4, 128, dtype=torch.bfloat16)
    qkv = torch.randn(4, 1536, dtype=torch.bfloat16)
    positions = torch.arange(4)
    layer = SimpleNamespace(
        _can_fuse_sparse_prepare=Mock(return_value=True),
        qkv_proj=Mock(return_value=(qkv, None)),
        indexer_proj=None,
        _sparse_prepare=Mock(side_effect=AssertionError("separate prepare must not run")),
        q_size=1024,
        layer_name="layers.0.attn",
        o_proj=Mock(side_effect=lambda x: (x, None)),
    )
    with patch.object(torch.ops.vllm, "minimax_m3_fused_sparse_forward") as fused:
        output = MiniMaxM3SparseAttention.forward(layer, positions, hidden)
    layer.qkv_proj.assert_called_once_with(hidden)
    fused.assert_called_once_with(qkv, positions, output, layer.layer_name, None)
    assert output.shape == (4, 1024) and output.dtype == hidden.dtype
    layer._sparse_prepare.assert_not_called()


@pytest.mark.parametrize(
    "tokens, supported",
    [
        (512, True),
        (513, True),
        (8192, True),
        (32768, True),
        (65536, True),
        (131072, True),
        (262144, True),
        (262145, False),
    ],
)
def test_fusion_token_limit(tokens, supported):
    hidden = SimpleNamespace(device=SimpleNamespace(type="npu"), dtype=torch.bfloat16, shape=(tokens, 128))
    with patch("vllm_ascend.models.minimax_m3.minimax_m3.HAS_TRITON", True):
        assert (
            MiniMaxM3SparseAttention._can_fuse_sparse_prepare(make_layer(), torch.arange(tokens), hidden) == supported
        )


def test_separate_index_projection_uses_fusion_without_concatenation():
    hidden = torch.randn(4, 128, dtype=torch.bfloat16)
    qkv = torch.randn(4, 1280, dtype=torch.bfloat16)
    index_qk = torch.randn(4, 256, dtype=torch.bfloat16)
    positions = torch.arange(4)
    layer = SimpleNamespace(
        _can_fuse_sparse_prepare=Mock(return_value=True),
        qkv_proj=Mock(return_value=(qkv, None)),
        indexer_proj=Mock(return_value=(index_qk, None)),
        q_size=1024,
        layer_name="layers.0.attn",
        o_proj=Mock(side_effect=lambda x: (x, None)),
    )
    with (
        patch.object(torch.ops.vllm, "minimax_m3_fused_sparse_forward") as fused,
        patch("torch.cat", side_effect=AssertionError("projections must not be concatenated")),
    ):
        output = MiniMaxM3SparseAttention.forward(layer, positions, hidden)
    layer.indexer_proj.assert_called_once_with(hidden)
    fused.assert_called_once_with(qkv, positions, output, layer.layer_name, index_qk)

    guard_layer = make_layer()
    guard_layer.indexer_proj = layer.indexer_proj
    hidden_meta = SimpleNamespace(device=SimpleNamespace(type="npu"), dtype=torch.bfloat16, shape=(4, 128))
    with patch("vllm_ascend.models.minimax_m3.minimax_m3.HAS_TRITON", True):
        assert MiniMaxM3SparseAttention._can_fuse_sparse_prepare(guard_layer, positions, hidden_meta)


def test_fused_op_dummy_does_not_touch_cache():
    output = torch.ones(4, 1024)
    context = SimpleNamespace(attn_metadata=None, no_compile_layers={})
    with patch("vllm_ascend.models.minimax_m3.msa_m3.get_forward_context", return_value=context):
        minimax_m3_fused_sparse_forward(torch.empty(4, 1536), torch.arange(4), output, "missing")
    assert torch.count_nonzero(output) == 0


def test_fused_op_routes_to_layer_and_fake_has_no_side_effects():
    layer = SimpleNamespace(_run_fused_sparse_attention=Mock())
    context = SimpleNamespace(attn_metadata={}, no_compile_layers={"layer": layer})
    qkv, positions, output = torch.empty(4, 1536), torch.arange(4), torch.ones(4, 1024)
    with patch("vllm_ascend.models.minimax_m3.msa_m3.get_forward_context", return_value=context):
        minimax_m3_fused_sparse_forward(qkv, positions, output, "layer")
        minimax_m3_fused_sparse_forward_fake(qkv, positions, output, "layer")
    layer._run_fused_sparse_attention.assert_called_once_with(qkv, positions, output, None)
    assert torch.all(output == 1)


@pytest.mark.parametrize(
    "use_dspark,prefills,decodes,tiled,int8_heads",
    [
        (False, 0, 3, False, 0),
        (True, 0, 3, False, 0),
        (False, 1, 0, True, 0),
        (False, 1, 1, False, 0),
        (True, 0, 3, False, 4),
        (False, 1, 0, True, 2),
    ],
)
def test_fused_cache_insert_precedes_indexer_and_attention(use_dspark, prefills, decodes, tiled, int8_heads):
    layer = make_layer()
    layer._tile_qk = True
    layer.use_dspark = use_dspark
    layer.layer_name = "main"
    layer.num_heads, layer.num_kv_heads, layer.num_idx_heads = 16, 1, 1
    layer.kv_cache = torch.empty(2, 4, 16, 1, 128)
    if int8_heads:
        layer.num_kv_heads = int8_heads
        layer.int8_v_scale = torch.ones(int8_heads, 128)
        pages = torch.zeros(4, 2, int8_heads, 128, 128, dtype=torch.int8)
        layer.kv_cache = (*pages.unbind(1), torch.ones(4, int8_heads, 128, 1))
    index_cache = torch.empty(4, 16, 128)
    order = []

    def run_indexer(query):
        order.append("index")
        return "topk"

    layer.indexer = Mock(side_effect=run_indexer)
    layer.indexer.impl = SimpleNamespace(use_mxfp4=False)
    layer.indexer.index_cache = SimpleNamespace(prefix="index", kv_cache=[index_cache])
    layer.impl = SimpleNamespace(forward=Mock(side_effect=lambda *args: order.append("attention")))
    layer._insert_kv = Mock(side_effect=AssertionError("duplicate cache insertion"))
    layer.rotary_emb.cos_sin_cache = torch.empty(32, 64)
    main_slots, index_slots = torch.tensor([3, -1, 8]), torch.tensor([7, 2, -1])
    context = SimpleNamespace(
        attn_metadata={
            "main": SimpleNamespace(
                slot_mapping=main_slots, num_actual_tokens=3, num_prefills=prefills, num_decodes=decodes
            ),
            "index": SimpleNamespace(slot_mapping=index_slots),
        }
    )
    q, iq = torch.empty(4, 2048), torch.empty(4, 128)

    def run_kernel(*args, **kwargs):
        order.append("insert")
        if int8_heads:
            for cache in args[7:9]:
                assert cache.shape == (4, 128, int8_heads, 128)
                cache[1, 79, 1, 3] = 37
            assert kwargs["k_scale"].shape == (4, int8_heads, 128)
        return q, iq

    kernel = Mock(side_effect=run_kernel)
    module = SimpleNamespace(minimax_qknorm_rope_cache=kernel)
    with (
        patch.dict("sys.modules", {"vllm_ascend.ops.triton.msa.minimax_qknorm_rope_cache": module}),
        patch("vllm_ascend.models.minimax_m3.minimax_m3.get_forward_context", return_value=context),
        patch(
            "vllm_ascend.models.minimax_m3.minimax_m3.wait_for_kv_layer_from_connector",
            side_effect=lambda name: order.append("wait"),
        ),
        patch(
            "vllm_ascend.models.minimax_m3.minimax_m3.maybe_save_kv_layer_to_connector",
            side_effect=lambda name, cache: order.append("save"),
        ),
    ):
        MiniMaxM3SparseAttention._run_fused_sparse_attention(layer, torch.empty(4, 2560), torch.arange(4), q)
    assert order == ["wait", "insert", "index", "attention", "save"]
    if int8_heads:
        for cache in layer.kv_cache[:2]:
            assert cache[1, 1, 79, 3] == 37
            assert cache.count_nonzero() == 1
    assert kernel.call_args.args[10] is main_slots
    assert kernel.call_args.args[11] is index_slots
    assert kernel.call_args.args[12] == 3
    assert kernel.call_args.kwargs["query_fp8"] is False
    assert kernel.call_args.kwargs["tile_prefill"] is tiled
    assert kernel.call_args.kwargs["tile_decode"] is (prefills == 0 and decodes > 0)
    layer._insert_kv.assert_not_called()


@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("num_prefills", [0, 1])
@pytest.mark.parametrize("index_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("use_union", [False, True])
def test_fused_query_precision_follows_actual_cache_and_consumer(cache_dtype, num_prefills, index_dtype, use_union):
    layer = make_layer()
    layer.layer_name = "main"
    layer.num_heads, layer.num_kv_heads, layer.num_idx_heads = 8, 1, 1
    layer.kv_cache = (
        torch.empty(2, 16, 1, 128, dtype=cache_dtype),
        torch.empty(2, 16, 1, 128, dtype=cache_dtype),
    )
    layer.rotary_emb.cos_sin_cache = torch.empty(32, 64)
    layer.indexer = Mock(return_value="topk")
    layer.indexer.impl = SimpleNamespace(use_mxfp4=False)
    layer.indexer.index_cache = SimpleNamespace(prefix="index", kv_cache=[torch.empty(2, 16, 128, dtype=index_dtype)])
    layer.impl = SimpleNamespace(forward=Mock(), use_union_attention=use_union)
    slots = torch.arange(4)
    context = SimpleNamespace(
        attn_metadata={
            "main": SimpleNamespace(slot_mapping=slots, num_actual_tokens=4, num_prefills=num_prefills),
            "index": SimpleNamespace(slot_mapping=slots),
        }
    )
    query_fp8 = cache_dtype == torch.float8_e4m3fn and (num_prefills == 0 or use_union)
    query = torch.empty(4, 1024, dtype=torch.float8_e4m3fn if query_fp8 else torch.bfloat16)
    index_query = torch.empty(4, 128, dtype=index_dtype)
    kernel = Mock(return_value=(query, index_query))
    with (
        patch.dict(
            "sys.modules",
            {"vllm_ascend.ops.triton.msa.minimax_qknorm_rope_cache": SimpleNamespace(minimax_qknorm_rope_cache=kernel)},
        ),
        patch("vllm_ascend.models.minimax_m3.minimax_m3.get_forward_context", return_value=context),
    ):
        output = torch.empty(4, 1024, dtype=torch.bfloat16)
        MiniMaxM3SparseAttention._run_fused_sparse_attention(
            layer, torch.empty(4, 1536, dtype=torch.bfloat16), slots, output
        )
    assert kernel.call_args.kwargs["has_prefill"] == (num_prefills > 0)
    assert kernel.call_args.kwargs["query_fp8"] == query_fp8
    layer.indexer.assert_called_once_with(index_query)
    assert layer.impl.forward.call_args.args[1] is query
    assert layer.impl.forward.call_args.args[-1] is output


@pytest.mark.parametrize(
    "kv_heads,index_heads,prefill,tokens,actual,index_actual,fused",
    [
        (1, 1, True, 4095, 4095, 4095, True),  # below the old prefill threshold
        (1, 1, True, 4096, 4095, 4095, True),  # padded prefill
        (4, 4, True, 128, 128, 128, True),  # BF16 query for non-Union attention
        (2, 4, False, 64, 61, 61, True),  # replicated index queries
        (4, 4, False, 88, 88, 87, False),  # different valid ranges require separate insertion
    ],
)
def test_mxfp4_index_dispatch(kv_heads, index_heads, prefill, tokens, actual, index_actual, fused):
    layer = make_layer()
    layer.layer_name = "main"
    layer.num_heads, layer.num_kv_heads, layer.num_idx_heads = 16 * kv_heads, kv_heads, index_heads
    pages = (tokens + 127) // 128
    layer.kv_cache = (torch.empty(pages, 128, kv_heads, 128, dtype=torch.float8_e4m3fn),) * 2
    layer.rotary_emb.cos_sin_cache = torch.empty(tokens, 64)
    layer.indexer = Mock(return_value="topk")
    layer.indexer.impl = SimpleNamespace(use_mxfp4=True)
    pair = torch.empty(pages, 128, 64, dtype=torch.uint8), torch.empty(pages, 128, 2, 2, dtype=torch.uint8)
    layer.indexer.index_cache = SimpleNamespace(prefix="index", kv_cache=pair)
    layer.impl = SimpleNamespace(forward=Mock(), use_union_attention=kv_heads == 1)
    slots = torch.arange(tokens)
    meta = SimpleNamespace(slot_mapping=slots, num_actual_tokens=actual, num_prefills=int(prefill))
    index_meta = SimpleNamespace(slot_mapping=slots, num_actual_tokens=index_actual)
    context = SimpleNamespace(attn_metadata={"main": meta, "index": index_meta})
    iq = torch.empty(tokens, index_heads * (64 if fused else 128), dtype=torch.uint8 if fused else torch.bfloat16)
    kernel = Mock(return_value=(torch.empty(1), iq))
    inserts_at_save = []
    with (
        patch.dict(
            "sys.modules",
            {"vllm_ascend.ops.triton.msa.minimax_qknorm_rope_cache": SimpleNamespace(minimax_qknorm_rope_cache=kernel)},
        ),
        patch.object(minimax_m3, "get_forward_context", return_value=context),
        patch.object(minimax_m3, "pack_mxfp4_query_and_insert_cache") as native,
        patch.object(minimax_m3, "attention_transfer_window") as window,
    ):
        # The last local layer may start saving its index cache on window entry.
        window.return_value.__enter__.side_effect = lambda: inserts_at_save.append(native.call_count)
        MiniMaxM3SparseAttention._run_fused_sparse_attention(layer, torch.empty(tokens, 1), slots, torch.empty(1))
    assert inserts_at_save == [0 if fused else 1]
    scales = kernel.call_args.kwargs["mxfp4_scales"]
    if fused:
        native.assert_not_called()
        assert kernel.call_args.args[9] is pair[0] and kernel.call_args.kwargs["index_key_out"] is None
        data, query_scale = layer.indexer.call_args.args[1]
        assert data.data_ptr() == iq.data_ptr() and data.shape == (actual, index_heads, 64)
        assert query_scale.shape == (actual, index_heads, 4) and query_scale.data_ptr() == scales[0].data_ptr()
        assert scales[1].data_ptr() == pair[1].data_ptr()
        assert kernel.call_args.kwargs["query_fp8"] == (not prefill or kv_heads == 1)
    else:
        assert scales is None
        native.assert_called_once()
        assert native.call_args.args[-1].numel() == index_actual
