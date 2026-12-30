# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for the heterogeneous materializer, adapter and handshake.

The conversion kernels themselves are NPU-only; these tests pin down address
arithmetic, staging-pool safety, adapter wiring and the scheduler handshake
branches that decide whether conversion may start at all.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

import msgspec
import pytest
import torch

from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.heterogeneous_adapter import (
    MooncakeHeterogeneousAdapter,
)
from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.staging_config import (
    DEFAULT_STAGING_BATCH_BLOCKS,
    DEFAULT_STAGING_BUFFER_COUNT,
    HeterogeneousStagingConfig,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import MooncakeTransferMetadata
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_scheduler import (
    GET_META_MSG,
    MooncakeSchedulerSendingThread,
)
from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.cache_schemas.deepseek_v4 import (
    DEEPSEEK_V4_FLASH_FP8_PACKED,
    DEEPSEEK_V4_FLASH_INT8_BF16,
)
from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.strategies.deepseek_v4_executor import (
    COMPRESSOR_STATE_ELEMENT_BYTES,
    DeepSeekV4CacheMaterializer,
    DeepSeekV4PeerPayload,
    iter_block_token_spans,
    state_transfer_span,
)
from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.transfer_contract import (
    LAYOUT_METADATA_VERSION,
    KVCacheTensorLayout,
    LayoutOffer,
    WorkerLayout,
)


class _Engine:
    def __init__(self, ret: int = 0) -> None:
        self.ret = ret
        self.calls: list[tuple] = []

    def batch_transfer_sync_read(self, session_id, local_addrs, remote_addrs, lengths) -> int:
        self.calls.append((session_id, list(local_addrs), list(remote_addrs), list(lengths)))
        return self.ret


def _staging(count: int = 1, size: int = 1 << 20) -> list[torch.Tensor]:
    return [torch.empty(size, dtype=torch.uint8) for _ in range(count)]


# --------------------------------------------------------------------------- #
# Address and block-span arithmetic
# --------------------------------------------------------------------------- #


def test_state_transfer_span_preserves_padded_page_stride():
    state = torch.empty(2, 4, 8, dtype=torch.float32)
    layout = KVCacheTensorLayout("state", 0, 64, [2, 4, 8], [32, 8, 1], "torch.float32", [0], 0)

    local_addr, remote_addr, length = state_transfer_span(
        layout,
        state,
        remote_base=1000,
        remote_block=1,
        remote_offset=1,
        local_block=0,
        local_offset=2,
        token_count=2,
    )

    assert remote_addr == 1000 + 64 + (1 * 32 + 1 * 8) * COMPRESSOR_STATE_ELEMENT_BYTES
    assert local_addr == state.data_ptr() + 2 * 8 * COMPRESSOR_STATE_ELEMENT_BYTES
    assert length == 2 * 8 * COMPRESSOR_STATE_ELEMENT_BYTES


def test_state_transfer_span_rejects_dtype_contiguity_and_bounds():
    state = torch.empty(2, 4, 8, dtype=torch.float32)
    layout = KVCacheTensorLayout("state", 0, 0, [2, 4, 8], [32, 8, 1], "torch.float32", [0], 0)

    with pytest.raises(RuntimeError, match="dtype"):
        state_transfer_span(layout, state.half(), 0, 0, 0, 0, 0, 1)
    with pytest.raises(RuntimeError, match="Non-contiguous"):
        state_transfer_span(msgspec.structs.replace(layout, stride=[32, 16, 1]), state, 0, 0, 0, 0, 0, 1)
    with pytest.raises(RuntimeError, match="out of bounds"):
        state_transfer_span(layout, state, 0, 0, 0, 0, 0, 5)


def test_iter_block_token_spans_maps_head_aligned_token_stream():
    spans = list(iter_block_token_spans([10, 11], [20, 21, 22, 23], remote_block_size=32, local_block_size=16))

    assert spans == [
        (10, 0, 20, 0, 16),
        (10, 16, 21, 0, 16),
        (11, 0, 22, 0, 16),
        (11, 16, 23, 0, 16),
    ]


def test_iter_block_token_spans_rejects_invalid_block_sizes():
    with pytest.raises(ValueError, match="must be positive"):
        list(iter_block_token_spans([1], [1], remote_block_size=0, local_block_size=16))


# --------------------------------------------------------------------------- #
# Materializer paths
# --------------------------------------------------------------------------- #


def test_materializer_direct_bf16_path_reads_remote_rows():
    local = torch.empty(2, 4, 512, dtype=torch.bfloat16)
    layout = KVCacheTensorLayout("layer.k_cache", 0, 0, [2, 4, 512], [2048, 512, 1], "torch.bfloat16", [0], 0)
    engine = _Engine()
    materializer = DeepSeekV4CacheMaterializer(engine, {"layer.k_cache": local}, [4], _staging())
    peer = DeepSeekV4PeerPayload([0x10000], [4096], [layout], [4], 1234)

    materializer.transfer(
        {"remote_host": "1.2.3.4", "remote_block_ids": [[10]], "local_block_ids": [[20]]},
        peer,
    )

    assert len(engine.calls) == 1
    session_id, local_addrs, remote_addrs, lengths = engine.calls[0]
    assert session_id == "1.2.3.4:1234"
    assert lengths == [4 * 512 * 2]
    assert local_addrs == [local.data_ptr() + 20 * 2048 * 2]
    assert remote_addrs == [0x10000 + 10 * 4096]


def test_materializer_transfers_fp32_compressor_state_rows():
    state = torch.empty(2, 2, 8, dtype=torch.float32)
    layout = KVCacheTensorLayout("state", 0, 0, [2, 2, 8], [16, 8, 1], "torch.float32", [0], 0)
    engine = _Engine()
    materializer = DeepSeekV4CacheMaterializer(engine, {"state": state}, [2], _staging())
    peer = DeepSeekV4PeerPayload([0x20000], [64], [layout], [2], 1234)

    materializer.transfer(
        {"remote_host": "1.2.3.4", "remote_block_ids": [[1]], "local_block_ids": [[1]]},
        peer,
    )

    _, _, remote_addrs, lengths = engine.calls[0]
    assert lengths == [2 * 8 * COMPRESSOR_STATE_ELEMENT_BYTES]
    assert remote_addrs == [0x20000 + 1 * 64]


def test_materializer_releases_staging_buffer_when_read_fails():
    local = torch.empty(2, 4, 608, dtype=torch.float8_e4m3fn)
    layout = KVCacheTensorLayout("layer.k_cache", 0, 0, [2, 4, 512], [2048, 512, 1], "torch.bfloat16", [0], 0)
    engine = _Engine(ret=-1)
    materializer = DeepSeekV4CacheMaterializer(engine, {"layer.k_cache": local}, [4], _staging())
    peer = DeepSeekV4PeerPayload([0x30000], [4096], [layout], [4], 1234)

    with pytest.raises(RuntimeError, match="Mooncake BF16 span transfer failed"):
        materializer.transfer(
            {"remote_host": "1.2.3.4", "remote_block_ids": [[10]], "local_block_ids": [[20]]},
            peer,
        )

    assert len(materializer._staging_free) == 1
    released = materializer._staging_free[0]
    assert materializer._acquire_staging_buffer() is released


def test_materializer_waits_for_unfinished_writeback_event():
    materializer = DeepSeekV4CacheMaterializer(_Engine(), {}, [4], _staging())
    buffer_state = materializer._staging_free[0]

    class _Event:
        def __init__(self) -> None:
            self.synchronized = False

        def query(self) -> bool:
            return False

        def synchronize(self) -> None:
            self.synchronized = True

    event = _Event()
    buffer_state.ready_event = event

    assert materializer._acquire_staging_buffer() is buffer_state
    assert event.synchronized
    assert buffer_state.ready_event is None


def test_materializer_rejects_ambiguous_group_layouts():
    materializer = DeepSeekV4CacheMaterializer(_Engine(), {}, [4], _staging())
    layout = KVCacheTensorLayout("layer.k_cache", 0, 0, [2, 4, 512], [2048, 512, 1], "torch.bfloat16", [0, 1], 0)
    peer = DeepSeekV4PeerPayload([0x10000], [4096], [layout], [4], 1234)

    with pytest.raises(RuntimeError, match="unambiguous per-group tensor layouts"):
        materializer.transfer({"remote_host": "h", "remote_block_ids": [[1]], "local_block_ids": [[1]]}, peer)


# --------------------------------------------------------------------------- #
# Adapter registration
# --------------------------------------------------------------------------- #


class _Strategy:
    def __init__(self, target_kind: str) -> None:
        self.target_kind = target_kind
        self.created = None
        self.workspace_calls: list[int] = []

    def workspace(self, target: WorkerLayout, batch_blocks: int) -> int:
        self.workspace_calls.append(batch_blocks)
        return 1024 * batch_blocks

    def create_converter(self, engine, caches, target, buffers, batch_blocks: int):
        self.created = (engine, caches, target, buffers, batch_blocks)
        return object()


def _adapter_config(consumer: bool) -> SimpleNamespace:
    return SimpleNamespace(
        kv_transfer_config=SimpleNamespace(is_kv_consumer=consumer),
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="deepseek_v4_flash"),
            hf_text_config=None,
        ),
    )


def _adapter_inputs():
    tensor = torch.empty(2, 4, 512, dtype=torch.bfloat16)
    cache_config = SimpleNamespace(kv_cache_groups=[SimpleNamespace(kv_cache_spec=SimpleNamespace(num_states=4))])
    return cache_config, {
        "caches": {"layer.k_cache": tensor},
        "names": ["layer.k_cache"],
        "groups": [0],
        "addresses": [[tensor.data_ptr()]],
    }


def test_adapter_consumer_allocates_staging_and_creates_converter():
    strategy = _Strategy("deepseek_v4_flash.dsa.bf16.v1")
    adapter = MooncakeHeterogeneousAdapter(strategies=(strategy,))
    cache_config, inputs = _adapter_inputs()
    regions = SimpleNamespace(ptrs=[], lengths=[])
    engine = _Engine()

    encoded = adapter.register(
        _adapter_config(consumer=True), cache_config, regions=regions, engine=engine, **inputs
    )

    layout = msgspec.msgpack.decode(encoded, type=WorkerLayout)
    assert layout.kind == "deepseek_v4_flash.dsa.bf16.v1"
    assert adapter.strategy is strategy
    assert adapter.converter is not None
    assert adapter.staging is not None
    assert regions.ptrs == [adapter.staging.registered_base_addr]
    assert regions.lengths == [adapter.staging.registered_size_bytes]
    assert strategy.created[0] is engine


def test_adapter_producer_only_publishes_layout():
    adapter = MooncakeHeterogeneousAdapter(strategies=())
    cache_config, inputs = _adapter_inputs()
    regions = SimpleNamespace(ptrs=[], lengths=[])

    encoded = adapter.register(_adapter_config(consumer=False), cache_config, regions=regions, engine=None, **inputs)

    assert msgspec.msgpack.decode(encoded, type=WorkerLayout).kind == "deepseek_v4_flash.dsa.bf16.v1"
    assert adapter.staging is None
    assert adapter.converter is None
    assert regions.ptrs == []


def test_adapter_rejects_multiple_strategies_for_one_target_kind():
    kind = "deepseek_v4_flash.dsa.bf16.v1"
    adapter = MooncakeHeterogeneousAdapter(strategies=(_Strategy(kind), _Strategy(kind)))
    cache_config, inputs = _adapter_inputs()

    with pytest.raises(ValueError, match="Multiple transfer strategies"):
        adapter.register(
            _adapter_config(consumer=True),
            cache_config,
            regions=SimpleNamespace(ptrs=[], lengths=[]),
            engine=_Engine(),
            **inputs,
        )


def test_adapter_sizes_staging_from_the_configured_pool():
    strategy = _Strategy("deepseek_v4_flash.dsa.bf16.v1")
    adapter = MooncakeHeterogeneousAdapter(
        strategies=(strategy,), staging=HeterogeneousStagingConfig(buffer_count=4, batch_blocks=32)
    )
    cache_config, inputs = _adapter_inputs()
    regions = SimpleNamespace(ptrs=[], lengths=[])

    adapter.register(_adapter_config(consumer=True), cache_config, regions=regions, engine=_Engine(), **inputs)

    assert len(adapter.staging.buffers) == 4
    assert regions.lengths == [adapter.staging.registered_size_bytes]
    # The workspace and the converter must agree on the batch size.
    assert strategy.workspace_calls == [32]
    assert strategy.created[3] == adapter.staging.buffers
    assert strategy.created[4] == 32


def test_adapter_collapses_a_single_buffer_to_one_block_per_batch():
    strategy = _Strategy("deepseek_v4_flash.dsa.bf16.v1")
    adapter = MooncakeHeterogeneousAdapter(
        strategies=(strategy,), staging=HeterogeneousStagingConfig(buffer_count=1, batch_blocks=64)
    )
    cache_config, inputs = _adapter_inputs()

    adapter.register(
        _adapter_config(consumer=True),
        cache_config,
        regions=SimpleNamespace(ptrs=[], lengths=[]),
        engine=_Engine(),
        **inputs,
    )

    assert len(adapter.staging.buffers) == 1
    assert strategy.workspace_calls == [1]
    assert strategy.created[4] == 1


# --------------------------------------------------------------------------- #
# Staging configuration
# --------------------------------------------------------------------------- #


def test_staging_config_defaults_match_the_previous_constants():
    config = HeterogeneousStagingConfig.from_extra_config(None)

    assert config == HeterogeneousStagingConfig()
    assert config.buffer_count == DEFAULT_STAGING_BUFFER_COUNT == 8
    assert config.batch_blocks == DEFAULT_STAGING_BATCH_BLOCKS == 64
    assert config.effective_batch_blocks == 64


def test_staging_config_reads_the_heterogeneous_section():
    config = HeterogeneousStagingConfig.from_extra_config(
        {"heterogeneous": {"staging_buffer_count": 4, "staging_batch_blocks": 32}}
    )

    assert (config.buffer_count, config.batch_blocks) == (4, 32)
    assert config.effective_batch_blocks == 32


def test_staging_config_accepts_the_documented_bounds():
    for buffer_count, batch_blocks in ((1, 1), (32, 512)):
        config = HeterogeneousStagingConfig.from_extra_config(
            {"heterogeneous": {"staging_buffer_count": buffer_count, "staging_batch_blocks": batch_blocks}}
        )
        assert (config.buffer_count, config.batch_blocks) == (buffer_count, batch_blocks)


@pytest.mark.parametrize(
    "section",
    [
        {"staging_buffer_count": "8"},
        {"staging_buffer_count": 8.0},
        {"staging_buffer_count": True},
        {"staging_buffer_count": 0},
        {"staging_buffer_count": -1},
        {"staging_buffer_count": 33},
        {"staging_batch_blocks": "64"},
        {"staging_batch_blocks": 64.0},
        {"staging_batch_blocks": False},
        {"staging_batch_blocks": 0},
        {"staging_batch_blocks": 513},
        {"staging_buffer_counts": 8},
    ],
)
def test_staging_config_rejects_malformed_values(section):
    with pytest.raises(ValueError):
        HeterogeneousStagingConfig.from_extra_config({"heterogeneous": section})


def test_staging_config_rejects_a_non_object_section():
    with pytest.raises(ValueError, match="must be a JSON object"):
        HeterogeneousStagingConfig.from_extra_config({"heterogeneous": 8})


def test_staging_config_single_buffer_batches_one_block():
    config = HeterogeneousStagingConfig.from_extra_config({"heterogeneous": {"staging_buffer_count": 1}})

    assert config.batch_blocks == DEFAULT_STAGING_BATCH_BLOCKS
    assert config.effective_batch_blocks == 1


def test_materializer_uses_the_batch_blocks_it_was_built_with():
    materializer = DeepSeekV4CacheMaterializer(_Engine(), {}, [4], _staging(), batch_blocks=2)

    assert materializer._batch_blocks == 2


def test_materializer_rejects_a_batch_larger_than_its_buffer():
    with pytest.raises(ValueError, match="staging buffer holds"):
        DeepSeekV4CacheMaterializer(_Engine(), {}, [4], _staging(size=4096), batch_blocks=64)


def test_materializer_rejects_a_non_positive_batch_size():
    with pytest.raises(ValueError, match="batch_blocks must be positive"):
        DeepSeekV4CacheMaterializer(_Engine(), {}, [4], _staging(), batch_blocks=0)


# --------------------------------------------------------------------------- #
# Scheduler handshake
# --------------------------------------------------------------------------- #


def _worker_layout(kind: str) -> WorkerLayout:
    return WorkerLayout(
        LAYOUT_METADATA_VERSION,
        kind,
        [4],
        {
            "layer.k_cache": [
                KVCacheTensorLayout("layer.k_cache", 0, 0, [2, 4, 128], [512, 128, 1], "torch.int8", [0], 0)
            ]
        },
    )


def _worker_metadata(engine_id: str, layout: WorkerLayout | None) -> MooncakeTransferMetadata:
    encoded = None if layout is None else msgspec.msgpack.encode(layout)
    return MooncakeTransferMetadata(
        engine_id=engine_id,
        te_rpc_port=1234,
        block_size=16,
        cp_kv_cache_interleave_size=1,
        num_blocks=2,
        layer_names=["layer.k_cache"],
        layer_dcp_sizes=[1],
        layer_block_sizes=[4],
        group_indices=[0],
        kv_caches_base_addr=[[0x1000]],
        block_strides=[[512]],
        block_lens=[[512]],
        block_shapes=[[(4, 128)]],
        block_size_scales=[[1]],
        indexer_replication_sizes=[0],
        dcp_sharded=[False],
        local_ip="127.0.0.1",
        handshake_port=1234,
        transfer_layout=encoded,
    )


def _sending_thread(metadata, tp_size: int = 1) -> MooncakeSchedulerSendingThread:
    return MooncakeSchedulerSendingThread(
        "127.0.0.1",
        0,
        "engine",
        metadata,
        tp_size,
        1,
        1,
        1,
        False,
        threading.Event(),
    )


def test_handshake_without_heterogeneous_layout_returns_plain_metadata():
    thread = _sending_thread({0: _worker_metadata("engine", None)})

    assert thread._metadata_snapshot[0] is None
    assert thread._metadata_reply((GET_META_MSG,)) == thread.encoded_metadata


def test_handshake_replies_with_negotiated_offer_and_metadata():
    producer = _worker_layout(DEEPSEEK_V4_FLASH_INT8_BF16)
    thread = _sending_thread({0: _worker_metadata("engine", producer)})
    consumer = LayoutOffer(LAYOUT_METADATA_VERSION, DEEPSEEK_V4_FLASH_FP8_PACKED)

    reply = thread._metadata_reply((GET_META_MSG, msgspec.msgpack.encode(consumer)))
    source, metadata = consumer.unwrap(reply)

    assert source == LayoutOffer(LAYOUT_METADATA_VERSION, DEEPSEEK_V4_FLASH_INT8_BF16)
    assert metadata == thread.encoded_metadata


def test_handshake_rejects_malformed_or_unregistered_requests():
    producer = _worker_layout(DEEPSEEK_V4_FLASH_INT8_BF16)
    thread = _sending_thread({0: _worker_metadata("engine", producer)})
    rejected = [b"Mooncake heterogeneous negotiation required"]

    assert msgspec.msgpack.decode(thread._metadata_reply((GET_META_MSG, b"not-a-layout"))) == rejected
    unknown = msgspec.msgpack.encode(LayoutOffer(LAYOUT_METADATA_VERSION, "unknown.layout.v1"))
    assert msgspec.msgpack.decode(thread._metadata_reply((GET_META_MSG, unknown))) == rejected
    assert msgspec.msgpack.decode(thread._metadata_reply((GET_META_MSG,))) == rejected


def test_handshake_rejects_mixed_opt_in_and_inconsistent_producer_identities():
    with pytest.raises(ValueError, match="Inconsistent heterogeneous KV opt-in"):
        _sending_thread(
            {
                0: _worker_metadata("engine", _worker_layout(DEEPSEEK_V4_FLASH_INT8_BF16)),
                1: _worker_metadata("engine", None),
            },
            tp_size=2,
        )

    with pytest.raises(ValueError, match="Inconsistent KV layout identities"):
        _sending_thread(
            {
                0: _worker_metadata("engine", _worker_layout(DEEPSEEK_V4_FLASH_INT8_BF16)),
                1: _worker_metadata("engine", _worker_layout(DEEPSEEK_V4_FLASH_FP8_PACKED)),
            },
            tp_size=2,
        )
