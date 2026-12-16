# SPDX-License-Identifier: Apache-2.0
"""Prepare fixed staging in SFA while leaving shared worker and engine code unchanged."""

from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pytest

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import base_worker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_sfa import staging
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_sfa import worker as sfa_worker
from vllm_ascend.distributed.kv_transfer.utils import mooncake_transfer_engine
from vllm_ascend.distributed.kv_transfer.utils.mooncake_transfer_engine import GlobalTE

STAGING_ADDRESS = 0x100000000
STAGING_BYTES = 32 << 20


def make_worker(monkeypatch, *, sparse=True, hot_regions=((0x3000, 128),)):
    shared = GlobalTE()
    native = MagicMock()
    native.register_memory.return_value = 0
    shared.transfer_engine = native
    monkeypatch.setattr(base_worker, "global_te", shared)
    monkeypatch.setattr(sfa_worker, "global_te", shared)
    reader = SimpleNamespace(
        get_register_region=lambda: (STAGING_ADDRESS, STAGING_BYTES),
        _ensure_dsa_pd_mooncake_staging_tensor=MagicMock(),
    )
    factory = MagicMock(return_value=reader)
    monkeypatch.setattr(sfa_worker, "MooncakeSFAStagingReader", factory)
    worker = sfa_worker.MooncakeSFAConnectorWorker.__new__(sfa_worker.MooncakeSFAConnectorWorker)
    worker.engine = native
    worker._get_sfa_staging_block_lens = MagicMock(return_value=[[128]])
    worker._sfa_host_kv = (
        SimpleNamespace(
            main_group_id=0,
            registry=SimpleNamespace(get_register_location=lambda ptr, size: "cpu" if ptr == 0x5000 else "npu"),
            device_register_regions=lambda: list(hot_regions),
        )
        if sparse
        else None
    )
    return worker, shared, native, reader, factory


def test_staging_and_device_kv_share_the_first_registration(monkeypatch):
    worker, shared, native, reader, factory = make_worker(monkeypatch)
    layout = [[128]]
    worker._register_transfer_buffers([0x1000, 0x5000], [256, 512])
    assert worker._sfa_staging_reader is reader
    factory.assert_called_once_with(native, worker._sfa_host_kv, layout)
    expected = [(0x1000, 256), (0x3000, 128), (STAGING_ADDRESS, STAGING_BYTES)]
    assert shared.registered_buffers == expected
    assert native.register_memory.call_args_list == [call(*region) for region in expected]


def test_non_sfa_worker_never_constructs_staging(monkeypatch):
    worker, shared, native, _reader, factory = make_worker(monkeypatch, sparse=False)
    worker._register_transfer_buffers([0x1000], [256])
    factory.assert_not_called()
    worker._get_sfa_staging_block_lens.assert_not_called()
    assert shared.registered_buffers == [(0x1000, 256)]
    native.register_memory.assert_called_once_with(0x1000, 256)


def test_receiving_thread_reuses_the_prepared_reader(monkeypatch):
    worker, _shared, _native, reader, factory = make_worker(monkeypatch)
    worker._register_transfer_buffers([0x1000], [256])
    worker.xfer_handshake_metadata = MagicMock(spec=sfa_worker.MooncakeTransferMetadata, block_lens=[[256]])
    worker._build_recving_thread = MagicMock()
    ready = object()
    thread = worker._create_recving_thread(ready)
    worker._build_recving_thread.assert_called_once_with(
        sfa_worker.MooncakeSFAPullRecvingThread, ready, staging_reader=reader
    )
    assert factory.call_count == 1
    assert reader.block_len_per_addr == [[256]]
    reader._ensure_dsa_pd_mooncake_staging_tensor.assert_called_once_with()
    thread.start.assert_not_called()


def test_receiving_thread_requires_successful_registration(monkeypatch):
    worker, _shared, _native, _reader, _factory = make_worker(monkeypatch)
    worker.xfer_handshake_metadata = MagicMock(spec=sfa_worker.MooncakeTransferMetadata)
    worker._build_recving_thread = MagicMock()
    with pytest.raises(RuntimeError, match="registered before creating"):
        worker._create_recving_thread(object())
    worker._build_recving_thread.assert_not_called()


def test_registration_failure_preserves_the_staging_owner(monkeypatch):
    worker, shared, native, reader, _factory = make_worker(monkeypatch)
    native.register_memory.return_value = -7
    with pytest.raises(RuntimeError, match="registration failed"):
        worker._register_transfer_buffers([0x1000], [256])
    assert not shared.registered_buffers
    assert worker._sfa_staging_reader is reader


def test_sfa_rejects_an_engine_registered_by_another_caller(monkeypatch):
    worker, shared, native, _reader, _factory = make_worker(monkeypatch)
    shared.register_buffer([0x9000], [64])
    with pytest.raises(RuntimeError, match="first engine registration"):
        worker._register_transfer_buffers([0x1000], [256])
    native.register_memory.assert_called_once_with(0x9000, 64)
    assert shared.registered_buffers == [(0x9000, 64)]


def test_sfa_rejects_overlapping_plans_before_native_registration(monkeypatch):
    worker, _shared, native, _reader, _factory = make_worker(monkeypatch)
    with pytest.raises(ValueError, match="regions overlap"):
        worker._register_transfer_buffers([STAGING_ADDRESS + 128], [256])
    native.register_memory.assert_not_called()


@pytest.mark.parametrize("device_count", [255, 256])
def test_sfa_limit_includes_the_staging_region(monkeypatch, device_count):
    worker, shared, native, _reader, _factory = make_worker(monkeypatch, hot_regions=())
    ptrs = [0x10000 + index * 4096 for index in range(device_count)]
    if device_count == 256:
        with pytest.raises(RuntimeError, match="per-process limit"):
            worker._register_transfer_buffers(ptrs, [128] * device_count)
        native.register_memory.assert_not_called()
        assert not shared.registered_buffers
    else:
        worker._register_transfer_buffers(ptrs, [128] * device_count)
        assert len(shared.registered_buffers) == 256


def test_sfa_allocation_failure_does_not_register_any_buffer(monkeypatch):
    worker, shared, native, _reader, factory = make_worker(monkeypatch)
    factory.side_effect = RuntimeError("allocation failed")
    with pytest.raises(RuntimeError, match="allocation failed"):
        worker._register_transfer_buffers([0x1000], [256])
    native.register_memory.assert_not_called()
    assert not shared.registered_buffers


def test_sfa_cannot_replace_a_prepared_staging_owner(monkeypatch):
    worker, _shared, _native, reader, factory = make_worker(monkeypatch)
    worker._register_transfer_buffers([0x1000], [256])
    with pytest.raises(RuntimeError, match="already initialized"):
        worker._register_transfer_buffers([0x1000], [256])
    assert worker._sfa_staging_reader is reader
    assert factory.call_count == 1


def test_reader_allocates_once_without_registering(monkeypatch):
    register = MagicMock(side_effect=AssertionError("reader must not register buffers"))
    monkeypatch.setattr(mooncake_transfer_engine.global_te, "register_buffer", register)
    monkeypatch.setattr(staging.torch.npu, "Stream", MagicMock())
    reader = staging.MooncakeSFAStagingReader.__new__(staging.MooncakeSFAStagingReader)
    reader.block_len_per_addr = [[128]]
    reader._get_dsa_pd_mooncake_staging_device = lambda: "cpu"
    reader._init_dsa_pd_mooncake_staging()
    tensor = reader._dsa_pd_mooncake_staging_tensor
    assert tensor.data_ptr() % (2 << 20) == 0
    assert reader.get_register_region() == (tensor.data_ptr(), STAGING_BYTES)
    monkeypatch.setattr(staging.torch, "empty", MagicMock(side_effect=AssertionError("late allocation")))
    assert reader._ensure_dsa_pd_mooncake_staging_tensor() is tensor
    reader.block_len_per_addr = [[4 << 20]]
    with pytest.raises(RuntimeError, match="capacity is fixed"):
        reader._ensure_dsa_pd_mooncake_staging_tensor()
    assert reader._dsa_pd_mooncake_staging_tensor is tensor
    register.assert_not_called()


@pytest.mark.parametrize("kind,expected", [("plain", 2048), ("mla", 1536), ("indexer", 2048)])
def test_private_sfa_sizing_reuses_layout_helpers(monkeypatch, kind, expected):
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

    worker = sfa_worker.MooncakeSFAConnectorWorker.__new__(sfa_worker.MooncakeSFAConnectorWorker)
    cache = SimpleNamespace(shape=(4, 128, 8), element_size=lambda: 2)
    spec = (
        MagicMock(spec=sfa_worker.MLAAttentionSpec)
        if kind == "mla"
        else MagicMock(spec=sfa_worker.AscendSFAIndexerCacheSpec)
        if kind == "indexer"
        else object()
    )
    worker.pcp_rank = worker.tp_rank = 0
    worker.tp_size = 1
    worker.layer_name_to_spec_index = {"local": 0, "foreign": 0}
    worker.layer_name_to_group_index = {"local": 0, "foreign": 0}
    worker.kv_cache_config = SimpleNamespace(kv_cache_groups=[SimpleNamespace(manager_cls=FullAttentionManager)])
    worker.kvpp_layer_owners = {"foreign": 1}
    worker.kv_cache_specs = [spec]
    worker.kv_caches = {"local": cache, "foreign": cache}
    monkeypatch.setattr(sfa_worker, "as_kv_cache_tensors", lambda value: (value,))
    worker._get_shared_page_metadata = MagicMock(return_value=(0, 2048, 1536, (128, 8), 1))
    worker._get_transfer_block_shape = lambda _spec, value, *, is_circular=False: value.shape[1:]
    assert worker._get_sfa_staging_block_lens() == [[expected]]
    assert worker._get_shared_page_metadata.call_count == int(kind == "mla")
