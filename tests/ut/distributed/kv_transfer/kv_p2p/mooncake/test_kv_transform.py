# SPDX-License-Identifier: Apache-2.0
"""Exercise both V2 worker paths with CPU pages and synchronous in-memory I/O."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

torch_npu = pytest.importorskip("torch_npu")

from vllm_ascend.attention.kv_cache_interface import AscendMLAAttentionSpec  # noqa: E402
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import (  # noqa: E402
    MooncakePullConnectorWorker,
    MooncakePullRecvingThread,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.push_worker import (  # noqa: E402
    MooncakePushConnectorWorker,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.transform import create_transform  # noqa: E402
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.transform import executor as runtime  # noqa: E402
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.transform.kv_converters import (  # noqa: E402
    TRANSFORMS,
    TurboQuantLatent,
)


def make_spec(fmt):
    spec = Mock(spec=AscendMLAAttentionSpec)
    spec.cache_sparse_sfa_c8 = fmt == "c8"
    spec.cache_sparse_sfa_turboquant = fmt == "tq4"
    spec.kv_lora_rank, spec.qk_rope_head_dim = 512, 64
    spec.store_on_host = False
    spec.block_size = 2
    return spec


def pages():
    # A gap after every physical page checks that I/O uses the advertised stride.
    latent = torch.arange(1, 9, dtype=torch.bfloat16).view(8, 1, 1, 1).expand(8, 2, 1, 512).contiguous()
    rope = torch.full((8, 2, 1, 64), 6, dtype=torch.bfloat16)
    scales = torch.full((8, 2, 1, 4), 2.0)
    c8 = torch.cat([latent.to(torch.int8), rope.view(torch.int8), scales.view(torch.int8)], dim=-1)
    return latent[::2], rope[::2], c8[::2]


def resolve(buffers, address):
    for buffer in buffers:
        offset = address - buffer.data_ptr()
        if 0 <= offset < buffer.numel():
            return buffer, offset
    raise AssertionError(f"address {address} is outside the registered buffers")


def test_registry_is_read_only_and_unknown_is_none():
    assert set(TRANSFORMS) == {"c8_to_tq4", "bf16_to_tq4", "bf16_to_c8"}
    assert create_transform("unknown") is None
    assert create_transform("") is None
    with pytest.raises(TypeError):
        TRANSFORMS["c8_to_tq4"] = object()  # type: ignore[index]


@pytest.mark.parametrize("push", [True, False])
@pytest.mark.parametrize("mode", ["c8_to_tq4", "bf16_to_tq4", "bf16_to_c8"])
def test_worker_conversion(monkeypatch, mode, push):
    monkeypatch.setattr(runtime, "_CHUNK_TOKENS", 8)  # two blocks fill less than one chunk
    latent, rope, c8 = pages()
    source = (c8,) if mode.startswith("c8_") else (latent, rope)

    def compress(self, rows):
        codes = rows[:, :256].to(torch.int8)
        scale = torch.full((len(rows), 1), 2.0, dtype=torch.float16)
        return torch.cat((codes, scale.view(torch.int8)), dim=-1)

    def quantize(rows, **kwargs):
        return rows.to(torch.int8), torch.full((*rows.shape[:-1], 4), 2.0)

    monkeypatch.setattr(TurboQuantLatent, "compress", compress)
    monkeypatch.setattr(torch_npu, "npu_dynamic_block_quant", quantize, raising=False)
    if mode.endswith("_tq4"):
        values = latent[..., :256] * (2 if mode.startswith("c8_") else 1)
        scale = torch.full((4, 2, 1, 1), 2.0, dtype=torch.float16)
        expected = torch.cat((values.to(torch.int8), (rope / 2).view(torch.int8), scale.view(torch.int8)), -1)
    else:
        expected = c8
    backing = torch.full((8, *expected.shape[1:]), -1, dtype=torch.int8)
    dest = backing[::2]
    local, remote = (source, (dest,)) if push else ((dest,), source)
    transform = create_transform(mode)
    assert transform is not None
    executor = runtime.TransformExecutor(transform, producer=push)
    spec = make_spec(mode.split("_to_")[0 if push else 1])
    assert executor.bind("main", spec, local, 4)
    assert not executor.bind("indexer", object(), (), 4)
    buffers = executor.allocate()
    assert len(buffers) == 2 and buffers[0].data_ptr() != buffers[1].data_ptr()
    peer_pages = {page.data_ptr(): page.view(torch.uint8).flatten() for tensor in remote for page in tensor}
    event = Mock()
    calls = []

    def exchange(session, src, dst, lengths):
        assert session == "peer:1234"
        if push:
            event.synchronize.assert_called_once()
        calls.append(len(src))
        for s, d, length in zip(src, dst, lengths, strict=True):
            # transfer APIs take (local, remote, lengths) for both read and write.
            peer, addr = d, s
            buffer, offset = resolve(buffers, addr)
            assert 0 <= offset <= buffer.numel() - length
            buf = buffer[offset : offset + length]
            page = peer_pages[peer]
            assert page.numel() == length
            if push:
                page.copy_(buf)
            else:
                buf.copy_(page)
        return 0

    tp = SimpleNamespace(local_ip="peer", te_rpc_port=1234, kv_caches_base_addr=[[t.data_ptr() for t in remote]])
    pp = SimpleNamespace(
        metadata_by_pcp_rank={0: SimpleNamespace(metadata_by_tp_rank={0: tp})},
        layer_name_to_index={"main": 0},
        kv_transforms={"main": mode},
        num_blocks=4,
        layer_block_sizes=[2],
        block_size_scales=[[1] * len(remote)],
        block_lens=[[t[0].nbytes for t in remote]],
        block_strides=[[t.stride(0) * t.element_size() for t in remote]],
    )
    if push:
        sender = MooncakePushConnectorWorker.__new__(MooncakePushConnectorWorker)
        sender.engine = SimpleNamespace(batch_transfer_sync_write=exchange)
        sender.transform_executor = executor
        sender.transfer_metadata = SimpleNamespace(kv_transforms={"main": mode})
        sender._layer_indices = sender.layer_name_to_spec_index = {"main": 0}
        sender.kv_cache_specs = [spec]
        batch = SimpleNamespace(
            event=event,
            layer_name="main",
            remote_rank=(0, 0, 0),
            remote_metadata=SimpleNamespace(metadata_by_pp_rank={0: pp}),
            requests=[SimpleNamespace(local_block_ids=np.array([3, 1]), remote_block_ids=np.array([1, 2]))],
        )
        assert sender._execute_layer_transfer(batch) is None
        pp.kv_transforms.clear()
        assert "mismatch" in sender._execute_layer_transfer(batch)
    else:
        recv = MooncakePullRecvingThread.__new__(MooncakePullRecvingThread)
        recv.engine = SimpleNamespace(batch_transfer_sync_read=exchange)
        recv.transform_executor = executor
        recv.layer_names = ["main"]
        recv.local_metadata = SimpleNamespace(kv_transforms={"main": mode})
        recv.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(enable_fault_tolerance=False))
        entries = {0: {(0, 0): [("req", [1, 2], [3, 1])]}}
        recv._execute_tp_transfer_bucket(0, 0, 0, 1, 1, 1, pp, entries)
        pp.kv_transforms.clear()
        with pytest.raises(RuntimeError, match="Mooncake KV transfer failed"):
            recv._execute_tp_transfer_bucket(0, 0, 0, 1, 1, 1, pp, entries)
    # Both pages fit in one chunk, so the successful transfer issues one batch
    # with one descriptor per page and remote plane; the mismatched call must
    # not submit anything.
    assert calls == [2 * len(remote)]
    torch.testing.assert_close(dest[[1, 2]], expected[[3, 1]])
    assert (dest[[0, 3]] == -1).all() and (backing[1::2] == -1).all()


def test_pull_rejects_bad_pages_and_does_not_commit_failed_read():
    transform = create_transform("c8_to_tq4")
    assert transform is not None
    executor = runtime.TransformExecutor(transform, producer=False)
    cache = torch.zeros(2, 2, 1, 386, dtype=torch.int8)
    assert not executor.bind("main", make_spec("c8"), (cache,), 2)
    executor.bind("main", make_spec("tq4"), (cache,), 2)
    executor.allocate()
    io = Mock(return_value=-1)
    pp = SimpleNamespace(
        num_blocks=2, layer_block_sizes=[2], block_size_scales=[[1]], block_strides=[[1400]], block_lens=[[1312]]
    )
    assert executor.transfer("main", [], [], pp, 0, [100], io) == 0
    for src, dst in [([0], []), ([2], [0]), ([-1], [0]), ([0], [2])]:
        assert executor.transfer("main", dst, src, pp, 0, [100], io) < 0
    io.assert_not_called()
    assert executor.transfer("main", [0], [1], pp, 0, [100], io) < 0
    assert not cache.any()


def test_bind_reports_layout_mismatch_instead_of_passthrough():
    transform = create_transform("c8_to_tq4")
    assert transform is not None
    executor = runtime.TransformExecutor(transform, producer=True)
    wrong = torch.zeros(2, 2, 1, 385, dtype=torch.int8)
    with pytest.raises(ValueError, match="does not match"):
        executor.bind("main", make_spec("c8"), (wrong,), 2)


def test_recving_thread_inherits_worker_transform_executor():
    worker = MooncakePullConnectorWorker.__new__(MooncakePullConnectorWorker)
    executor = Mock()
    worker.transform_executor = executor
    worker.receiving_thread_cls = None
    thread = SimpleNamespace()
    worker._build_recving_thread = Mock(return_value=thread)

    assert worker._create_recving_thread(Mock()) is thread
    assert thread.transform_executor is executor
