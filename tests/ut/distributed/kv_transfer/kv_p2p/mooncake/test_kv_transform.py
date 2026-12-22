# SPDX-License-Identifier: Apache-2.0
"""Exercise both V2 worker paths with CPU pages and synchronous in-memory I/O."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import torch_npu

from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import MooncakeTransferMetadataGroups
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import MooncakePullRecvingThread
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.push_worker import MooncakePushConnectorWorker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.transform import create_transform
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.transform import executor as runtime
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.transform.sfa import TurboQuantLatent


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


@pytest.mark.parametrize("push", [True, False])
@pytest.mark.parametrize("mode", ["c8_to_tq4", "bf16_to_tq4", "bf16_to_c8"])
def test_worker_conversion(monkeypatch, mode, push):
    monkeypatch.setattr(runtime, "_CHUNK_TOKENS", 2)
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
    executor = runtime.TransformExecutor(create_transform(mode), producer=push)
    spec = make_spec(mode.split("_to_")[0 if push else 1])
    assert executor.bind("main", spec, local, 4)
    assert not executor.bind("indexer", object(), (), 4)
    scratch = executor.allocate()
    peer_pages = {page.data_ptr(): page.view(torch.uint8).flatten() for tensor in remote for page in tensor}
    event = Mock()
    calls = []

    def exchange(session, src, dst, lengths):
        assert session == "peer:1234"
        if push:
            event.synchronize.assert_called_once()
        calls.append(len(src))
        for s, d, length in zip(src, dst, lengths, strict=True):
            peer, addr = (d, s) if push else (s, d)
            offset = addr - scratch.data_ptr()
            assert 0 <= offset <= scratch.numel() - length
            buf = scratch[offset : offset + length]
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
    else:
        recv = MooncakePullRecvingThread.__new__(MooncakePullRecvingThread)
        recv.engine = SimpleNamespace(batch_transfer_sync_read=exchange)
        recv.transform_executor = executor
        recv.layer_names = ["main"]
        recv._execute_tp_transfer_bucket(0, 0, 0, 1, 1, 1, pp, {0: {(0, 0): [("req", [1, 2], [3, 1])]}})
    assert calls == [len(remote), len(remote)]
    torch.testing.assert_close(dest[[1, 2]], expected[[3, 1]])
    assert (dest[[0, 3]] == -1).all() and (backing[1::2] == -1).all()


def test_pull_rejects_bad_pages_and_does_not_commit_failed_read():
    with pytest.raises(ValueError, match="Unknown"):
        create_transform("unknown")
    executor = runtime.TransformExecutor(create_transform("c8_to_tq4"), producer=False)
    cache = torch.zeros(2, 2, 1, 386, dtype=torch.int8)
    with pytest.raises(ValueError, match="Expected tq4"):
        executor.bind("main", make_spec("c8"), (cache,), 2)
    executor.bind("main", make_spec("tq4"), (cache,), 2)
    executor.allocate()
    io = Mock(return_value=-1)
    pp = SimpleNamespace(
        num_blocks=2, layer_block_sizes=[2], block_size_scales=[[1]], block_strides=[[1400]], block_lens=[[1312]]
    )
    executor.transfer("main", [], [], pp, 0, [100], io)
    for src, dst in [([0], []), ([2], [0]), ([-1], [0]), ([0], [2])]:
        with pytest.raises(ValueError):
            executor.transfer("main", dst, src, pp, 0, [100], io)
    io.assert_not_called()
    with pytest.raises(RuntimeError, match="transfer failed"):
        executor.transfer("main", [0], [1], pp, 0, [100], io)
    assert not cache.any()


def test_handshake_rejects_one_sided_or_different_modes():
    local = SimpleNamespace(layer_names=["main"], kv_transforms={"main": "c8_to_tq4"})
    for modes in ({}, {"main": "bf16_to_tq4"}):
        peer = SimpleNamespace(layer_names=["main"], kv_transforms=modes)
        groups = SimpleNamespace(metadata_by_pp_rank={0: peer})
        with pytest.raises(ValueError, match="kv_transform mismatch"):
            MooncakeTransferMetadataGroups.validate_transforms(groups, local)
