# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Actual CPU byte copies through PD address planning; no transport or device."""

import ctypes
from types import SimpleNamespace as NS

import pytest
import torch
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import MambaSpec

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_worker import (
    MooncakeTransferAddressMixin,
    _persistent_mamba_transfer_spec,
)
from vllm_ascend.models.qwen4_exp.cache_config import make_slab_view


def cache(hk, hv, recover):
    shapes = ((6, (2 * hk + hv) * 128), (hv, 128, 128))
    dtypes = (torch.bfloat16, torch.float32)
    if recover:
        shapes += ((hv, 4, 257),)
        dtypes += (torch.float32,)
    spec = MambaSpec(block_size=1024, shapes=shapes, dtypes=dtypes, mamba_type=MambaAttentionBackendEnum.GDN_ATTN)
    pitch = sum(torch.empty((), dtype=d).element_size() * torch.Size(s).numel() for s, d in zip(shapes, dtypes)) + 256
    backing = torch.zeros(3 * pitch, dtype=torch.uint8)
    views, offset = [], 0
    for shape, dtype in zip(shapes, dtypes):
        view = make_slab_view(
            backing, dtype=dtype, num_blocks=3, item_shape=shape, storage_offset=offset, block_stride=pitch
        )
        views.append(view)
        offset += view[0].numel() * view.element_size()
    wire = _persistent_mamba_transfer_spec(spec)
    metadata = NS(
        kv_caches_base_addr=[[v.data_ptr() for v in views[:2]]],
        block_shapes=[list(wire.shapes)],
        block_strides=[[pitch, pitch]],
        block_lens=[[v[0].numel() * v.element_size() for v in views[:2]]],
    )
    return spec, views, metadata


@pytest.mark.parametrize("producer_recover,decoder_recover", [(False, True), (True, False), (True, True)])
@pytest.mark.parametrize("unequal_tp", [False, True])
def test_gdn_transfer_keeps_qkv_shards_and_does_not_transfer_replay(producer_recover, decoder_recover, unequal_tp):
    # A3 measured P TP8 -> D TP4: two P ranks supply each D rank.
    # Equal TP covers the A5 PD topology with the same wire contract.
    destinations = cache(4, 16, decoder_recover)
    _, dst, dm = destinations
    if decoder_recover:
        dst[2].fill_(19)
    shards = 2 if unequal_tp else 1
    sources = []
    for rank in range(shards):
        spec, src, sm = cache(4 // shards, 16 // shards, producer_recover)
        sources.append(src)  # Keep all allocations alive across address copies.
        for projection, block in enumerate(src[0][1].split([512 // shards, 512 // shards, 2048 // shards], dim=1)):
            block.fill_(10 * (projection + 1) + rank)
        src[1][1].fill_(40 + rank)
        worker = NS(
            tp_rank=rank, tp_size=8 if unequal_tp else 4, pcp_rank=0, pcp_size=1, layer_names=["gdn"], **vars(sm)
        )
        remote = NS(metadata_by_pcp_rank={0: NS(metadata_by_tp_rank={0: dm})}, **vars(dm))
        source_addresses, destination_addresses, lengths = [], [], []
        MooncakeTransferAddressMixin._append_mamba_transfer_addresses(
            worker,
            spec,
            0,
            0,
            4,
            {(0, 0): [("push", [1], [2])]},
            remote,
            source_addresses,
            destination_addresses,
            lengths,
        )
        for source, destination, size in zip(source_addresses, destination_addresses, lengths):
            ctypes.memmove(destination, source, size)
    for projection, block in enumerate(dst[0][2].split([512, 512, 2048], dim=1)):
        for rank, shard in enumerate(block.chunk(shards, dim=1)):
            assert torch.all(shard == 10 * (projection + 1) + rank)
    for rank, shard in enumerate(dst[1][2].chunk(shards, dim=0)):
        assert torch.all(shard == 40 + rank)
    assert dst[0][0].count_nonzero() == dst[1][0].count_nonzero() == 0
    if decoder_recover:
        assert torch.all(dst[2] == 19)
    assert len(destinations[0].shapes) == 2 + int(decoder_recover)
