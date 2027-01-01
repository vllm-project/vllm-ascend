# SPDX-License-Identifier: Apache-2.0
"""Layerwise Mamba copies use physical pages and preserve neighboring state."""

from types import SimpleNamespace

import pytest
import torch
from vllm.v1.kv_cache_interface import MambaSpec

from tests.ut.distributed.kv_transfer.kv_p2p.mooncake_layerwise_helpers import copy_transfer_bytes, tensor_metadata
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.mamba import conv_state_slices
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise import threads
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.protocol import (
    MooncakeLayerwiseConnectorMetadata,
    SendTask,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.threads import KVCacheSendingLayerThread
from vllm_ascend.worker.v2.attn_utils import _reshape_mamba_kv_cache


@pytest.mark.parametrize("dim_first", [False, True])
@pytest.mark.parametrize("tp_size,tp_rank", [(1, 0), (2, 0), (2, 1)])
def test_mamba_transfer_preserves_page_padding_and_other_tp_shards(monkeypatch, tp_size, tp_rank, dim_first):
    monkeypatch.setattr(threads, "is_conv_state_dim_first", lambda: dim_first)

    def spec(shards, page_size):
        conv_shape = (3 * shards, 2) if dim_first else (2, 3 * shards)
        return MambaSpec(
            block_size=128,
            shapes=(conv_shape, (2 * shards, 2)),
            dtypes=(torch.float32, torch.float32),
            page_size_padded=page_size,
        )

    local_spec = spec(1, 64)
    remote_spec = spec(tp_size, 128)
    source = torch.zeros(8 * 64, dtype=torch.uint8)
    target = torch.full((8 * 128,), 0xAB, dtype=torch.uint8)
    expected = target.clone()
    local = _reshape_mamba_kv_cache(source, local_spec)
    remote = _reshape_mamba_kv_cache(target, remote_spec)
    expected_views = _reshape_mamba_kv_cache(expected, remote_spec)
    for component, values in enumerate(local, start=1):
        values[2].copy_(torch.arange(values[2].numel()).reshape_as(values[2]) + 10 * component)
    source_conv = local[0][2] if dim_first else local[0][2].T
    target_conv = expected_views[0][5] if dim_first else expected_views[0][5].T
    target_conv[tp_rank::tp_size] = source_conv
    expected_views[1][5, tp_rank * 2 : (tp_rank + 1) * 2] = local[1][2]

    sender = object.__new__(KVCacheSendingLayerThread)
    sender.tp_size, sender.tp_rank = tp_size, tp_rank
    sender.kv_cache_specs = [local_spec]
    sender.layer_metadata = {"layer": tensor_metadata(local)}
    text_config = SimpleNamespace(
        linear_key_head_dim=1, linear_num_key_heads=tp_size, linear_value_head_dim=1, linear_num_value_heads=tp_size
    )
    sender.vllm_config = SimpleNamespace(model_config=SimpleNamespace(hf_text_config=text_config))
    requests = MooncakeLayerwiseConnectorMetadata()
    requests.add_new_req("request", [[2]], {"remote_block_ids": [[5]], "remote_tp_size": 1})
    request = requests.requests["request"]
    request.remote_layer_metadata = {"layer": tensor_metadata(remote)}
    request.mamba_state_blocks = {0: (2, 5)}
    src, dst, lengths = sender.get_transfer_meta(SendTask(), "request", request, "layer", 0)
    # A wrong layout can read the adjacent SSM state without leaving the page.
    for addresses, conv in ((src, local[0][2]), (dst, remote[0][5])):
        for addr, length in zip(addresses[:-1], lengths[:-1], strict=True):
            assert 0 <= addr - conv.data_ptr() <= conv.nbytes - length
    copy_transfer_bytes((src, dst, lengths), [source], [target])
    assert torch.equal(target, expected)


def test_mamba_layout_mismatch_fails_before_any_copy():
    config = SimpleNamespace(linear_attn_config={"num_heads": 2, "head_dim": 1})
    slices = conv_state_slices(
        config, producer_tp=2, tp_ratio=2, shard=1, state_len=3, producer_width=2, dim_first=True, item_size=4
    )
    with pytest.raises(ValueError, match="width"):
        next(slices)
