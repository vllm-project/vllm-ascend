"""CPU wire-contract coverage for producer Off -> decoder RecoverSSM."""

from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest
import torch
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import MambaSpec

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import base_worker as module
from vllm_ascend.models.qwen4_exp.cache_config import make_slab_view


def _spec(recover=False):
    shapes: tuple[tuple[int, ...], ...] = ((6, 5120), (24, 128, 128))
    dtypes: tuple[torch.dtype, ...] = (torch.bfloat16, torch.bfloat16)
    if recover:
        shapes += ((24, 4, 257),)
        dtypes += (torch.float32,)
    return MambaSpec(block_size=1024, shapes=shapes, dtypes=dtypes, mamba_type=MambaAttentionBackendEnum.GDN_ATTN)


def _worker(monkeypatch, recover):
    descriptor = _spec(recover)
    num_blocks = 3  # Null, source and destination.
    block_stride = 1 << 20  # Padded 1 MiB pitch shared by both layouts.
    backing = torch.empty(num_blocks * block_stride, dtype=torch.int8)
    views, offset = [], 0
    for shape, dtype in zip(descriptor.shapes, descriptor.dtypes):
        views.append(
            make_slab_view(
                backing,
                dtype=dtype,
                num_blocks=num_blocks,
                item_shape=shape,
                storage_offset=offset,
                block_stride=block_stride,
            )
        )
        offset += views[-1][0].nbytes
    w = module.MooncakeBaseConnectorWorker.__new__(module.MooncakeBaseConnectorWorker)
    w.__dict__.update(
        kv_cache_config=NS(
            num_blocks=num_blocks,
            kv_cache_tensors=[NS(size=backing.numel(), layers=["gdn"])],
            kv_cache_groups=[NS(layer_names=["gdn"], kv_cache_spec=descriptor)],
        ),
        vllm_config=NS(parallel_config=NS(cp_kv_cache_interleave_size=1), cache_config=NS(use_replayssm=recover)),
        ascend_config=NS(kvpp_config=NS(size=1)),
        tp_rank=0,
        tp_size=2,
        pcp_rank=0,
        pcp_size=1,
        dcp_size=1,
        engine_id="on" if recover else "off",
        te_rpc_port=1,
        block_size=descriptor.block_size,
        side_channel_host="127.0.0.1",
        handshake_port=2,
    )
    monkeypatch.setattr(module.global_te, "register_buffer", MagicMock())
    w.register_kv_caches({"gdn": views})
    assert len(descriptor.shapes) == len(w.kv_caches["gdn"]) == (3 if recover else 2)
    assert w.kv_cache_specs[0].shapes == descriptor.shapes[:2]
    return w, views


@pytest.mark.parametrize("sender_recover,receiver_recover", [(False, True), (True, False)])
def test_off_and_recovery_share_two_state_wire_and_replay_stays_local(monkeypatch, sender_recover, receiver_recover):
    a, av = _worker(monkeypatch, sender_recover)
    b, bv = _worker(monkeypatch, receiver_recover)
    assert len(a.transfer_metadata.kv_caches_base_addr[0]) == len(b.transfer_metadata.kv_caches_base_addr[0]) == 2
    am, bm = a.transfer_metadata, b.transfer_metadata
    # Mirror the Push worker's bindings to its registered transfer metadata.
    for name in ("layer_names", "kv_caches_base_addr", "block_shapes", "block_strides", "block_lens"):
        setattr(a, name, getattr(am, name))
    remote_b = NS(
        metadata_by_pcp_rank={0: NS(metadata_by_tp_rank={0: bm})},
        block_shapes=bm.block_shapes,
        block_strides=bm.block_strides,
        block_lens=bm.block_lens,
    )
    src: list[int] = []
    dst: list[int] = []
    sizes: list[int] = []
    a._append_mamba_transfer_addresses(
        a.kv_cache_specs[0], 0, 0, 2, {(0, 0): [("push", [1], [2])]}, remote_b, src, dst, sizes
    )
    # Only the convolution and checkpoint pages belong on the wire.
    assert src == [view[1].data_ptr() for view in av[:2]]
    assert dst == [view[2].data_ptr() for view in bv[:2]]
    assert sizes == [view[1].nbytes for view in av[:2]] == [view[2].nbytes for view in bv[:2]]


def test_persistent_mamba_transfer_spec_preserves_ple_and_rejects_invalid_replay():
    recover = _spec(True)
    ple = MambaSpec(block_size=1024, shapes=((16, 32),), dtypes=(torch.bfloat16,), tp_replicated=True)
    config = NS(cache_config=NS(use_replayssm=False))
    assert module._persistent_mamba_transfer_spec(recover, config) is recover
    config.cache_config.use_replayssm = True
    assert module._persistent_mamba_transfer_spec(ple, config) is ple
    with pytest.raises(ValueError, match="FP32 third state"):
        module._persistent_mamba_transfer_spec(
            replace(recover, dtypes=(torch.bfloat16, torch.bfloat16, torch.bfloat16)), config
        )
