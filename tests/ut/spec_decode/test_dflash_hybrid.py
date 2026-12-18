# SPDX-License-Identifier: Apache-2.0
"""Hybrid Qwen DFlash KV layout and RecoverSSM ownership."""

from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheGroupSpec, MambaSpec, SlidingWindowSpec
from vllm.v1.worker.gpu.model_states.recoverssm import RecoverSSMState

from vllm_ascend.attention.attention_v1 import AscendAttentionBackendImpl, AscendAttentionState
from vllm_ascend.attention.gdn_recoverssm_metadata import (
    AscendGDNRecoverSSMCommitMetadata,
    AscendGDNRecoverSSMMetadataBuilder,
)
from vllm_ascend.core.kv_cache_config_builder import _regroup_dflash_pages
from vllm_ascend.worker.v2.attn_utils import _resize_dflash_blocks, build_attn_metadata
from vllm_ascend.worker.v2.spec_decode.dflash.speculator import AscendDFlashSpeculator, DFlashSpeculator


@pytest.mark.parametrize("heads", [1, 2, 4])
@pytest.mark.parametrize("retain", [True, False])
def test_hybrid_pages(heads, retain):
    block = 4608
    args = dict(block_size=block, num_kv_heads=heads, head_size=128, dtype=torch.bfloat16, is_draft=True)
    specs = {f"swa{i}": SlidingWindowSpec(sliding_window=4096, **args) for i in range(5)}
    specs["full"] = FullAttentionSpec(**args)
    _resize_dflash_blocks(specs, block)
    page = specs["full"].page_size_bytes
    assert all(spec.block_size == block // heads and spec.page_size_bytes == page for spec in specs.values())
    target = FullAttentionSpec(block_size=block, num_kv_heads=2, head_size=128, dtype=torch.int8, page_size_padded=page)
    state = MambaSpec(block_size=block, shapes=((1,),), dtypes=(torch.float32,), page_size_padded=page)
    specs.update({f"target{i}": target for i in range(15)})
    specs.update({f"state{i}": state for i in range(45)})
    groups = [
        KVCacheGroupSpec(layer_names=[name], kv_cache_spec=FullAttentionSpec.merge([spec]) if name == "full" else spec)
        for name, spec in specs.items()
    ]
    result = _regroup_dflash_pages(groups, specs, retain_window=retain)
    assert len(result) == 14
    assert sorted(name for group in result for name in group.layer_names) == sorted(specs)
    draft = [g for g in result if g.kv_cache_spec.is_draft]
    assert sorted(len(g.layer_names) for g in draft) == [1, 5]
    window = next(g.kv_cache_spec for g in draft if "swa0" in g.layer_names)
    assert type(window) is (FullAttentionSpec if retain else SlidingWindowSpec)
    assert window.sliding_window == 4096 and window.page_size_bytes == page
    assert len(groups) == 66
    specs["full"] = replace(specs["full"], is_draft=False)
    assert _regroup_dflash_pages(groups, specs, retain_window=retain) is groups


def test_recover_follower_keeps_local_pages():
    states = torch.tensor([[3], [4]])
    commit = AscendGDNRecoverSSMCommitMetadata(states, torch.tensor([0, 6, 12]), None, states, None, 4608)
    leader = NS(
        num_decodes=0, num_prefills=0, num_spec_decodes=2, spec_state_indices_tensor=states, recoverssm_commit=commit
    )
    local = torch.tensor([[11], [12]])
    dest = torch.empty(2, 6, dtype=states.dtype)
    builder = NS(
        mamba_aligned_state_indices=local,
        spec_state_indices_tensor=dest,
        _SPEC_GRAPH_PAD_SLOT_ID=-1,
        _get_context=Mock(),
    )
    writes = []
    result = AscendGDNRecoverSSMMetadataBuilder.reuse_recover_decode(builder, leader, local, writes)
    assert result.recoverssm_commit.block_table is local
    assert result.recoverssm_commit.state_indices.data_ptr() == dest.data_ptr()
    assert commit.block_table is states and commit.state_indices is states
    assert writes[0][1] is dest
    torch.testing.assert_close(writes[0][0], local.expand_as(dest))


@pytest.mark.parametrize(("tp", "dp"), [(8, 1), (4, 2), (2, 4)])
@pytest.mark.parametrize("blocked", [None, "producer", "pp", "pcp", "dcp", "different_tp", "adaptive", "off"])
def test_commit_stream_is_rank_local(monkeypatch, tp, dp, blocked):
    config = NS(
        kv_transfer_config=NS(
            kv_role="kv_producer" if blocked == "producer" else "kv_consumer",
            kv_connector="MooncakeConnectorV2",
        ),
        model_config=NS(hf_config=NS(model_type="qwen3_5_moe")),
        cache_config=NS(use_replayssm=blocked != "off", mamba_cache_mode="align"),
        parallel_config=NS(
            data_parallel_size=dp,
            tensor_parallel_size=tp,
            pipeline_parallel_size=2 if blocked == "pp" else 1,
            prefill_context_parallel_size=2 if blocked == "pcp" else 1,
            decode_context_parallel_size=2 if blocked == "dcp" else 1,
        ),
    )
    draft = object.__new__(AscendDFlashSpeculator)
    draft.speculative_config = NS(
        method="dflash",
        draft_tensor_parallel_size=1 if blocked == "different_tp" else tp,
        enable_adaptive_verification=blocked == "adaptive",
    )
    monkeypatch.setattr(DFlashSpeculator, "__init__", lambda *args: None)
    monkeypatch.setattr(AscendDFlashSpeculator, "_lmhead_tp_validate_draft_sampling", lambda self: None)
    monkeypatch.setattr(torch.npu, "Stream", Mock())
    draft.__init__(config, torch.device("cpu"))
    assert (draft.target_commit_stream is not None) == (blocked is None)


def test_commit_joins_once_before_state_reuse(monkeypatch):
    stream = Mock()
    monkeypatch.setattr(torch.npu, "current_stream", lambda: stream)
    draft = NS(target_commit_inputs=object(), target_commit_stream=object())
    AscendDFlashSpeculator.finish_target_commit(draft)
    AscendDFlashSpeculator.finish_target_commit(draft)
    stream.wait_stream.assert_called_once_with(draft.target_commit_stream)
    assert draft.target_commit_inputs is None


@pytest.mark.parametrize("capture", [False, True])
def test_target_prefill_skips_draft_query_schedule(capture):
    spec = FullAttentionSpec(block_size=128, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
    group = KVCacheGroupSpec(layer_names=["target", "draft"], kv_cache_spec=spec)

    def backend_group(name):
        return NS(
            layer_names=[name],
            backend=NS(dflash_device_schedule=name == "draft"),
            get_metadata_builder=lambda _: NS(build_for_cudagraph_capture=lambda common: name),
            build_metadata=lambda **kwargs: name,
            _with_kernel_block_table=lambda common: common,
        )

    offsets = torch.tensor([0, 9], dtype=torch.int32)
    args = dict(
        attn_groups=[[backend_group("target"), backend_group("draft")]],
        num_reqs=1,
        num_tokens=9,
        query_start_loc_gpu=offsets,
        query_start_loc_cpu=offsets,
        max_query_len=9,
        seq_lens=offsets[1:],
        max_seq_len=9,
        block_tables=(torch.zeros((1, 1), dtype=torch.int32),),
        slot_mappings=(torch.arange(9),),
        kv_cache_config=NS(kv_cache_groups=[group]),
        for_cudagraph_capture=capture,
    )
    target = build_attn_metadata(**args, target_forward=True)
    assert target == {"target": "target", "draft": None}
    state = RecoverSSMState()
    state.record_step(target, args["attn_groups"], for_capture=capture)
    assert state._step == (None if capture else ())
    assert build_attn_metadata(**args) == {"target": "target", "draft": "draft"}


@pytest.mark.parametrize("pitch", [2, 3])
def test_tp4_draft_fia_reads_two_kv_heads(pitch):
    storage = torch.randn(4, pitch, 2, 128, 128, dtype=torch.bfloat16)
    key, value = storage[:, 0], storage[:, 1]
    table = torch.tensor([[3, 1, 0]], dtype=torch.int32)
    impl = NS(
        key_cache=key,
        value_cache=value,
        use_bnsd_kv_cache=True,
        vllm_config=NS(speculative_config=NS(method="dflash")),
        _get_kv_cache_view=lambda k, v: (k, v, 128),
    )
    metadata = NS(attn_state=AscendAttentionState.DecodeOnly, block_tables=table, seq_lens_list=[320])
    k, v, _, mapped, _ = AscendAttentionBackendImpl._get_fia_params(impl, None, None, metadata)
    assert k.is_contiguous() and v.is_contiguous()
    assert k.data_ptr() == key.data_ptr() and v.data_ptr() == value.data_ptr()
    assert torch.equal(mapped, table * pitch)
    assert torch.equal(k[mapped], key[table]) and torch.equal(v[mapped], value[table])
