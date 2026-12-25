# SPDX-License-Identifier: Apache-2.0
"""CPU references for the two-bank PCP and DCP replay paths."""

from types import SimpleNamespace as NS

import pytest
import torch

from vllm_ascend.models.glm54 import loop


@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.int8])
def test_cp_replay(monkeypatch, sharded, dtype):
    positions = torch.tensor([5, 0, 9])
    topk = torch.tensor([[4, 8, 1], [0, 1, -1], [3, 7, 8]], dtype=torch.int32)[:, None]
    main_cache = (torch.zeros(1, dtype=dtype),)
    window_cache = (torch.ones(1, dtype=dtype),)
    cache = NS(kv_cache=window_cache, window=3)
    q = torch.ones(3, 2, 4, dtype=torch.bfloat16)
    main = NS(positions=positions, block_table=torch.tensor([[3]]), cum_query_lens=[2, 3], seq_lens=[6, 10])
    window = NS(**vars(main))
    window.block_table = torch.tensor([[8]])
    calls = []
    logits = torch.tensor(
        [[[1.0, 2.0, -2.0], [0.0, -2.0, 3.0]], [[-torch.inf] * 3, [1.0, 1.0, 1.0]], [[-torch.inf] * 3, [3.0, 4.0, 5.0]]]
    )
    other = torch.tensor(
        [[[2.0, 3.0, -1.0], [3.0, 1.0, 1.0]], [[0.0, 1.0, 2.0], [-torch.inf] * 3], [[-torch.inf] * 3, [7.0, 5.0, 2.0]]]
    )

    def stats(scores, value):
        maximum = scores.amax(-1)
        mass = (scores - maximum.unsqueeze(-1)).exp().sum(-1).nan_to_num()
        output = torch.full_like(q, value).masked_fill((mass == 0).unsqueeze(-1), torch.nan)
        return output, maximum[None], mass[None]

    class Sharded:
        def _execute_sparse_flash_attention_process(self, *args, return_lse):
            assert return_lse and args[2] is main_cache and args[3] is topk
            calls.append("reduced")
            # The two main shards are reduced before adding the replicated window.
            shards = [torch.logsumexp(logits[..., i::2], -1) for i in range(2)]
            return stats(logits, 2)[0].float(), torch.logaddexp(*shards).unsqueeze(-1)

    def execute(impl, latent, rope, bank, indices, meta, ends, lengths, *, block_table, sparse_mode, return_lse):
        assert sparse_mode == 0 and return_lse and block_table is meta.block_table
        assert ends is meta.cum_query_lens and lengths is meta.seq_lens
        if bank is main_cache:
            calls.append("main")
            assert meta is main
            assert sorted(indices[0, 0][indices[0, 0] >= 0].tolist()) == [1, 4]
            assert indices[1, 0, 1:].eq(-1).all()
            return stats(logits, 2)
        calls.append("window")
        assert bank is window_cache and meta is window
        assert indices[:, 0, :3].tolist() == [[5, 4, 3], [0, -1, -1], [9, 8, 7]]
        if dtype == torch.int8:
            assert indices.shape[-1] == 128 and indices[..., 3:].eq(-1).all()
        return stats(other, 7)

    monkeypatch.setattr(loop, "AscendSFADCPImpl", Sharded)
    monkeypatch.setattr(loop.DeviceOperator, "execute_sparse_flash_attention_process", execute)
    impl = Sharded() if sharded else NS()
    impl._get_indexcache_topk_indices = lambda n: topk
    impl.sfa_qsfa_tile_size = 128
    out = loop.LoopKVCache._attend_cp(cache, impl, q, q, main_cache, main, window)
    assert calls == ["reduced" if sharded else "main", "window"]
    probs = torch.cat([logits, other], -1).softmax(-1).nan_to_num()
    expected = probs @ torch.tensor([2.0, 2.0, 2.0, 7.0, 7.0, 7.0])
    torch.testing.assert_close(out, expected[..., None].expand_as(q).to(q.dtype))


def test_lse_shape_guard():
    output = torch.zeros(2, 3, 4)
    lse = torch.zeros(2, 1, 1)
    with pytest.raises(ValueError, match="head dimensions"):
        loop.merge_bank_attention(output, lse, output, lse)


def test_empty_pcp_rank_still_supplies_history(monkeypatch):
    events = []

    class Impl:
        is_pcp_decode_sharded = False

        def _get_sfa_kv_slot_mapping(self, meta):
            return meta.pcp_slot_mapping

        def preprocess_kv_reuse(self, x, cos, sin, *, target_cache, slot_mapping, attn_metadata):
            assert slot_mapping is local.pcp_slot_mapping and target_cache is cache.kv_cache
            events.append("window")
            return x, x

        def _prefetch_o_proj_in_preprocess(self):
            pass

        def _record_dcp_kv_gather_context(self, bank, metadata):
            assert bank is main
            events.append("history")

        def _prefetch_o_proj_before_attention(self, meta):
            events.append("weights")

        def _v_up_proj(self, x):
            return x

        def _finalize_o_proj(self, x, out):
            out.copy_(x)
            events.append("project")

    main = (torch.ones(1),)
    cache = NS(_source_ref=lambda: NS(impl=Impl()), layer_name="window", kv_cache=(torch.zeros(1),))
    local = NS(pcp_slot_mapping=torch.tensor([0, -1, 1, -1]))
    x = torch.ones(2, 4)
    metadata = NS(
        num_actual_tokens=0,
        num_input_tokens=2,
        pcp_partitioned=True,
        pcp_has_global_prefill=True,
        num_prefills=0,
        cos=x,
        sin=x,
        dcp_context=NS(kv_gather_block_ids=torch.tensor([0])),
    )
    monkeypatch.setattr(loop, "AscendSFADCPImpl", Impl)
    monkeypatch.setattr(loop, "get_forward_context", lambda: NS(attn_metadata={"window": local}))
    out = loop.LoopKVCache._attend(cache, x, main, metadata, torch.ones_like(x))
    assert not out.count_nonzero()
    assert events == ["window", "history", "weights", "project"]
