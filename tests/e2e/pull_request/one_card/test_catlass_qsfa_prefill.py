# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch


def _prefill_inputs(query_lengths, kv_lengths, pcp_rank, future_candidates):
    rng = torch.Generator().manual_seed(24028)
    pages = (max(kv_lengths) + 127) // 128
    offsets = (0, *torch.tensor(query_lengths).cumsum(0).tolist())
    q = torch.randn(offsets[-1], 64, 576, generator=rng).bfloat16()
    latent = torch.randn(pages, 128, 512, generator=rng).to(torch.float8_e4m3fn)
    rope = torch.randn(pages, 128, 64, generator=rng).bfloat16()
    scales = 0.5 + torch.rand(pages, 128, 4, generator=rng)
    packed = torch.cat([x.view(torch.uint8) for x in (latent, rope, scales)], dim=-1).unsqueeze(2)
    tables = torch.stack([torch.randperm(pages, generator=rng) for _ in query_lengths]).int()
    indices = torch.full((offsets[-1], 1, 2048), -1, dtype=torch.int32)
    causal_limits = []
    for start, count, length in zip(offsets, query_lengths, kv_lengths):
        if pcp_rank is None:
            positions = torch.arange(length - count, length)
        else:
            # PCP8 splits one global prefill chunk into 16 head/tail pieces.
            half = count // 2
            pieces = (pcp_rank, 15 - pcp_rank)
            positions = torch.cat([torch.arange(piece * half, (piece + 1) * half) for piece in pieces])
            positions += length - 8 * count
        for row, position in enumerate(positions.tolist(), start):
            # Production sparse indices are already causal. One extra case
            # includes future candidates to check CATLASS's causal mask.
            candidates = length if future_candidates else position + 1
            selected = torch.randperm(candidates, generator=rng)[:2048]
            indices[row, 0, : selected.numel()] = selected.int()
            causal_limits.append(position + 1)
    values = (latent.float().view(pages, 128, 4, 128) * scales.unsqueeze(-1)).reshape(-1, 512).bfloat16().float()
    keys = torch.cat([values, rope.float().reshape(-1, 64)], dim=-1)
    return q, packed, tables, indices, offsets, causal_limits, keys, values


@pytest.mark.parametrize(
    "query_lengths,kv_lengths,pcp_rank,future_candidates",
    [
        ((65,), (65,), None, False),
        ((257,), (40960,), None, False),
        ((1, 257), (40960, 40960), None, False),
        ((1024, 1024), (40960, 40960), 0, False),
        ((1024, 1024), (40960, 40960), 7, False),
        ((65,), (65,), None, True),
    ],
    ids=["uncached", "cached-40k", "mixed-40k", "pcp8-rank0-40k", "pcp8-rank7-40k", "future-indices-mask"],
)
def test_catlass_prefill_routes_and_matches_references(
    monkeypatch, query_lengths, kv_lengths, pcp_rank, future_candidates
):
    torch_npu = pytest.importorskip("torch_npu")
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name(0):
        pytest.skip("Requires Ascend 950")
    pytest.importorskip("catlass.tla")
    from vllm_ascend.attention.catlass_qsfa import get_catlass_qsfa_query_offsets
    from vllm_ascend.attention.sfa_v1 import AscendSFAImpl, DeviceOperator

    q, cache, tables, indices, offsets, limits, keys, values = _prefill_inputs(
        query_lengths, kv_lengths, pcp_rank, future_candidates
    )
    starts = torch.tensor(offsets, dtype=torch.int32)
    lengths = torch.tensor(kv_lengths, dtype=torch.int32)
    common = SimpleNamespace(
        num_reqs=len(kv_lengths),
        seq_lens_cpu_upper_bound=lengths,
        causal=True,
        num_input_tokens=q.shape[0],
        num_actual_tokens=q.shape[0],
        query_start_loc_cpu=starts,
    )
    metadata = SimpleNamespace(
        block_table=tables.npu(),
        query_start_loc=starts.npu(),
        catlass_qsfa_query_offsets=get_catlass_qsfa_query_offsets(common, tables.shape[1]),
    )
    q_npu, cache_npu, indices_npu, lengths_npu = (
        q.npu(),
        cache.view(torch.float8_e4m3fn).npu(),
        indices.npu(),
        lengths.npu(),
    )

    def unexpected_fallback(*args, **kwargs):
        pytest.fail("Eligible prefill unexpectedly fell back to DeviceOperator")

    monkeypatch.setattr(DeviceOperator, "execute_sparse_flash_attention_process", unexpected_fallback)
    output = AscendSFAImpl._execute_sparse_flash_attention_process(
        SimpleNamespace(enable_sparse_sfa_turboquant=False, qk_rope_head_dim=64, scale=0.0625),
        q_npu[..., :512],
        q_npu[..., 512:],
        (cache_npu,),
        indices_npu,
        metadata,
        metadata.query_start_loc[1:],
        lengths_npu,
    )
    native_indices = indices_npu
    if future_candidates:
        # The native operator relies on the indexer's causal filtering. Keep
        # that input contract when checking CATLASS's additional mask against it.
        filtered = torch.full_like(indices, -1)
        for row, limit in enumerate(limits):
            valid = indices[row, 0]
            valid = valid[(valid >= 0) & (valid < limit)]
            filtered[row, 0, : valid.numel()] = valid
        native_indices = filtered.npu()
    native = torch_npu.npu_kv_quant_sparse_flash_attention(
        query=q_npu,
        key=cache_npu,
        value=cache_npu,
        sparse_indices=native_indices,
        scale_value=0.0625,
        sparse_block_size=1,
        block_table=metadata.block_table,
        actual_seq_lengths_query=metadata.query_start_loc[1:],
        actual_seq_lengths_kv=lengths_npu,
        layout_query="TND",
        layout_kv="PA_BSND",
        sparse_mode=3,
        attention_mode=2,
        quant_scale_repo_mode=1,
        tile_size=128,
        key_quant_mode=2,
        value_quant_mode=2,
        rope_head_dim=64,
    )
    output, native = output.cpu().float(), native.cpu().float()
    assert torch.isfinite(output).all()
    assert (output - native).norm() / native.norm() < 0.008
    for req, (start, end) in enumerate(zip(offsets, offsets[1:])):
        # Include the head/tail transition and both ends of each request.
        for row in sorted({start, start + (end - start) // 2 - 1, start + (end - start) // 2, end - 1}):
            if row < start:
                continue
            logical = indices[row, 0].long()
            logical = logical[(logical >= 0) & (logical < limits[row])]
            physical = tables[req, logical // 128].long() * 128 + logical % 128
            reference = ((q[row].float() @ keys[physical].T) * 0.0625).softmax(-1) @ values[physical]
            assert (output[row] - reference).norm() / reference.norm() < 0.008
