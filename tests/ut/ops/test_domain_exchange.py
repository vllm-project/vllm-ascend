# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for two-level UB-domain MoE packet packing and pipelined combine."""

from unittest.mock import patch

import pytest
import torch

from vllm_ascend.ops.fused_moe.domain_exchange import (
    DomainLaneLayout,
    extract_domain_routes,
    pack_quantized_routes,
    pipelined_unpermute_reduce_scatter,
)


@pytest.mark.parametrize(("hidden", "topk", "num_domains", "epd"), [(512, 8, 4, 64), (1024, 4, 4, 32)])
def test_pack_and_extract_domain_routes_preserves_bytes_and_ownership(hidden, topk, num_domains, epd):
    rows = 3
    scale_bytes = hidden // 32
    data = torch.arange(rows * hidden, dtype=torch.int64).remainder(256).byte().view(rows, hidden)
    scales = torch.arange(rows * scale_bytes, dtype=torch.int64).remainder(256).byte().view(rows, scale_bytes // 2, 2)
    total_experts = num_domains * epd
    ids = torch.arange(rows * topk, dtype=torch.int32).remainder(total_experts).view(rows, topk)
    weights = (torch.arange(rows * topk, dtype=torch.float32).view(rows, topk) + 1.0) / (rows * topk)

    packet = pack_quantized_routes(data.view(torch.float8_e4m3fn), scales, ids, weights)
    data_bytes = hidden + scale_bytes
    owners = torch.zeros_like(ids)
    weight_sums = torch.zeros_like(weights)

    for domain in range(num_domains):
        payload, local_ids, local_weights = extract_domain_routes(
            packet,
            domain,
            data_bytes=data_bytes,
            topk=topk,
            experts_per_domain=epd,
        )
        torch.testing.assert_close(payload[:, :hidden], data)
        torch.testing.assert_close(payload[:, hidden:], scales.flatten(1))
        live = local_ids != epd
        owners += live.to(torch.int32)
        weight_sums += local_weights
        torch.testing.assert_close(local_ids[live] + domain * epd, ids[live])
        assert (local_weights[~live] == 0).all()

    torch.testing.assert_close(owners, torch.ones_like(ids))
    torch.testing.assert_close(weight_sums, weights)


def test_extract_domain_routes_rejects_mismatched_width():
    packet = torch.zeros((2, 16), dtype=torch.uint8)
    with pytest.raises(ValueError, match="Expected packed route width"):
        extract_domain_routes(packet, 0, data_bytes=16, topk=4, experts_per_domain=16)


def test_domain_lane_layout_gather_and_reduce_shapes():
    layout = DomainLaneLayout(sizes=[4, 4, 4, 4], rank=1)
    assert layout.local_rows == 4
    assert layout.num_domains == 4

    packet = torch.arange(4 * 8, dtype=torch.uint8).view(4, 8)

    def fake_a2a(output, inp, *args, **kwargs):
        output.copy_(inp)

    with patch("torch.distributed.all_to_all_single", side_effect=fake_a2a):
        gathered = layout.gather(packet, group=None)
        assert gathered.shape == (16, 8)
        partial = torch.ones((16, 6), dtype=torch.float32)
        reduced = layout.reduce(partial, group=None)
        torch.testing.assert_close(reduced, torch.full((4, 6), 4.0))


def test_pipelined_unpermute_reduce_scatter_matches_full_combine():
    total_rows, topk, hidden, world_size, splits = 16, 2, 8, 2, 2
    permuted = torch.arange(total_rows * topk * hidden, dtype=torch.float32).view(total_rows * topk, hidden)
    expanded_row_idx = torch.arange(total_rows * topk, dtype=torch.int32)
    weights = torch.full((total_rows, topk), 0.5, dtype=torch.float32)

    def unpermute_fn(*, permuted_tokens, sorted_indices, probs):
        rows = probs.shape[0]
        gathered = permuted_tokens[sorted_indices].view(rows, topk, hidden)
        return (gathered * probs.unsqueeze(-1)).sum(dim=1)

    class FakeWork:
        def __init__(self):
            self.waited = False

        def wait(self):
            self.waited = True

    works = []

    def fake_rs(dst, src, group=None, async_op=False):
        # Simulate rank 0 slice of reduce-scatter (first half of chunk).
        dst.copy_(src[: dst.shape[0]] * world_size)
        w = FakeWork()
        works.append(w)
        return w

    with (
        patch("torch.distributed.get_world_size", return_value=world_size),
        patch("torch.distributed.reduce_scatter_tensor", side_effect=fake_rs),
    ):
        actual = pipelined_unpermute_reduce_scatter(
            permuted, expanded_row_idx, weights, reduce_group=None, splits=splits, unpermute_fn=unpermute_fn
        )

    assert len(works) == splits and all(w.waited for w in works)
    full = unpermute_fn(permuted_tokens=permuted, sorted_indices=expanded_row_idx, probs=weights)
    expected = torch.cat([full[0:4] * world_size, full[8:12] * world_size], dim=0)
    torch.testing.assert_close(actual, expected)
