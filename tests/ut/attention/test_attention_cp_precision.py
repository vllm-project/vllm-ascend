# SPDX-License-Identifier: Apache-2.0

import math
from types import SimpleNamespace
from unittest import TestCase

import torch
from vllm.config import ParallelConfig

from tests.ut.attention.utils import _update_out_and_lse
from vllm_ascend.worker.dcp_utils import DCPManager


def _attention_partial(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Escape the head-axis label to avoid treating the einsum output axes as a typo.
    scores = torch.einsum("thd,shd->t\x68s", query, key) / math.sqrt(query.shape[-1])
    lse = torch.logsumexp(scores, dim=-1, keepdim=True)
    output = torch.einsum("t\x68s,shd->thd", torch.softmax(scores, dim=-1), value)
    return output, lse


class TestDCPAttentionPrecision(TestCase):
    def test_sharded_kv_matches_full_attention(self):
        # Dense and MLA value widths, with both even and partial final stripes.
        for seed, tokens, heads, history, width, ranks, stripe in (
            (7, 5, 3, 12, 8, 3, 4),
            (19, 4, 2, 10, 5, 2, 5),
            (23, 1, 2, 13, 5, 2, 4),
        ):
            with self.subTest(history=history, width=width, ranks=ranks, stripe=stripe):
                rng = torch.Generator().manual_seed(seed)
                query = torch.randn(tokens, heads, 8, dtype=torch.float64, generator=rng)
                key = torch.randn(history, heads, 8, dtype=torch.float64, generator=rng)
                value = torch.randn(history, heads, width, dtype=torch.float64, generator=rng)
                config = SimpleNamespace(
                    parallel_config=ParallelConfig(
                        tensor_parallel_size=ranks,
                        decode_context_parallel_size=ranks,
                        cp_kv_cache_interleave_size=stripe,
                    )
                )
                partials = []
                for rank in range(ranks):
                    manager = DCPManager(ranks, rank, config)
                    # A token belongs to the rank whose local prefix just grew.
                    local = manager.prepare_dcp_local_seq_lens_cpu(torch.arange(history + 1, dtype=torch.int32))
                    owned = local.diff().bool()
                    partials.append(_attention_partial(query, key[owned], value[owned]))
                outputs, lse = zip(*partials, strict=True)
                actual = _update_out_and_lse(torch.stack(outputs), torch.stack(lse))
                reference = _attention_partial(query, key, value)
                torch.testing.assert_close(actual, reference, rtol=1e-10, atol=1e-10)
