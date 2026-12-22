# SPDX-License-Identifier: Apache-2.0
"""Index-level goldens for Ling 3.3 paged CSA on Atlas A3."""

import math

import pytest
import torch
import torch_npu  # noqa: F401
import vllm_ascend.vllm_ascend_C  # noqa: F401

import vllm_ascend.ops  # noqa: F401
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.bailing_moe_v3.indexer import csa_select_tokens

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A3, reason="Ling Ascend C requires A3")
MAX_GROUPS = 262_144


@pytest.mark.parametrize("grouped", [False, True])
@torch.inference_mode()
def test_ling_csa_pack(grouped):
    torch.npu.set_device(0)
    visible = [0, 1, 2, 3, 4, 5, 775, 2046, 2047, 2048, 2049, 2050, 2051, 2052, 4099, 32771, 1048576]
    rng = torch.Generator().manual_seed(67)
    ids = torch.stack([torch.randperm(max(512, n // 4), generator=rng)[:512] for n in visible])
    actual = torch.ops._C_ascend.ling_csa_pack(ids.float().npu(), (torch.tensor(visible) - 1).npu(), grouped)
    expected = torch.full((len(visible), 513 if grouped else 2051), -1, dtype=torch.int32)
    for i, n in enumerate(visible):
        groups = sorted(ids[i].tolist()) if n // 4 > 512 else list(range(n // 4))
        if n % 4:
            groups.append(n // 4)
        indices = groups if grouped else [4 * g + j for g in groups for j in range(4) if 4 * g + j < n]
        expected[i, : len(indices)] = torch.tensor(indices)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


def _golden(q, weights, cache, table, visible):
    # Dense FP32 products with a separate, stable cutoff and expansion per request.
    result = []
    for i, counts in enumerate(visible):
        groups = max(512, int(counts.max()) // 4)
        ids = table[i, : math.ceil(groups / cache.shape[1])].long()
        ids = torch.where((ids > 0) & (ids < len(cache)), ids, 0)
        bank = cache[ids].reshape(-1, 128)[:groups]
        dots = q[i].float() @ bank.float().T
        scores = (dots.relu() * weights[i, :, :, None]).sum(1)
        result.append(csa_select_tokens(scores, counts, 4, 2048))
    return torch.cat(result)


@pytest.mark.parametrize(
    ("batch", "width", "page", "tied"),
    [
        (1, 1, 32, True),
        (1, 6, 160, False),
        (2, 6, 32, True),
        (3, 6, 160, False),
        (4, 6, 32, False),
        (7, 1, 32, True),
        (8, 1, 160, False),
        (16, 6, 160, False),
        (32, 6, 32, False),
    ],
)
@torch.inference_mode()
def test_ling_csa_decode_replay(batch, width, page, tied):
    torch.npu.set_device(0)
    rng = torch.Generator().manual_seed(197 + batch)
    n = math.ceil(41000 / (4 * page))
    table = torch.full((batch, math.ceil(MAX_GROUPS / page) + 3), -99, dtype=torch.int32)
    table[:, :n] = torch.randperm(batch * n, generator=rng).view(batch, n) + 1
    table[:, n::2] = batch * n + 123
    storage = torch.randint(-8, 9, (1 + batch * n, page + 16, 1, 128), generator=rng).bfloat16()
    q = torch.randint(-8, 9, (batch, width, 32, 128), generator=rng).bfloat16()
    weights = torch.randint(-8, 9, (batch, width, 32), generator=rng).float()
    if tied:
        weights.zero_()
        q[:, :, 0, 0] = 1
        weights[:, :, 0] = 1
        q[:, :, 0, 1:] = 0
    lengths = [40959, 25353, 2051, 2052, 0, 639, 16401, 29188, 32809, 2048, 1, 3, 8193, 4096, 2054, 12479]
    ends = torch.tensor((lengths * 2)[:batch], dtype=torch.int32)
    visible = (ends[:, None] - width + 1 + torch.arange(width, dtype=torch.int32)).clamp_min(0)
    qt, wt, kt = q.flatten(0, 1).npu(), weights.flatten(0, 1).npu(), storage.npu()[:, :page]
    tt, vt = table.npu(), visible.npu()

    def run():
        return torch.ops._C_ascend.ling_csa_decode(qt, wt, kt, tt, vt, MAX_GROUPS)

    expected = _golden(q, weights, storage[:, :page], table, visible)
    torch.testing.assert_close(run().cpu(), expected, rtol=0, atol=0)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual = run()
    for step in [0, 1]:
        if step:
            table[:, :n] = table[:, :n].flip(1)
            visible = (visible.roll(1, 0) - 1019).clamp_min(0)
            vt.copy_(visible)
            tt.copy_(table)
            expected = _golden(q, weights, storage[:, :page], table, visible)
        graph.replay()
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("page", [32, 160])
@torch.inference_mode()
def test_ling_csa_decode_cutoff_cancellation(page):
    """One remaining slot, with two competing groups in different sort tiles."""
    torch.npu.set_device(0)
    batch, width = 8, 6
    rows = batch * width
    pages = math.ceil(513 / page)
    table = torch.full((batch, math.ceil(MAX_GROUPS / page)), -1, dtype=torch.int32)
    table[:, :pages] = torch.arange(1, pages + 1, dtype=torch.int32)
    cache = torch.zeros(pages + 1, page, 1, 128, dtype=torch.bfloat16)
    keys = cache[1:].view(-1, 128)
    keys[:511, 4] = 4
    keys[511, :2] = 1
    keys[511, 2] = 2.0**-12
    keys[512, 3] = 2.0**-12
    q = torch.zeros(rows, 32, 128, dtype=torch.bfloat16)
    q[:, 0, 0] = q[:, 1, 1] = q[:, 4, 4] = 1
    q[:, 2, 2] = 2.0**-13
    q[:, 3, 3] = 2.0**-14
    weights = torch.ones(rows, 32, dtype=torch.float32) / 64
    weights[:, 1] *= -1
    # Head order preserves (1 - 1) + 2**-25. Adding heads 0 and 2
    # first loses the residual, incorrectly favoring group 512 (2**-26).
    visible = torch.arange(2049, 2055, dtype=torch.int32).repeat(batch, 1)
    actual = torch.ops._C_ascend.ling_csa_decode(
        q.npu(), weights.npu(), cache.npu(), table.npu(), visible.npu(), MAX_GROUPS
    )
    expected = torch.full((rows, 2051), -1, dtype=torch.int32)
    expected[:, :2048] = torch.arange(2048)
    tail = visible.flatten()[:, None] // 4 * 4 + torch.arange(3)
    expected[:, 2048:] = torch.where(tail < visible.flatten()[:, None], tail, -1)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("page", [32, 160])
@torch.inference_mode()
def test_ling_csa_decode_last_page(page):
    torch.npu.set_device(0)
    pages = math.ceil(MAX_GROUPS / page)
    table = torch.arange(pages, 0, -1, dtype=torch.int32).unsqueeze(0)
    cache = torch.zeros(pages + 1, page, 1, 128, dtype=torch.bfloat16)
    # The winner at the very end of the table becomes visible on the last row only.
    cache[1, (MAX_GROUPS - 1) % page, 0, 0] = 16
    weights = torch.ones(6, 32)
    q = torch.ones(6, 32, 128, dtype=torch.bfloat16)
    visible = torch.arange(1048571, 1048577, dtype=torch.int32).unsqueeze(0)
    actual = torch.ops._C_ascend.ling_csa_decode(
        q.npu(), weights.npu(), cache.npu(), table.npu(), visible.npu(), MAX_GROUPS
    )
    expected = _golden(q.unsqueeze(0), weights.unsqueeze(0), cache, table, visible)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
