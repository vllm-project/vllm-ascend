# SPDX-License-Identifier: Apache-2.0
"""A5 K64 append, continuation and page reuse against a dense CPU recurrence."""

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops import gdn_ascendc
from vllm_ascend.ops import gdn_leapquant as ops
from vllm_ascend.ops.gdn_leapquant_state import GDNPageLayout
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires A5")


def _seed(pool, ids, basis, state):
    """A zero-update FLA step encodes the initial state through the actual prefill path."""
    gdn_ascendc.load_append()
    if not hasattr(torch.ops.vllm_ascend, "gdn_ascendc_prefill"):
        pytest.skip("Build with GDN_FLA_CHUNK32_DIR")
    n = len(ids)
    meta = SimpleNamespace(direct_cu_seqlens=None, cu_seqlens_host=tuple(range(n + 1)))
    q = torch.zeros(1, n, 8, 128, device=pool.device, dtype=torch.bfloat16)
    v = q.new_zeros(1, n, 24, 128)
    g = state.new_zeros(1, n, 24)
    gdn_ascendc.direct_prefill(pool, ids, basis, meta, q, q, v, g, g.bfloat16(), state)


@torch.inference_mode()
def test_k64_paged_recurrence():
    torch.npu.set_device(0)
    init_device_properties_triton()
    torch.manual_seed(128)
    gdn_ascendc.load_append()
    layout = GDNPageLayout(8, 24, 128, 128)
    dev = torch.device("npu:0")
    basis = layout.basis(dev)
    ids = torch.tensor([4, 2, 1, 0], dtype=torch.int32)
    slots = torch.tensor([1, 3, 0, 2], dtype=torch.int32)
    pages = torch.full((6, layout.checkpoint_words + 8), -1, device=dev, dtype=torch.int32)
    pool = pages[:, :-8]
    ring = torch.full((4, layout.ring_words), float("nan"), device=dev)
    ref = torch.randn(4, 24, 128, 128) * 0.04
    ref[3].zero_()
    _seed(pool, ids.npu(), basis, ref.npu())
    ref = ref.double()
    base = torch.tensor([7, 4, 0, 0], dtype=torch.int32)
    cursor = torch.zeros_like(base)
    for i in range(40):
        if i == 4:
            pool[5].copy_(pool[4])
            ids[0] = 5
        if i == 7:
            ids, slots, base, cursor, ref = (t.flip(0) for t in (ids, slots, base, cursor, ref))
        if i == 10:
            base[1] = -i
        lens = base + i + 1
        lens[ids == 0] = 0
        ref[lens <= 1] = 0
        cursor[lens <= 1] = 0
        data = torch.randn(4, 5184).bfloat16()[:, 32:-32]
        q, k, v = [x.reshape(4, -1, 128).double() for x in data.split((1024, 1024, 3072), dim=1)]
        a, b = torch.randn(2, 4, 24).bfloat16()
        log_a, bias = torch.randn(2, 24)
        g = -log_a.exp() * torch.nn.functional.softplus(a.float() + bias)
        beta = b.float().sigmoid().bfloat16().float()
        live = (ring, slots.npu())
        if i % 2:
            out = torch.empty(4, 24, 128, dtype=torch.bfloat16, device=dev)
            ops.decode_packed(
                layout,
                basis,
                pool,
                ids.npu(),
                lens.npu(),
                23,
                data.npu(),
                a.npu(),
                b.npu(),
                out,
                log_a.npu(),
                bias.npu(),
                ring=live,
            )
        else:
            tensors = [x.bfloat16().unsqueeze(0).npu() for x in (q, k, v)]
            out = ops.decode_ascendc(
                layout,
                basis,
                pool,
                ids.npu(),
                lens.npu(),
                23,
                *tensors,
                g[None].npu(),
                beta[None].npu(),
                ring=live,
            )[0]
        q, k = ((x * (x.square().sum(-1, True) + 1e-6).rsqrt()).repeat_interleave(3, 1) for x in (q, k))
        ref *= g.double().exp()[..., None, None]
        delta = beta[..., None] * (v - (ref @ k.unsqueeze(-1)).squeeze(-1))
        ref += delta.unsqueeze(-1) * k.unsqueeze(-2)
        ref[lens == 0] = 0
        expected = (ref @ q.unsqueeze(-1)).squeeze(-1) * (128**-0.5)
        actual = out.cpu().double()
        assert (actual[lens == 0] == 0).all()
        assert (actual - expected).norm() / expected.norm() < 0.025
        cursor += 1
        cursor[(cursor == 16) | (lens % 23 == 0)] = 0
        assert torch.equal(pool[:, -8].cpu()[ids[ids > 0].long()], cursor[ids > 0])
        if i in (0, 4, 7, 10, 15, 22, 39):
            restored = ops.prefill_state(layout, pool, ids.npu(), (ids > 0).npu(), ring=live).cpu().double()
            assert (restored[ids == 0] == 0).all()
            assert (restored - ref).norm() / ref.norm() < 0.025
    assert (pages[:, -8:] == -1).all()
    assert (pool[0] == -1).all()
    assert ring[2].isnan().all()


@pytest.mark.parametrize("n", [0, 3])
def test_k64_meta_layout_guards(n):
    gdn_ascendc.load_append()
    layout = GDNPageLayout(8, 24, 128, 128)
    pool = torch.empty(n + 1, layout.checkpoint_words, dtype=torch.int32, device="meta")
    ids = pool.new_empty(n)
    ring = torch.empty(n + 1, layout.ring_words, dtype=torch.float32, device="meta")
    qkv = torch.empty(n, 5184, dtype=torch.bfloat16, device="meta")[:, 32:-32]
    bias = ring.new_empty(24)
    a = qkv.new_empty(n, 24)
    out = qkv.new_empty(n, 24, 128)

    def append(pages):
        return gdn_ascendc.packed_append(pages, ids, ids, 256, qkv, a, a, out, bias, bias, None, (ring, ids))

    due = append(pool)
    assert due.is_meta and due.dtype == torch.bool and due.shape == (n,)
    with pytest.raises(RuntimeError, match="Invalid GDN page storage"):
        append(pool[:, :-3072])
    if n:
        snapshot = torch.ops.vllm_ascend.gdn_ascendc_snapshots.default
        pos = snapshot([pool, pool], [ids, ids], [ids, ids], 8, 24)
        assert pos.shape == (2, n)
        with pytest.raises(RuntimeError, match="Invalid GDN snapshot pages"):
            snapshot([pool[:, :-8]], [ids], [ids], 8, 24)


@torch.inference_mode()
def test_k64_grouped_refit_reuses_workspace():
    """Reusing a core across layers, pages and window lengths must preserve every page bit."""
    torch.npu.set_device(0)
    torch.manual_seed(291)
    dev = torch.device("npu:0")
    layout = GDNPageLayout(8, 24, 128, 128)
    basis = layout.basis(dev)
    n = 17
    slots = torch.randperm(n, dtype=torch.int32).npu()
    pending = []
    expected = []
    for layer in range(8):
        ids = (torch.randperm(n, dtype=torch.int32) + 1).npu()
        raw = torch.full((n + 1, layout.checkpoint_words + 8), -1, dtype=torch.int32, device=dev)
        pool = raw[:, :-8]
        state = torch.randn(n, 24, 128, 128, device=dev) * 0.04
        _seed(pool, ids, basis, state)
        # Every layer sees a different order of all cursor values, including 0 and 16.
        counts = (torch.arange(n, dtype=torch.int32) + layer) % n
        pool[1:, -8].copy_(counts.npu())
        ring = torch.randn(n, layout.ring_words, device=dev) * 0.02
        ring[:, -24 * 16 :] = -ring[:, -24 * 16 :].abs()
        mask = ((torch.arange(n) + layer) % 4 != 1).npu()
        pending.append((layout, basis, pool, ids, mask, ring, slots))

        reference = raw.clone()
        rows = torch.arange(n - 1, -1, -1, dtype=torch.int32).npu()
        gdn_ascendc.refit([(layout, basis, reference[:, :-8], ids, mask, ring, slots)], rows=rows)
        expected.append((raw, reference))

    gdn_ascendc.refit(pending)
    for actual, reference in expected:
        assert torch.equal(actual, reference)
        assert (actual[:, -8:] == -1).all()
        assert (actual[0] == -1).all()
