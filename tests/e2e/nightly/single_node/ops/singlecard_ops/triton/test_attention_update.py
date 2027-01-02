# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.attention_update import prepare_attention_update
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

_REQUIRES_A2_A3 = pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="Requires Ascend A2/A3",
)

DEVICE = "npu"


@pytest.fixture(scope="module", autouse=True)
def init_triton_device_properties():
    init_device_properties_triton()


def _ref_prepare_attention_update(
    lses: list[torch.Tensor],
    previous_anchor: torch.Tensor | None,
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
    """PyTorch baseline for prepare_attention_update (LSE normalization).

    Derived from the semantics of the native ``torch_npu.npu_attention_update``
    operator that consumes these relative LSEs (see ``attention/utils.py``),
    not from the Triton kernel source: anchor = max over the participating
    LSEs with ±inf excluded, and ``relative[0] = lses[0] + (previous - anchor)``
    when a previous anchor is supplied.

    anchor = max(previous_anchor_or_lses[0], lses[1..], lses[2..], ...),
    where ±inf LSE entries are excluded from the max (treated as -inf).
    When previous_anchor is given, lses[0] does NOT participate in the anchor
    and its relative output is ``lses[0] + (previous_anchor - anchor)``;
    otherwise every group's relative output is ``lses[i] - anchor``.
    """
    rows = lses[0].numel()
    if rows == 0:
        return tuple(t.new_empty(0) for t in lses), lses[0].new_empty(0)

    stacked = torch.stack(lses, dim=0)  # [COUNT, rows], fp32 on device
    neg_inf = torch.tensor(-float("inf"), dtype=stacked.dtype, device=stacked.device)

    if previous_anchor is not None:
        prev = previous_anchor
        if stacked.shape[0] == 1:
            # No history groups: the anchor is the previous anchor itself.
            # (torch.max over an empty dim returns 0, not -inf, so the general
            # branch below must not be used here.)
            anchor = prev
        else:
            rest = stacked[1:]  # lses[1..]
            rest_eff = torch.where(rest.abs() < float("inf"), rest, neg_inf)
            anchor = torch.maximum(prev, rest_eff.max(dim=0).values)
        relative0 = stacked[0] + (prev - anchor)
    else:
        eff = torch.where(stacked.abs() < float("inf"), stacked, neg_inf)
        anchor = eff.max(dim=0).values
        relative0 = stacked[0] - anchor

    relative = stacked - anchor  # [COUNT, rows]
    relative = relative.clone()
    relative[0] = relative0
    return tuple(t for t in relative), anchor


# ---------------------------------------------------------------------------
# Correctness: no previous_anchor (HAS_ANCHOR=False).
#   anchor = max(lses), ±inf excluded; relative[i] = lses[i] - anchor.
# ---------------------------------------------------------------------------
@_REQUIRES_A2_A3
@pytest.mark.parametrize(
    ("rows", "count"),
    [
        pytest.param(128, 2, id="rows-128-count-2"),
        pytest.param(257, 3, id="rows-257-tail-count-3"),
        pytest.param(1, 2, id="rows-1"),
        pytest.param(1024, 4, id="rows-1024-count-4"),
        # count == 1: the anchor loop never runs, so anchor == lses[0] and
        # relative[0] == 0 exactly. Also exercises the 15 padded pointers.
        pytest.param(257, 1, id="rows-257-tail-count-1"),
    ],
)
@torch.inference_mode()
def test_prepare_attention_update_no_anchor(rows, count):
    torch.manual_seed(0)
    lses = [torch.randn(rows, dtype=torch.float32, device=DEVICE) for _ in range(count)]
    out_rel, out_anchor = prepare_attention_update(lses, None)
    ref_rel, ref_anchor = _ref_prepare_attention_update(lses, None)

    assert len(out_rel) == count
    assert out_anchor.shape == (rows,)
    torch.testing.assert_close(out_anchor.cpu(), ref_anchor.cpu(), rtol=1e-5, atol=1e-5)
    for i in range(count):
        assert out_rel[i].shape == (rows,)
        torch.testing.assert_close(out_rel[i].cpu(), ref_rel[i].cpu(), rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# Correctness: with previous_anchor (HAS_ANCHOR=True).
#   anchor = max(previous_anchor, lses[1..]); lses[0] excluded from anchor;
#   relative[0] = lses[0] + (previous - anchor); relative[i] = lses[i] - anchor.
# ---------------------------------------------------------------------------
@_REQUIRES_A2_A3
@pytest.mark.parametrize(
    ("rows", "count"),
    [
        pytest.param(128, 2, id="rows-128-count-2"),
        pytest.param(257, 3, id="rows-257-tail-count-3"),
        pytest.param(1, 2, id="rows-1"),
        pytest.param(512, 5, id="rows-512-count-5"),
        # count == 1 with a previous anchor: the anchor loop never runs, so
        # anchor == previous and relative[0] == lses[0] exactly — the only
        # case where the `previous` broadcast path is exercised alone.
        pytest.param(257, 1, id="rows-257-tail-count-1"),
    ],
)
@torch.inference_mode()
def test_prepare_attention_update_with_anchor(rows, count):
    torch.manual_seed(1)
    lses = [torch.randn(rows, dtype=torch.float32, device=DEVICE) for _ in range(count)]
    previous_anchor = torch.randn(rows, dtype=torch.float32, device=DEVICE)

    out_rel, out_anchor = prepare_attention_update(lses, previous_anchor)
    ref_rel, ref_anchor = _ref_prepare_attention_update(lses, previous_anchor)

    assert len(out_rel) == count
    assert out_anchor.shape == (rows,)
    torch.testing.assert_close(out_anchor.cpu(), ref_anchor.cpu(), rtol=1e-5, atol=1e-5)
    for i in range(count):
        assert out_rel[i].shape == (rows,)
        torch.testing.assert_close(out_rel[i].cpu(), ref_rel[i].cpu(), rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# Correctness: ±inf LSE entries are excluded from the anchor.
# ---------------------------------------------------------------------------
@_REQUIRES_A2_A3
@torch.inference_mode()
def test_prepare_attention_update_inf_excluded_from_anchor():
    rows = 64
    lses = [
        torch.randn(rows, dtype=torch.float32, device=DEVICE),
        torch.randn(rows, dtype=torch.float32, device=DEVICE),
    ]
    # Row 0 of lses[1] is +inf and row 1 is -inf (the realistic history-padding
    # value); neither may become the anchor at its row.
    lses[1][0] = float("inf")
    lses[1][1] = -float("inf")

    out_rel, out_anchor = prepare_attention_update(lses, None)
    ref_rel, ref_anchor = _ref_prepare_attention_update(lses, None)

    torch.testing.assert_close(out_anchor.cpu(), ref_anchor.cpu(), rtol=1e-5, atol=1e-5)
    for i in range(2):
        torch.testing.assert_close(out_rel[i].cpu(), ref_rel[i].cpu(), rtol=1e-5, atol=1e-5)
    # Sanity: the anchors at rows 0 and 1 come from lses[0], not ±inf.
    assert not torch.isinf(out_anchor[:2]).any()


# ---------------------------------------------------------------------------
# Boundary: rows == 0 short-circuits (returns empty tensors, no kernel launch).
# ---------------------------------------------------------------------------
@_REQUIRES_A2_A3
@torch.inference_mode()
def test_prepare_attention_update_empty_rows():
    lses = [torch.empty(0, dtype=torch.float32, device=DEVICE) for _ in range(2)]
    out_rel, out_anchor = prepare_attention_update(lses, None)

    assert len(out_rel) == 2
    assert out_anchor.shape == (0,)
    for r in out_rel:
        assert r.shape == (0,)
