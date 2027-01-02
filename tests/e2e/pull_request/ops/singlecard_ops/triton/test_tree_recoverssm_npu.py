# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare the next tree, not just two implementations of the same replay."""

import numpy as np
import pytest
import torch

pytest.importorskip("torch_npu")

from vllm.third_party.flash_linear_attention.ops.l2norm import l2norm_fwd  # noqa: E402

from vllm_ascend.device.hardware_profile import get_current_hardware_profile  # noqa: E402
from vllm_ascend.ops.gdn_tree_triton import tree_recurrent  # noqa: E402
from vllm_ascend.ops.triton.fused_gdn_gating import fused_gdn_gating_patch  # noqa: E402
from vllm_ascend.ops.triton.spec_decode.tree.prepare import prepare_tree_verify  # noqa: E402
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton  # noqa: E402
from vllm_ascend.worker.v2.spec_decode.tree_utils.recover import RecoverSSM  # noqa: E402
from vllm_ascend.worker.v2.spec_decode.tree_utils.tree import packed_rows  # noqa: E402


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("single_page,grouped", [(True, True), (True, False), (False, False)])
def test_tree_replay_matches_paged_recurrence(dtype, single_page, grouped):
    """Cover snapshot spills, a root-only row and a fully accepted 15-token draft."""
    torch.manual_seed(131)
    device = torch.device("npu")
    # Qwen3.8-27B at TP2. Each key is shared by three value heads.
    nk, nv, dim = 8, 24, 128
    slots = 33
    columns = torch.tensor(
        [[5] + [(i - 1) // 2 for i in range(1, 33)], [2] + [0] * 32, [1] + list(range(32))],
        device=device,
        dtype=torch.int32,
    )
    counts = np.array([32, 0, 15], dtype=np.int32)
    offsets = torch.tensor([0, 33, 34, 50], device=device, dtype=torch.int32)
    pages = torch.arange(3 * slots, device=device, dtype=torch.int32).reshape(3, slots)
    paths = [[0, 2, 6, 14, 30], [0], list(range(16))]
    path = torch.tensor([x + [-1] * (16 - len(x)) for x in paths], device=device, dtype=torch.int32)
    sizes = torch.tensor([len(x) for x in paths], device=device, dtype=torch.int32)
    accepted = [30, slots, 2 * slots + 15]
    roots = [5, slots + 2, 2 * slots + 1]
    compact = torch.tensor(roots, device=device, dtype=torch.int32).reshape(3, 1)

    def rand(*shape):
        return (torch.randn(*shape, dtype=torch.float32) * 0.08).to(device)

    reference = rand(3 * slots, nv, dim, dim).to(dtype)
    checkpoint = reference.clone()
    workspace = RecoverSSM(columns, single_page=single_page)
    workspace.bind([checkpoint], grouped=grouped)
    for step in range(2):
        workspace.reset()
        workspace.prepare(columns, counts, packed_rows(counts))
        inputs = (
            rand(1, 50, nk, dim).bfloat16(),
            rand(1, 50, nk, dim).bfloat16(),
            rand(1, 50, nv, dim).bfloat16(),
            -rand(1, 50, nv).abs(),
            rand(1, 50, nv).sigmoid().bfloat16(),
        )
        expected = tree_recurrent(*inputs, reference, offsets, pages, columns)
        if grouped:
            # The fast path keeps V as a view into the convolution output.
            packed = torch.cat(inputs[:3], dim=2)
            inputs = (*inputs[:2], packed[:, :, 2 * nk :], *inputs[3:])
        before = checkpoint.clone()
        actual = workspace.verify(*inputs, checkpoint, offsets, compact if single_page else pages, layer_index=0)
        assert torch.equal(actual, expected), f"verification diverged on step {step}"
        assert torch.equal(checkpoint, before)
        workspace.commit(path, sizes)
        # The previous reverse fold passed dense vs grouped comparisons, but
        # disagreed with the selected node of the original tree on step 0.
        before[roots if single_page else accepted] = reference[accepted]
        assert torch.equal(checkpoint, before), f"committed state diverged on step {step}"
        columns[:, 0] = path[torch.arange(3, device=device), sizes.long() - 1]


@pytest.mark.parametrize("tokens", [1, 64, 65, 264])
@pytest.mark.parametrize("bias_dtype", [torch.bfloat16, torch.float32])
def test_prepare_tree_verify(tokens, bias_dtype):
    """Partial tiles and a full 8 x 33 graph must keep the original rounding."""
    init_device_properties_triton()
    torch.manual_seed(29546)
    hk, hv, dim = 8, 24, 128
    qkv = torch.randn(tokens, (2 * hk + hv) * dim, dtype=torch.bfloat16, device="npu")
    a = torch.randn(tokens, hv, dtype=torch.bfloat16, device="npu")
    b = torch.randn_like(a)
    a_log = torch.randn(hv, device="npu")
    bias = torch.randn(hv, dtype=bias_dtype, device="npu")
    a[0, :3] = torch.tensor([-30.0, 20.0, 30.0], device="npu", dtype=a.dtype)
    bias[:3] = 0
    q, k, v = qkv.view(1, tokens, -1, dim).split((hk, hk, hv), dim=2)
    g, beta = fused_gdn_gating_patch(a_log, a, b, bias)
    expected = (l2norm_fwd(q.contiguous()), l2norm_fwd(k.contiguous()), v, g, beta)
    actual = prepare_tree_verify(qkv, a, b, a_log, bias, hk, hv, dim)
    assert actual is not None
    for result, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(result, reference, rtol=0, atol=0)
    min_tokens = get_current_hardware_profile().gdn_tree_contiguous_v_min_tokens
    if min_tokens is not None and tokens >= min_tokens:
        assert actual[2].is_contiguous()
    else:
        assert actual[2].data_ptr() == v.data_ptr()
    assert prepare_tree_verify(qkv, a, b, a_log, bias, hk, hv, 64) is None
    assert prepare_tree_verify(qkv, a[:, :8], b, a_log, bias, hk, hv, dim) is None
