# SPDX-License-Identifier: Apache-2.0
"""Native A3 numerical and stream-lifetime regression; requires one free NPU."""

from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.chunk_gdn import fused_prefill, prepare_workspace


def inputs(lengths, layout="bnsd", seed=73, hv=24):
    torch.manual_seed(seed)
    nt, ns = sum(lengths), len(lengths)
    if layout == "bnsd":
        parent = torch.randn(1, 16 + hv, nt, 128, device="npu", dtype=torch.bfloat16)
        q, k, v = (x.transpose(1, 2) for x in [parent[:, :8], parent[:, 8:16], parent[:, 16:]])
    else:
        parent = torch.randn(nt, (16 + 2 * hv) * 128, device="npu", dtype=torch.bfloat16)
        q = parent[:, :1024].view(1, nt, 8, 128)
        k = parent[:, 1024:2048].view(1, nt, 8, 128)
        v = parent[:, 2048 : (16 + hv) * 128].view(1, nt, hv, 128)
    g = -torch.rand(1, nt, hv, device="npu") * 0.05
    beta = torch.rand(1, nt, hv, device="npu", dtype=torch.bfloat16)
    state = torch.randn(ns, hv, 128, 128, device="npu") * 0.1
    zparent = torch.randn(nt, (16 + 2 * hv) * 128, device="npu", dtype=torch.bfloat16)
    z = zparent[:, (16 + hv) * 128 :].view(nt, hv, 128)
    weight = torch.randn(128, device="npu", dtype=torch.bfloat16) * 0.1 + 1
    cu = [0]
    for n in lengths:
        cu.append(cu[-1] + n)
    return q, k, v, g, beta, state, z, weight, SimpleNamespace(cu_seqlens_host=tuple(cu), head_sharded_pcp=False)


def baseline(xs):
    from fla_npu.ops.ascendc import chunk_gated_delta_rule_fwd as fla

    q, k, v, g, b, s, z, w, m = xs
    cu = m.cu_seqlens_host
    keep = [i for i, (a, e) in enumerate(zip(cu, cu[1:])) if e > a]
    if not keep:
        return v.clone(), s.clone()
    original_state = s
    if len(keep) != len(cu) - 1:
        index = torch.tensor(keep, dtype=torch.int64, device=s.device)
        s = s.index_select(0, index)
        cu = tuple([0] + [cu[i + 1] for i in keep])
    indices = tuple(
        x for seq, (a, e) in enumerate(zip(cu, cu[1:])) for c in range((e - a + 63) // 64) for x in (seq, c)
    )
    head = tuple(x.transpose(1, 2) for x in [q, k, v])
    tensors, layout = (
        (head, "BNSD") if all(x.is_contiguous() for x in head) else (tuple(x.contiguous() for x in [q, k, v]), "BSND")
    )
    result = fla(
        *tensors,
        g.contiguous(),
        b.contiguous(),
        initial_state=s,
        output_final_state=True,
        chunk_size=64,
        cu_seqlens=cu,
        chunk_indices=indices,
        scale=128**-0.5,
        layout=layout,
        use_exp2=False,
        use_qk_l2norm_in_kernel=True,
        use_beta_sigmoid_in_kernel=False,
        allow_neg_eigval=False,
        disable_recompute=False,
        state_v_first=True,
    )
    out, state = result[:2]
    if len(keep) != len(m.cu_seqlens_host) - 1:
        restored = original_state.clone()
        restored.index_copy_(0, index, state)
        state = restored
    return out, state


def norm(o, z, w):
    x = o.float()
    gate = z.float()
    gate = torch.sigmoid(gate)
    return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * w.float() * gate).bfloat16()


def compare(actual, expected, state=False):
    # Historical V3 full-chain gate (BF16 intermediates), for output and state.
    # A stage-local FP32 tolerance is not an equivalent full-chain criterion.
    rtol, atol = 0.02, 0.01
    actual, expected = actual.float(), expected.float()
    finite = bool(torch.isfinite(actual).all() & torch.isfinite(expected).all())
    error = (actual - expected).abs()
    close = error <= atol + rtol * expected.abs()
    mismatches = int(torch.count_nonzero(~close))
    maximum = float(error.max()) if error.numel() else 0.0
    assert finite and mismatches == 0, (mismatches, maximum, rtol, atol)


@pytest.fixture(autouse=True)
def workspace():
    from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

    if not get_current_hardware_profile().supports(HardwareCapability.ASCENDC_FUSED_GDN_PREFILL):
        pytest.skip("Native ChunkGDN requires A3")
    import vllm_ascend.vllm_ascend_C  # noqa: F401
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    init_workspace_manager(torch.device("npu:0"))
    yield
    torch.npu.synchronize()
    reset_workspace_manager()


def run(xs, fused=False):
    q, k, v, g, b, s, z, w, m = xs
    output = torch.empty((q.shape[1], 24, 128), device=q.device, dtype=q.dtype)
    o, state = fused_prefill(
        q, k, v, g, b, s, 128**-0.5, m, output=output, z=z if fused else None, weight=w if fused else None
    )
    return o.unsqueeze(0), state.clone()


@pytest.mark.parametrize(
    "lengths,layout",
    [
        ([0, 0], "token"),
        ([1], "token"),
        ([63, 64, 65], "token"),
        ([17, 0, 31, 33, 65], "token"),
        ([8192], "bnsd"),
        ([1024] * 8, "bnsd"),
        ([64] * 128, "token"),
    ],
)
def test_native_matches_fla(lengths, layout, record_property):
    xs = inputs(lengths, layout)
    q, k, v, g, b, s, z, w, m = xs
    before = s.clone()
    reference, expected_state = baseline(xs)
    out, state = run(xs)
    normalized, ns = run(xs, True)
    compare(out, reference)
    compare(state, expected_state, True)
    compare(normalized, norm(out, z.unsqueeze(0), w))
    # Norm amplifies BF16 differences between equivalent core implementations.
    # Check core/state, the same-core norm reference, and cross-backend full
    # chain separately. Passing these component gates does not qualify GPQA.
    fla_normalized = norm(reference, z.unsqueeze(0), w).float()
    drift = (normalized.float() - fla_normalized).abs()
    record_property("fla_norm_mismatches", int(torch.count_nonzero(drift > 0.01 + 0.02 * fla_normalized.abs())))
    record_property("fla_norm_max_abs", float(drift.max()) if drift.numel() else 0.0)
    # Full-chain drift is a blocking gate, not just a recorded diagnostic.
    compare(normalized, fla_normalized)
    assert torch.equal(ns, state) and torch.equal(s, before)
    dense = torch.full((sum(lengths) + 1, 24, 128), 7, dtype=q.dtype, device=q.device)
    fused_prefill(q, k, v, g, b, s, 128**-0.5, m, output=dense[:-1], z=z, weight=w)
    compare(dense[:-1].unsqueeze(0), normalized)
    assert bool(torch.all(dense[-1] == 7))


def test_continued_state_and_stream_lifetime():
    xs = inputs([65])
    q, k, v, g, b, s, z, w, m = xs
    _, ref_state = baseline(xs)
    _, state = run(xs)
    ref, rs = baseline((q, k, v, g, b, ref_state, z, w, m))
    out, os = run((q, k, v, g, b, state, z, w, m))
    compare(out, ref)
    compare(os, rs, True)
    parent = torch.npu.current_stream()
    results = []
    for stream in [torch.npu.Stream(), torch.npu.Stream()] * 8:
        current = inputs([65])
        stream.wait_stream(parent)
        with torch.npu.stream(stream):
            prepare_workspace(q.device)
            results.append(run(current, True))
        del current
        torch.empty((65, 8192), device=q.device, dtype=q.dtype).fill_(123)
        parent.wait_stream(stream)
    for result in results[1:]:
        compare(results[0][0], result[0])
        assert torch.equal(results[0][1], result[1])
