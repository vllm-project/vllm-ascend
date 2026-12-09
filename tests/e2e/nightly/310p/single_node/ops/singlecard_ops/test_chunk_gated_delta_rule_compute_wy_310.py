"""
chunk_gated_delta_rule_compute_wy correctness tests on Ascend 310P.

Also covers inverse/split stability against an independent CPU solve.

Compares end-to-end chunk_gated_delta_rule_310 with:
  - NPU AscendC compute_wy
  - torch WY fallback (same fwd_h / fwd_o)
"""

import pytest
import torch
import torch_npu  # noqa: F401

import vllm_ascend._310p.ops.fla.chunk_gated_delta_rule as chunk_mod
from vllm_ascend.utils import enable_custom_op

CHUNK_SIZE = 64
HEAD_DIM = 128
COSINE_THRESHOLD = 0.999999
REPEAT_COUNT = 5
KEY_HEADS = 2
VALUE_HEADS = 4
ROW_SUM_THRESHOLD = 0.75
FROB_SQUARED_THRESHOLD = 7.502183356513852


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.flatten().double()
    b = b.flatten().double()
    if a.norm() == 0 and b.norm() == 0:
        return 1.0
    if a.norm() == 0 or b.norm() == 0:
        return 0.0
    return torch.nn.functional.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()


def _make_inputs_cpu(batch=1, tokens=128, q_heads=2, v_heads=4, k_dim=128, v_dim=128, g_scale=0.01):
    torch.manual_seed(123)
    q = (torch.randn(batch, tokens, q_heads, k_dim) * 0.01).half()
    k = (torch.randn(batch, tokens, q_heads, k_dim) * 0.01).half()
    v = (torch.randn(batch, tokens, v_heads, v_dim) * 0.01).half()
    g = -torch.rand(batch, tokens, v_heads, dtype=torch.float32) * g_scale
    beta = (0.1 + 0.2 * torch.rand(batch, tokens, v_heads)).half()
    return q, k, v, g, beta


def _wy_build_A_and_R(
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Build strict-lower A and stacked R=[βV | γ·Kβ] (fp32, chunk layout)."""
    batch_size, padded_tokens, _, k_dim = k.shape
    num_v_heads = v.shape[2]
    value_dim = v.shape[-1]
    num_chunks = padded_tokens // chunk_size

    group_size = chunk_mod._head_group_size(k.shape[2], num_v_heads)
    key = chunk_mod._expand_qk_to_v_heads(k, group_size).transpose(1, 2).contiguous().to(torch.float32)
    value = v.transpose(1, 2).contiguous().to(torch.float32)
    g_t = g.transpose(1, 2).contiguous().to(torch.float32)
    beta_t = beta.transpose(1, 2).contiguous().to(torch.float32)

    key = key.reshape(batch_size, num_v_heads, num_chunks, chunk_size, k_dim)
    value = value.reshape(batch_size, num_v_heads, num_chunks, chunk_size, value_dim)
    a = g_t.reshape(batch_size, num_v_heads, num_chunks, chunk_size).cumsum(dim=-1)
    beta_t = beta_t.reshape(batch_size, num_v_heads, num_chunks, chunk_size)
    gamma = a.exp()

    # Λ = exp(a_i − a_j) on strict-lower only (bounded); never γ_i/γ_j.
    lam = (a.unsqueeze(-1) - a.unsqueeze(-2)).tril(diagonal=-1).exp()
    k_beta = key * beta_t.unsqueeze(-1)
    gram = k_beta @ key.transpose(-1, -2)
    a_mat = -(gram * lam).tril(diagonal=-1)
    rhs = torch.cat([value * beta_t.unsqueeze(-1), k_beta * gamma.unsqueeze(-1)], dim=-1)
    return a_mat, rhs, a, value_dim


def _wy_doubling_apply(a_mat: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """CPU test reference for (I - A)^-1 R.

    For a 64-token chunk, strictly lower triangular A satisfies A^64 = 0.
    Each round doubles the number of terms, so log2(64) = 6 rounds
    cover all powers from I to A^63.
    """
    p = a_mat.clone()
    r = rhs.clone()
    for i in range(6):
        r = r + p @ r
        if i < 5:
            p = p @ p
    return r


def _wy_blocked_fs_apply(a_mat: torch.Tensor, rhs: torch.Tensor, block: int = 16) -> torch.Tensor:
    """Blocked forward-substitution fallback: solve (I−A) X = R (numerically = ref)."""
    del block  # reserved for an explicit 4×16 blocked FS; triangular solve is exact.
    n = a_mat.shape[-1]
    eye = torch.eye(n, dtype=a_mat.dtype, device=a_mat.device).expand(*a_mat.shape[:-2], n, n)
    return torch.linalg.solve_triangular(eye - a_mat, rhs, upper=False)


def _compute_kernel_inputs_from_doubling_wy(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """WY prefix via nilpotent doubling (mirrors AscendC cube path)."""
    batch_size, padded_tokens, _, k_dim = k.shape
    num_v_heads = v.shape[2]
    a_mat, rhs, a, value_dim = _wy_build_A_and_R(k, v, g, beta, chunk_size)
    out = _wy_doubling_apply(a_mat, rhs)
    u = out[..., :value_dim]
    w = out[..., value_dim:]
    q_kernel = q.transpose(1, 2).contiguous()
    k_kernel = k.transpose(1, 2).contiguous()
    u_kernel = u.reshape(batch_size, num_v_heads, padded_tokens, value_dim).to(torch.float16).contiguous()
    w_kernel = w.reshape(batch_size, num_v_heads, padded_tokens, k_dim).to(torch.float16).contiguous()
    g_kernel = a.reshape(batch_size, num_v_heads, padded_tokens).contiguous()
    return q_kernel, k_kernel, w_kernel, u_kernel, g_kernel


def test_doubling_wy_matches_torch_reference_cpu():
    """Phase-0 gate: nilpotent doubling matches the scalar-loop torch WY reference."""
    for tokens, g_scale in ((128, 0.01), (512, 0.01), (128, 1.0)):
        q, k, v, g, beta = _make_inputs_cpu(tokens=tokens, q_heads=16, v_heads=32, g_scale=g_scale)
        ref = chunk_mod._compute_kernel_inputs_from_torch_wy(q, k, v, g, beta, CHUNK_SIZE)
        out = _compute_kernel_inputs_from_doubling_wy(q, k, v, g, beta, CHUNK_SIZE)
        torch.testing.assert_close(out[0], ref[0], rtol=0, atol=0)
        torch.testing.assert_close(out[1], ref[1], rtol=0, atol=0)
        torch.testing.assert_close(out[4], ref[4], rtol=1e-5, atol=1e-5)
        assert _cosine(out[2].float(), ref[2].float()) > 0.99
        assert _cosine(out[3].float(), ref[3].float()) > 0.99

        a_mat, rhs, _, _ = _wy_build_A_and_R(k, v, g, beta, CHUNK_SIZE)
        blocked = _wy_blocked_fs_apply(a_mat, rhs)
        doubled = _wy_doubling_apply(a_mat, rhs)
        assert _cosine(doubled, blocked) > 0.99


def _make_inputs(batch=1, tokens=128, q_heads=2, v_heads=4, k_dim=64, v_dim=64, seed=123):
    torch.manual_seed(seed)
    q = (torch.randn(batch, tokens, q_heads, k_dim) * 0.01).half().npu()
    k = (torch.randn(batch, tokens, q_heads, k_dim) * 0.01).half().npu()
    v = (torch.randn(batch, tokens, v_heads, v_dim) * 0.01).half().npu()
    g = (-torch.rand(batch, tokens, v_heads, dtype=torch.float32) * 0.01).npu()
    beta = (0.1 + 0.2 * torch.rand(batch, tokens, v_heads)).half().npu()
    return q, k, v, g, beta


def _torch_wy_reference_cpu(q, k, v, g, beta, chunk_size, *, group_size=None):
    inputs_cpu = tuple(tensor.cpu() for tensor in (q, k, v, g, beta))
    return chunk_mod._compute_kernel_inputs_from_torch_wy(*inputs_cpu, chunk_size, group_size=group_size)


def _torch_wy_reference_for_npu_pipeline(q, k, v, g, beta, chunk_size, *, group_size):
    reference = _torch_wy_reference_cpu(q, k, v, g, beta, chunk_size, group_size=group_size)
    return tuple(tensor.to(q.device) for tensor in reference)


def _assert_compute_wy_close(out, ref):
    torch.testing.assert_close(out[0].cpu(), ref[0].cpu(), rtol=0, atol=0)
    torch.testing.assert_close(out[1].cpu(), ref[1].cpu(), rtol=0, atol=0)
    torch.testing.assert_close(out[4].cpu(), ref[4].cpu(), rtol=1e-5, atol=1e-5)
    assert _cosine(out[2].cpu().float(), ref[2].cpu().float()) > 0.99
    assert _cosine(out[3].cpu().float(), ref[3].cpu().float()) > 0.99


def _run_cgdr_310(
    q,
    k,
    v,
    g,
    beta,
    initial_state,
    *,
    output_final_state=True,
    cu_seqlens=None,
    use_qk_l2norm_in_kernel=False,
):
    return chunk_mod.chunk_gated_delta_rule_310(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=None,
        initial_state=initial_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        head_first=False,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )


@pytest.mark.parametrize("strided", [False, True])
def test_compute_wy_matches_torch_reference_grouped_heads(strided):
    enable_custom_op()
    q, k, v, g, beta = _make_inputs(q_heads=2, v_heads=4)
    if strided:
        q, k, v, g, beta = (tensor.repeat_interleave(2, dim=1)[:, 1::2] for tensor in (q, k, v, g, beta))
        assert all(not tensor.is_contiguous() for tensor in (q, k, v, g, beta))
    assert chunk_mod._can_use_npu_compute_wy(q, v)

    ref = _torch_wy_reference_cpu(q, k, v, g, beta, CHUNK_SIZE)
    out = chunk_mod._compute_kernel_inputs_from_npu_wy(q, k, v, g, beta, CHUNK_SIZE)
    _assert_compute_wy_close(out, ref)


@pytest.mark.parametrize("k_dim,v_dim", [(144, 128), (128, 144), (256, 128), (128, 256), (32, 64), (64, 32)])
def test_compute_wy_rejects_unsupported_head_dims(k_dim, v_dim):
    """Widths outside 64/128 require Torch WY, including native FwdH/O widths."""
    enable_custom_op()
    q, k, v, g, beta = _make_inputs(k_dim=k_dim, v_dim=v_dim)
    assert not chunk_mod._can_use_npu_compute_wy(q, v)


@pytest.mark.parametrize("g_dtype,beta_dtype", [(torch.float16, torch.float16), (torch.float32, torch.float32)])
def test_compute_wy_falls_back_for_unsupported_gate_dtype(g_dtype, beta_dtype):
    enable_custom_op()
    q, k, v, g, beta = _make_inputs(tokens=64, k_dim=128, v_dim=128)
    assert chunk_mod._can_use_npu_compute_wy(q, v)
    args = (q, k, v, g.to(g_dtype), beta.to(beta_dtype), CHUNK_SIZE)
    actual = chunk_mod._compute_kernel_inputs_from_npu_wy(*args)
    expected = chunk_mod._compute_kernel_inputs_from_torch_wy(*args)
    for result, reference in zip(actual, expected):
        torch.testing.assert_close(result.cpu(), reference.cpu(), rtol=0, atol=0)


def test_compute_wy_matches_torch_reference_qwen35_heads():
    enable_custom_op()
    q, k, v, g, beta = _make_inputs(batch=1, tokens=64, q_heads=8, v_heads=16, k_dim=64, v_dim=64)
    assert chunk_mod._can_use_npu_compute_wy(q, v)

    ref = _torch_wy_reference_cpu(q, k, v, g, beta, CHUNK_SIZE)
    out = torch.ops._C_ascend.chunk_gated_delta_rule_compute_wy(q, k, v, g, beta, CHUNK_SIZE)
    _assert_compute_wy_close(out, ref)
    expected = tuple(tensor.cpu() for tensor in out)
    for _ in range(20):
        repeated = torch.ops._C_ascend.chunk_gated_delta_rule_compute_wy(q, k, v, g, beta, CHUNK_SIZE)
        for actual, expected_tensor in zip(repeated, expected):
            torch.testing.assert_close(actual.cpu(), expected_tensor, rtol=0, atol=0)


def test_compute_wy_qwen35_production_shape_is_deterministic():
    """Regression: production-like long prefill must be bitwise deterministic."""
    enable_custom_op()
    q, k, v, g, beta = _make_inputs(batch=1, tokens=1536, q_heads=8, v_heads=16, k_dim=64, v_dim=64)
    assert chunk_mod._can_use_npu_compute_wy(q, v)

    baseline = torch.ops._C_ascend.chunk_gated_delta_rule_compute_wy(q, k, v, g, beta, CHUNK_SIZE)
    expected = tuple(tensor.cpu() for tensor in baseline)
    for _ in range(5):
        repeated = torch.ops._C_ascend.chunk_gated_delta_rule_compute_wy(q, k, v, g, beta, CHUNK_SIZE)
        for actual, expected_tensor in zip(repeated, expected):
            torch.testing.assert_close(actual.cpu(), expected_tensor, rtol=0, atol=0)


@pytest.mark.parametrize(
    "batch,tokens,q_heads,v_heads,k_dim,v_dim",
    [
        (1, 128, 2, 2, 64, 128),  # equal heads
        (1, 128, 2, 4, 64, 128),  # grouped heads
        (1, 64, 8, 16, 64, 128),  # qwen-like short
        (1, 256, 8, 16, 64, 128),  # qwen-like medium
        (2, 128, 4, 8, 64, 128),  # batch>1
    ],
)
def test_cgdr_310_npu_wy_matches_torch_wy_e2e(monkeypatch, batch, tokens, q_heads, v_heads, k_dim, v_dim):
    """End-to-end: same fwd_h/fwd_o, only compute_wy path differs (AscendC vs torch)."""
    enable_custom_op()
    q, k, v, g, beta = _make_inputs(
        batch=batch, tokens=tokens, q_heads=q_heads, v_heads=v_heads, k_dim=k_dim, v_dim=v_dim
    )
    assert chunk_mod._can_use_npu_compute_wy(q, v)
    initial_state = torch.zeros(batch, v.shape[2], v.shape[-1], k.shape[-1], dtype=torch.float32, device=q.device)

    out_npu, state_npu = _run_cgdr_310(q, k, v, g, beta, initial_state)

    monkeypatch.setattr(chunk_mod, "_compute_kernel_inputs_from_npu_wy", _torch_wy_reference_for_npu_pipeline)
    out_ref, state_ref = _run_cgdr_310(q, k, v, g, beta, initial_state)

    assert state_npu is not None and state_ref is not None
    assert out_npu.shape == out_ref.shape == v.shape
    cos_o = _cosine(out_npu.cpu().float(), out_ref.cpu().float())
    cos_s = _cosine(state_npu.cpu().float(), state_ref.cpu().float())
    assert cos_o > 0.99, f"out cosine={cos_o}"
    assert cos_s > 0.99, f"state cosine={cos_s}"


def test_chunk_gated_delta_rule_310_uses_npu_wy(monkeypatch):
    """Kept for nightly compatibility; covered more thoroughly by parametrized e2e above."""
    # FwdH/FwdO require value_dim >= 128; WY's standalone 64-wide output
    # support does not extend to the full GDN chain.
    test_cgdr_310_npu_wy_matches_torch_wy_e2e(monkeypatch, 1, 128, 2, 2, 64, 128)


def _colleague_precision_inputs(seed=42, g_scale=1.0, dim=64):
    """Qwen3.5-2B-like GDN prefill, with head dim capped at 64 for NPU WY.

    Production Qwen3.5-2B uses dim=128. The default dim=64 keeps the
    compute_wy-only precision cases lightweight; full chunk-gdr tests pass
    dim=128 because the legacy 310P fwd_h/fwd_o kernels require V>=128.

    token=111, q/k/v [1, 111, 16, dim] fp16, g [1, 111, 16] fp32,
    beta [1, 111, 16] fp16, initial_state [1, 16, dim, dim] fp16,
    scale=None, output_final_state=False, head_first=False,
    use_qk_l2norm_in_kernel=True.

    g_scale defaults to O(1) (production-like). Old *0.01 gates hide gram/WY errors
    because A≈0 and doubling is nearly a no-op.
    """
    torch.manual_seed(seed)
    batch, tokens, heads = 1, 111, 16
    # Unit-scale q/k: after l2norm the gram is O(1), matching serve.
    q = torch.randn(batch, tokens, heads, dim).half().npu()
    k = torch.randn(batch, tokens, heads, dim).half().npu()
    v = (torch.randn(batch, tokens, heads, dim) * 0.1).half().npu()
    g = (-torch.rand(batch, tokens, heads, dtype=torch.float32) * g_scale).npu()
    beta = (0.1 + 0.8 * torch.rand(batch, tokens, heads)).half().npu()
    initial_state = (torch.randn(batch, heads, dim, dim) * 0.01).half().npu()
    return q, k, v, g, beta, initial_state


def test_compute_wy_qwen35_2b_l2norm_matches_torch():
    """Op-level: padded Qwen3.5-2B shape + l2norm, NPU w/u vs torch WY / doubling."""
    from vllm_ascend._310p.ops.fla.l2norm import l2norm_310p

    enable_custom_op()
    q, k, v, g, beta, _ = _colleague_precision_inputs()
    q = l2norm_310p(q)
    k = l2norm_310p(k)
    q_pad, k_pad, v_pad, g_pad, beta_pad = chunk_mod._pad_bthd_to_chunk(q, k, v, g, beta, CHUNK_SIZE)
    assert chunk_mod._can_use_npu_compute_wy(q_pad, v_pad)

    inputs_cpu = tuple(tensor.cpu() for tensor in (q_pad, k_pad, v_pad, g_pad, beta_pad))
    ref = chunk_mod._compute_kernel_inputs_from_torch_wy(*inputs_cpu, CHUNK_SIZE)
    dbl = _compute_kernel_inputs_from_doubling_wy(*inputs_cpu, CHUNK_SIZE)
    out = torch.ops._C_ascend.chunk_gated_delta_rule_compute_wy(q_pad, k_pad, v_pad, g_pad, beta_pad, CHUNK_SIZE)

    # g cumsum must match exactly (fp32 path).
    torch.testing.assert_close(out[4].cpu(), ref[4].cpu(), rtol=1e-5, atol=1e-5)
    # Doubling is what AscendC implements; must track torch FS closely under l2norm.
    assert _cosine(dbl[2].cpu().float(), ref[2].cpu().float()) > 0.99, "doubling w vs torch"
    assert _cosine(dbl[3].cpu().float(), ref[3].cpu().float()) > 0.99, "doubling u vs torch"
    cos_w = _cosine(out[2].cpu().float(), ref[2].cpu().float())
    cos_u = _cosine(out[3].cpu().float(), ref[3].cpu().float())
    assert cos_w > 0.99, f"NPU w cosine vs torch={cos_w}"
    assert cos_u > 0.99, f"NPU u cosine vs torch={cos_u}"


def test_compute_wy_correlated_qk_uses_stable_fp32_path():
    """Serve regression: correlated K makes ||A|| large and must remain finite."""
    from vllm_ascend._310p.ops.fla.l2norm import l2norm_310p

    enable_custom_op()
    torch.manual_seed(2026)
    batch, tokens, heads, dim = 1, 47, 16, 64
    q_base = torch.randn(batch, 1, heads, dim)
    k_base = torch.randn(batch, 1, heads, dim)
    q = (q_base + 0.02 * torch.randn(batch, tokens, heads, dim)).half().npu()
    k = (k_base + 0.02 * torch.randn(batch, tokens, heads, dim)).half().npu()
    v = (0.05 * torch.randn(batch, tokens, heads, dim)).half().npu()
    g = torch.full((batch, tokens, heads), -0.001, dtype=torch.float32).npu()
    beta = torch.full((batch, tokens, heads), 0.8, dtype=torch.float16).npu()

    q = l2norm_310p(q)
    k = l2norm_310p(k)
    q, k, v, g, beta = chunk_mod._pad_bthd_to_chunk(q, k, v, g, beta, CHUNK_SIZE)
    inputs_cpu = tuple(tensor.cpu() for tensor in (q, k, v, g, beta))
    a_mat, _, _, _ = _wy_build_A_and_R(*inputs_cpu[1:], CHUNK_SIZE)
    max_row_sum = a_mat.abs().sum(dim=-1).amax().item()
    assert max_row_sum >= 0.75, f"test did not select stable path: ||A||_inf={max_row_sum}"

    ref = chunk_mod._compute_kernel_inputs_from_torch_wy(*inputs_cpu, CHUNK_SIZE)
    out = torch.ops._C_ascend.chunk_gated_delta_rule_compute_wy(q, k, v, g, beta, CHUNK_SIZE)

    assert torch.isfinite(out[2]).all().item(), "w_kernel contains NaN/Inf"
    assert torch.isfinite(out[3]).all().item(), "u_kernel contains NaN/Inf"
    _assert_compute_wy_close(out, ref)


@pytest.mark.parametrize("decay", [0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0, 2.0])
def test_compute_wy_correlated_keys_avoid_finite_cancellation_error(decay):
    """Finite doubling results can be wrong, including when batch == 1.

    Random independent keys hide transient growth of powers of A. Correlated
    unit keys exercise both sides of the stability gate and the former
    compensated-doubling interval. Use CPU FP32 reference and FP64 cosine;
    merely checking finiteness or one global model-output cosine is insufficient.
    """
    enable_custom_op()
    torch.manual_seed(42)
    dim = 128
    q = torch.full((1, CHUNK_SIZE, 1, dim), dim**-0.5, dtype=torch.float16)
    k = q.clone()
    v = (torch.randn(1, CHUNK_SIZE, 1, dim) * 0.1).half()
    g = torch.full((1, CHUNK_SIZE, 1), -decay, dtype=torch.float32)
    beta = torch.full((1, CHUNK_SIZE, 1), 0.8, dtype=torch.float16)
    ref = chunk_mod._compute_kernel_inputs_from_torch_wy(q, k, v, g, beta, CHUNK_SIZE)
    inputs = tuple(tensor.npu() for tensor in (q, k, v, g, beta))
    first = None
    for _ in range(3):
        actual = tuple(
            tensor.cpu() for tensor in torch.ops._C_ascend.chunk_gated_delta_rule_compute_wy(*inputs, CHUNK_SIZE)
        )
        for index in (2, 3):
            assert torch.isfinite(actual[index]).all(), f"nonfinite WY output {index}, decay={decay}"
            cosine = _cosine(actual[index], ref[index])
            assert cosine >= 0.999999, f"output={index}, decay={decay}, cosine={cosine}"
        if first is not None:
            for tensor, expected in zip(actual, first):
                torch.testing.assert_close(tensor, expected, rtol=0, atol=0)
        first = actual


def test_compute_wy_cumulative_g_matches_reference():
    """Cover grouped heads and multiple chunks with non-constant decay."""
    enable_custom_op()
    inputs_cpu = _make_inputs_cpu(tokens=128, q_heads=2, v_heads=8, g_scale=2.0)
    ref = chunk_mod._compute_kernel_inputs_from_torch_wy(*inputs_cpu, CHUNK_SIZE)
    inputs = tuple(tensor.npu() for tensor in inputs_cpu)
    first = None
    for _ in range(3):
        actual = torch.ops._C_ascend.chunk_gated_delta_rule_compute_wy(*inputs, CHUNK_SIZE)[4].cpu()
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, ref[4], rtol=1e-6, atol=1e-5)
        if first is not None:
            torch.testing.assert_close(actual, first, rtol=0, atol=0)
        first = actual


def test_cgdr_310_colleague_shape_npu_wy_vs_torch_wy(monkeypatch):
    """T=111 (pad to 128) + l2norm=True: NPU compute_wy vs torch WY fallback."""
    enable_custom_op()
    q, k, v, g, beta, initial_state = _colleague_precision_inputs(dim=128)

    # After pad_bthd, T becomes 128 and NPU compute_wy must be eligible.
    q_pad, k_pad, v_pad, g_pad, beta_pad = chunk_mod._pad_bthd_to_chunk(q, k, v, g, beta, CHUNK_SIZE)
    assert q_pad.shape[1] == 128
    assert chunk_mod._can_use_npu_compute_wy(q_pad, v_pad)

    out_npu, state_npu = _run_cgdr_310(
        q,
        k,
        v,
        g,
        beta,
        initial_state,
        output_final_state=False,
        use_qk_l2norm_in_kernel=True,
    )
    assert state_npu is None
    assert out_npu.shape == v.shape

    monkeypatch.setattr(chunk_mod, "_compute_kernel_inputs_from_npu_wy", _torch_wy_reference_for_npu_pipeline)
    out_ref, state_ref = _run_cgdr_310(
        q,
        k,
        v,
        g,
        beta,
        initial_state,
        output_final_state=False,
        use_qk_l2norm_in_kernel=True,
    )
    assert state_ref is None
    cos_o = _cosine(out_npu.cpu().float(), out_ref.cpu().float())
    assert cos_o > 0.99, f"out cosine={cos_o}"


def test_cgdr_310_colleague_shape_vs_pytorch_reference():
    """Absolute accuracy vs torch reference for the production-like shape (incl. l2norm).

    dim=128 exercises the custom kernel's two-pass solve.
    """
    enable_custom_op()
    q, k, v, g, beta, initial_state = _colleague_precision_inputs(dim=128)
    q_pad, k_pad, v_pad, g_pad, beta_pad = chunk_mod._pad_bthd_to_chunk(q, k, v, g, beta, CHUNK_SIZE)
    assert chunk_mod._can_use_npu_compute_wy(q_pad, v_pad)

    q_cpu, k_cpu, v_cpu, g_cpu, beta_cpu, initial_state_cpu = (
        tensor.cpu() for tensor in (q, k, v, g, beta, initial_state)
    )

    def l2norm_cpu(x):
        x_fp32 = x.float()
        return (x_fp32 * torch.rsqrt(x_fp32.square().sum(dim=-1, keepdim=True) + 1e-6)).to(x.dtype)

    q_cpu = l2norm_cpu(q_cpu)
    k_cpu = l2norm_cpu(k_cpu)
    out_npu, _ = _run_cgdr_310(
        q,
        k,
        v,
        g,
        beta,
        initial_state,
        output_final_state=False,
        use_qk_l2norm_in_kernel=True,
    )
    out_ref, _ = chunk_mod.chunk_gated_delta_rule_pytorch(
        q=q_cpu,
        k=k_cpu,
        v=v_cpu,
        g=g_cpu,
        beta=beta_cpu,
        scale=None,
        initial_state=initial_state_cpu,
        output_final_state=False,
        cu_seqlens=None,
        head_first=False,
        use_qk_l2norm_in_kernel=False,
    )

    assert out_npu.shape == out_ref.shape == v.shape
    cos_o = _cosine(out_npu.cpu().float(), out_ref.cpu().float())
    assert cos_o > 0.99, f"out cosine vs pytorch ref={cos_o}"


def test_cgdr_310_colleague_shape_with_cu_seqlens(monkeypatch):
    """Same shape via varlen path: cu_seqlens int32 [0, 111]."""
    enable_custom_op()
    q, k, v, g, beta, initial_state = _colleague_precision_inputs(dim=128)
    cu_seqlens = torch.tensor([0, 111], dtype=torch.int32, device=q.device)

    out_npu, _ = _run_cgdr_310(
        q,
        k,
        v,
        g,
        beta,
        initial_state,
        output_final_state=False,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=True,
    )

    monkeypatch.setattr(chunk_mod, "_compute_kernel_inputs_from_npu_wy", _torch_wy_reference_for_npu_pipeline)
    out_ref, _ = _run_cgdr_310(
        q,
        k,
        v,
        g,
        beta,
        initial_state,
        output_final_state=False,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=True,
    )

    cos_o = _cosine(out_npu.cpu().float(), out_ref.cpu().float())
    assert cos_o > 0.99, f"out cosine (cu_seqlens)={cos_o}"


def _inverse_split_minimum_chunk_cosine(actual: torch.Tensor, expected: torch.Tensor) -> float:
    assert actual.shape == expected.shape, "Shape mismatch must not be hidden by reshaping"
    assert torch.isfinite(actual).all().item() and torch.isfinite(expected).all().item()
    actual_rows = actual.double().reshape(-1, CHUNK_SIZE * actual.shape[-1])
    expected_rows = expected.double().reshape_as(actual_rows)
    actual_norm = actual_rows.norm(dim=-1)
    expected_norm = expected_rows.norm(dim=-1)
    both_zero = (actual_norm == 0) & (expected_norm == 0)
    similarity = torch.nn.functional.cosine_similarity(actual_rows, expected_rows, dim=-1, eps=1e-30)
    similarity = torch.where(both_zero, torch.ones_like(similarity), similarity)
    return similarity.min().item()


def _make_inverse_split_inputs_cpu(batch: int, tokens: int, decay: float) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator().manual_seed(42)
    q = (torch.randn(batch, tokens, KEY_HEADS, HEAD_DIM, generator=generator) * 0.05).half()
    direction = torch.nn.functional.normalize(torch.randn(batch, 1, KEY_HEADS, HEAD_DIM, generator=generator), dim=-1)
    k = direction.expand(batch, tokens, KEY_HEADS, HEAD_DIM).contiguous().half()
    v = (torch.randn(batch, tokens, VALUE_HEADS, HEAD_DIM, generator=generator) * 0.1).half()
    g = torch.full((batch, tokens, VALUE_HEADS), -decay, dtype=torch.float32)
    beta = torch.full((batch, tokens, VALUE_HEADS), 0.8, dtype=torch.float16)
    return q, k, v, g, beta


def _inverse_split_reference_cpu(inputs: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
    q, k, v, g, beta = inputs
    batch, tokens = k.shape[:2]
    key_dim, value_dim = k.shape[-1], v.shape[-1]

    # Independent FP64 CPU oracle on the actual FP16 inputs. No NPU fallback
    # and no dependency on the native inverse/split implementation.
    key = k.repeat_interleave(VALUE_HEADS // KEY_HEADS, dim=2).transpose(1, 2).double()
    key = key.reshape(batch, VALUE_HEADS, -1, CHUNK_SIZE, key_dim)
    value = v.transpose(1, 2).double().reshape(batch, VALUE_HEADS, -1, CHUNK_SIZE, value_dim)
    beta_rows = beta.transpose(1, 2).double().reshape(batch, VALUE_HEADS, -1, CHUNK_SIZE)
    cumulative_g = g.transpose(1, 2).double().reshape_as(beta_rows).cumsum(dim=-1)
    lower_decay = (cumulative_g.unsqueeze(-1) - cumulative_g.unsqueeze(-2)).tril(diagonal=-1).exp()
    key_beta = key * beta_rows.unsqueeze(-1)
    a = -(key_beta @ key.transpose(-1, -2) * lower_decay).tril(diagonal=-1)
    assert (a.abs().sum(dim=-1).amax(dim=-1) >= ROW_SUM_THRESHOLD).all(), "Inputs must exercise the large-row-sum gate"
    system = torch.eye(CHUNK_SIZE, dtype=torch.float64) - a
    w_ref = torch.linalg.solve_triangular(system, key_beta * cumulative_g.exp().unsqueeze(-1), upper=False)
    u_ref = torch.linalg.solve_triangular(system, value * beta_rows.unsqueeze(-1), upper=False)
    w_ref = w_ref.reshape(batch, VALUE_HEADS, tokens, key_dim).half()
    u_ref = u_ref.reshape(batch, VALUE_HEADS, tokens, value_dim).half()
    expected_g = cumulative_g.reshape(batch, VALUE_HEADS, tokens).float()
    return q.transpose(1, 2), k.transpose(1, 2), w_ref, u_ref, expected_g


@pytest.mark.parametrize("batch,tokens", [(1, 64), (1, 832), (1, 1280), (4, 128), (4, 2048)])
@pytest.mark.parametrize("decay", [0.001, 0.1, 0.3])
def test_inverse_split_large_row_sum_repeated(batch: int, tokens: int, decay: float):
    enable_custom_op()
    cpu_inputs = _make_inverse_split_inputs_cpu(batch, tokens, decay)
    reference = _inverse_split_reference_cpu(cpu_inputs)
    inputs = tuple(tensor.npu() for tensor in cpu_inputs)
    first: tuple[torch.Tensor, ...] | None = None
    for _ in range(REPEAT_COUNT):
        output = torch.ops._C_ascend.chunk_gated_delta_rule_compute_wy(*inputs, CHUNK_SIZE)
        torch.npu.synchronize()
        current = tuple(tensor.cpu() for tensor in output)
        assert len(current) == 5
        assert all(torch.isfinite(tensor).all().item() for tensor in current)
        torch.testing.assert_close(current[0], reference[0], rtol=0, atol=0)
        torch.testing.assert_close(current[1], reference[1], rtol=0, atol=0)
        torch.testing.assert_close(current[4], reference[4], rtol=1e-5, atol=1e-5)
        assert _inverse_split_minimum_chunk_cosine(current[2], reference[2]) >= COSINE_THRESHOLD
        assert _inverse_split_minimum_chunk_cosine(current[3], reference[3]) >= COSINE_THRESHOLD
        if first is not None:
            assert all(torch.equal(left, right) for left, right in zip(current, first))
        else:
            first = current


@pytest.mark.parametrize("key_dim,value_dim", [(64, 64), (64, 128), (128, 64), (128, 128)])
@pytest.mark.parametrize("decay", [0.01, 0.03])
def test_inverse_split_low_frobenius_large_row_sum_repeated(key_dim: int, value_dim: int, decay: float):
    """Distributed coefficients rejected by row norm but admitted by energy."""
    enable_custom_op()
    generator = torch.Generator().manual_seed(42)
    batch, tokens = 1, 128
    q = (torch.randn(batch, tokens, KEY_HEADS, key_dim, generator=generator) * 0.05).half()
    k = torch.nn.functional.normalize(
        torch.randn(batch, tokens, KEY_HEADS, key_dim, generator=generator), dim=-1
    ).half()
    v = (torch.randn(batch, tokens, VALUE_HEADS, value_dim, generator=generator) * 0.1).half()
    g = torch.full((batch, tokens, VALUE_HEADS), -decay, dtype=torch.float32)
    beta = torch.full((batch, tokens, VALUE_HEADS), 0.5, dtype=torch.float16)
    cpu_inputs = q, k, v, g, beta
    # Native Gram stages beta*K in half. This fixture has a generous margin
    # from the energy boundary; it is not an exact CPU simulation of Mmad.
    key = k.repeat_interleave(VALUE_HEADS // KEY_HEADS, dim=2).transpose(1, 2).float()
    key = key.reshape(-1, CHUNK_SIZE, key_dim)
    br = beta.transpose(1, 2).float().reshape(-1, CHUNK_SIZE)
    cg = g.transpose(1, 2).reshape_as(br).cumsum(-1)
    a = -((key * br.unsqueeze(-1)).half().float() @ key.transpose(-1, -2))
    a = (a * (cg.unsqueeze(-1) - cg.unsqueeze(-2)).tril(-1).exp()).tril(-1)
    assert (a.abs().sum(-1).amax(-1) >= ROW_SUM_THRESHOLD).all().item()
    assert (a.square().sum((-1, -2)) < FROB_SQUARED_THRESHOLD * 0.9).all().item()
    reference = _inverse_split_reference_cpu(cpu_inputs)
    inputs = tuple(tensor.npu() for tensor in cpu_inputs)
    first: tuple[torch.Tensor, ...] | None = None
    for _ in range(REPEAT_COUNT):
        output = torch.ops._C_ascend.chunk_gated_delta_rule_compute_wy(*inputs, CHUNK_SIZE)
        torch.npu.synchronize()
        current = tuple(tensor.cpu() for tensor in output)
        assert all(torch.isfinite(tensor).all().item() for tensor in current)
        torch.testing.assert_close(current[0], reference[0], rtol=0, atol=0)
        torch.testing.assert_close(current[1], reference[1], rtol=0, atol=0)
        torch.testing.assert_close(current[4], reference[4], rtol=1e-5, atol=1e-5)
        assert _inverse_split_minimum_chunk_cosine(current[2], reference[2]) >= COSINE_THRESHOLD
        assert _inverse_split_minimum_chunk_cosine(current[3], reference[3]) >= COSINE_THRESHOLD
        if first is not None:
            assert all(torch.equal(left, right) for left, right in zip(current, first))
        else:
            first = current
