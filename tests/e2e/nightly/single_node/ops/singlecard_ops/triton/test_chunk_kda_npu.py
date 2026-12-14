# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: ignore-errors
"""Precision tests for vllm's chunk_kda Triton operator on NPU.

Compares chunk_kda against a naive recurrent reference (float32).
"""

import pytest
import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.kda.kda import chunk_kda

DEVICE = "npu"

NPU_RMSE_RATIO_O = 0.005
NPU_RMSE_RATIO_HT = 0.005


def reference_l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    dtype = x.dtype
    x = x.to(torch.float32)
    return (x * torch.rsqrt(torch.sum(x * x, dim=-1, keepdim=True) + eps)).to(dtype)


def naive_recurrent_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Naive recurrent KDA reference, ported from FLA's naive.py."""
    dtype = v.dtype
    B, T, H, K, V = *q.shape, v.shape[-1]
    if scale is None:
        scale = K**-0.5

    q, k, v, g, beta = map(lambda x: x.to(torch.float), [q, k, v, g, beta])
    q = q * scale

    S = k.new_zeros(B, H, K, V).to(q)
    if initial_state is not None:
        S += initial_state
    o = torch.zeros_like(v)
    for i in range(T):
        q_i, k_i, v_i, g_i, b_i = q[:, i], k[:, i], v[:, i], g[:, i], beta[:, i]
        S = S * g_i[..., None].exp()
        S = S + torch.einsum(
            "bhk,bhv->bhkv",
            b_i[..., None] * k_i,
            v_i - (k_i[..., None] * S).sum(-2),
        )
        o[:, i] = torch.einsum("bhk,bhkv->bhv", q_i, S)
    if not output_final_state:
        S = None
    return o.to(dtype), S


def assert_close(
    name: str,
    ref: torch.Tensor,
    tri: torch.Tensor,
    ratio: float,
    err_atol: float = 1e-6,
):
    """RMSE-based relative error comparison."""
    abs_err = (ref.detach() - tri.detach()).flatten().abs().max().item()
    rmse_diff = (ref.detach() - tri.detach()).flatten().square().mean().sqrt().item()
    rmse_base = ref.detach().flatten().square().mean().sqrt().item()
    rel_err = rmse_diff / (rmse_base + 1e-8)
    print(f"{name:>4} | abs={abs_err:.6f} | rmse={rel_err:.6f} | thr={ratio}")
    if abs_err <= err_atol:
        return
    assert not torch.isnan(ref).any(), f"{name}: NaN detected in ref"
    assert not torch.isnan(tri).any(), f"{name}: NaN detected in tri"
    assert rel_err < ratio, f"{name}: max abs err {abs_err:.6f}, rmse ratio {rel_err:.6f} >= {ratio}"


_TRITON_TOLERANCES: dict[torch.dtype, tuple[float, float, float]] = {
    torch.float16: (2**-9, 2**-9, 0.1),
    torch.bfloat16: (2**-6, 2**-6, 1.0),
    torch.float32: (2**-10, 2**-16, 0.01),
}


def assert_triton_accuracy(name: str, ref: torch.Tensor, actual: torch.Tensor) -> None:
    """Validate Ascend Triton mixed-tolerance standard (>=99% within atol+rtol*|ref|, max_abs<=cap)."""
    rtol, atol, max_abs_cap = _TRITON_TOLERANCES[actual.dtype]
    ref_f = ref.detach().float()
    act_f = actual.detach().float()
    assert not torch.isnan(ref_f).any(), f"{name}: NaN in reference"
    assert not torch.isnan(act_f).any(), f"{name}: NaN in actual"
    diff = (act_f - ref_f).abs()
    pass_ratio = (diff <= (atol + rtol * ref_f.abs())).float().mean().item()
    max_abs = diff.max().item()
    assert pass_ratio >= 0.99, f"{name}: pass_ratio={pass_ratio:.6f} < 0.99 (rtol={rtol}, atol={atol})"
    assert max_abs <= max_abs_cap, f"{name}: max_abs={max_abs:.6f} > {max_abs_cap}"


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
@pytest.mark.parametrize(
    ("H", "D", "cu_seqlens", "dtype"),
    [
        pytest.param(
            *test,
            id="H{}-D{}-cu{}-{}".format(*test),
        )
        for test in [
            (32, 128, [0, 64], torch.float16),
            (32, 128, [0, 1024], torch.float16),
            (32, 128, [0, 15], torch.float16),
            (32, 128, [0, 256, 512, 768, 1024], torch.float16),
            (32, 128, [0, 15, 100, 300, 1200], torch.float16),
            (64, 128, [0, 256, 500, 1000], torch.float16),
            (32, 128, [0, 8192], torch.float16),
            (32, 128, [0, 256, 500, 1000], torch.bfloat16),
            (32, 128, [0, 4096], torch.float16),
        ]
    ],
)
@pytest.mark.skip_global_cleanup
@torch.inference_mode()
def test_chunk_kda(
    H: int,
    D: int,
    cu_seqlens: list[int],
    dtype: torch.dtype,
):
    T = cu_seqlens[-1]
    torch.manual_seed(42)
    B = 1
    cu_seqlens_t = torch.LongTensor(cu_seqlens).to(DEVICE)
    N = len(cu_seqlens) - 1

    q = torch.randn(B, T, H, D, dtype=dtype, device=DEVICE)
    k = torch.randn(B, T, H, D, dtype=dtype, device=DEVICE)
    v = torch.randn(B, T, H, D, dtype=dtype, device=DEVICE)
    g = F.logsigmoid(torch.randn(B, T, H, D, dtype=torch.float32, device=DEVICE)).to(dtype)
    beta = torch.rand(B, T, H, dtype=dtype, device=DEVICE).sigmoid()
    h0 = torch.randn(N, H, D, D, dtype=torch.float32, device=DEVICE)

    ref_outputs = []
    ref_states = []
    for i in range(N):
        s, e = cu_seqlens[i], cu_seqlens[i + 1]
        q_i = reference_l2norm(q[:, s:e].contiguous())
        k_i = reference_l2norm(k[:, s:e].contiguous())
        o_i, ht_i = naive_recurrent_kda(
            q_i,
            k_i,
            v[:, s:e],
            g[:, s:e],
            beta[:, s:e],
            initial_state=h0[i],
            output_final_state=True,
        )
        ref_outputs.append(o_i)
        ref_states.append(ht_i)
    ref_o = torch.cat(ref_outputs, dim=1)
    ref_ht = torch.cat(ref_states, dim=0)

    # h0 transposed to (V, K) layout for the kernel; naive uses (K, V)
    tri_o, tri_ht = chunk_kda(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        initial_state=h0.transpose(-1, -2).contiguous().clone(),
        output_final_state=True,
        cu_seqlens=cu_seqlens_t,
        use_qk_l2norm_in_kernel=True,
    )

    assert not torch.isnan(tri_o).any(), "Triton output o contains NaN"
    assert not torch.isnan(tri_ht).any(), "Triton output ht contains NaN"
    assert_close("o", ref_o, tri_o, NPU_RMSE_RATIO_O)
    assert_close("ht", ref_ht, tri_ht.transpose(-1, -2).contiguous(), NPU_RMSE_RATIO_HT)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize(
    ("dtype", "ckpt_dtype"),
    [
        (torch.float16, torch.float16),
        (torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, torch.float32),
    ],
)
@pytest.mark.parametrize(
    ("cu_seqlens", "ckpt_offsets_host"),
    [([0, 1024], [256]), ([0, 300, 700, 1024], [128, 256, 192])],
)
@pytest.mark.skip_global_cleanup
@torch.inference_mode()
def test_chunk_kda_checkpoint_resume_equivalence(
    dtype: torch.dtype, ckpt_dtype: torch.dtype, cu_seqlens: list[int], ckpt_offsets_host: list[int]
):
    torch.manual_seed(42)
    B, T, H, D, N = 1, cu_seqlens[-1], 32, 128, len(cu_seqlens) - 1
    q = torch.randn(B, T, H, D, dtype=dtype, device=DEVICE)
    k = torch.randn(B, T, H, D, dtype=dtype, device=DEVICE)
    v = torch.randn(B, T, H, D, dtype=dtype, device=DEVICE)
    g = F.logsigmoid(torch.randn(B, T, H, D, dtype=torch.float32, device=DEVICE)).to(dtype)
    beta = torch.rand(B, T, H, dtype=dtype, device=DEVICE).sigmoid()
    h0 = torch.randn(N, H, D, D, dtype=torch.float32, device=DEVICE)

    cu_t = torch.tensor(cu_seqlens, dtype=torch.int32, device=DEVICE)
    ref_o, ref_ht = chunk_kda(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        initial_state=h0.transpose(-1, -2).contiguous().clone(),
        output_final_state=True,
        cu_seqlens=cu_t,
        use_qk_l2norm_in_kernel=True,
    )

    ckpt_state = torch.zeros((N, H, D, D), dtype=ckpt_dtype, device=DEVICE)
    cold_o, cold_ht = chunk_kda(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        initial_state=h0.transpose(-1, -2).contiguous().clone(),
        output_final_state=True,
        cu_seqlens=cu_t,
        use_qk_l2norm_in_kernel=True,
        checkpoint_state=ckpt_state,
        checkpoint_offsets=torch.tensor(ckpt_offsets_host, dtype=torch.int32, device=DEVICE),
    )
    assert not torch.isnan(ckpt_state).any() and float(ckpt_state.abs().max().item()) > 0.0
    # Preserving the FP32 accumulator keeps cold execution bit-exact with checkpoint-disabled.
    assert torch.equal(cold_o, ref_o)
    assert torch.equal(cold_ht, ref_ht)

    for idx in range(N):
        s, e = cu_seqlens[idx] + ckpt_offsets_host[idx], cu_seqlens[idx + 1]
        resume_o, resume_ht = chunk_kda(
            q=q[:, s:e].contiguous().clone(),
            k=k[:, s:e].contiguous().clone(),
            v=v[:, s:e].contiguous().clone(),
            g=g[:, s:e].contiguous().clone(),
            beta=beta[:, s:e].contiguous().clone(),
            initial_state=ckpt_state[idx : idx + 1].float().contiguous(),
            output_final_state=True,
            cu_seqlens=torch.tensor([0, e - s], dtype=torch.int32, device=DEVICE),
            use_qk_l2norm_in_kernel=True,
        )
        if ckpt_dtype == torch.float32:
            assert torch.equal(resume_o, ref_o[:, s:e])
            assert torch.equal(resume_ht, ref_ht[idx : idx + 1])
        else:
            assert_triton_accuracy("resume_o", ref_o[:, s:e], resume_o)
            assert_triton_accuracy("resume_ht", ref_ht[idx : idx + 1], resume_ht)
            assert_close("resume_o", ref_o[:, s:e], resume_o, NPU_RMSE_RATIO_O)
            assert_close("resume_ht", ref_ht[idx : idx + 1], resume_ht, NPU_RMSE_RATIO_HT)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.skip_global_cleanup
@torch.inference_mode()
def test_chunk_kda_checkpoint_zero_offset_guard(dtype: torch.dtype):
    torch.manual_seed(43)
    cu_seqlens = [0, 200, 700, 1024]
    ckpt_offsets_host = [0, 256, 0]
    B, T, H, D, N = 1, cu_seqlens[-1], 8, 128, len(cu_seqlens) - 1
    q = torch.randn(B, T, H, D, dtype=dtype, device=DEVICE)
    k = torch.randn(B, T, H, D, dtype=dtype, device=DEVICE)
    v = torch.randn(B, T, H, D, dtype=dtype, device=DEVICE)
    g = F.logsigmoid(torch.randn(B, T, H, D, dtype=torch.float32, device=DEVICE)).to(dtype)
    beta = torch.rand(B, T, H, dtype=dtype, device=DEVICE).sigmoid()
    h0 = torch.randn(N, H, D, D, dtype=torch.float32, device=DEVICE)
    cu_t = torch.tensor(cu_seqlens, dtype=torch.int32, device=DEVICE)

    ref_o, ref_ht = chunk_kda(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        initial_state=h0.transpose(-1, -2).contiguous().clone(),
        output_final_state=True,
        cu_seqlens=cu_t,
        use_qk_l2norm_in_kernel=True,
    )

    sentinel = -7.5
    ckpt_state = torch.full((N, H, D, D), sentinel, dtype=dtype, device=DEVICE)
    cold_o, cold_ht = chunk_kda(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        initial_state=h0.transpose(-1, -2).contiguous().clone(),
        output_final_state=True,
        cu_seqlens=cu_t,
        use_qk_l2norm_in_kernel=True,
        checkpoint_state=ckpt_state,
        checkpoint_offsets=torch.tensor(ckpt_offsets_host, dtype=torch.int32, device=DEVICE),
    )

    for idx, offset in enumerate(ckpt_offsets_host):
        s, e = cu_seqlens[idx], cu_seqlens[idx + 1]
        if offset == 0:
            assert torch.equal(ckpt_state[idx], torch.full_like(ckpt_state[idx], sentinel))
            assert torch.equal(cold_o[:, s:e], ref_o[:, s:e])
            assert torch.equal(cold_ht[idx], ref_ht[idx])
        else:
            assert not torch.isnan(ckpt_state[idx]).any()
            assert not torch.equal(ckpt_state[idx], torch.full_like(ckpt_state[idx], sentinel))
            assert torch.equal(cold_o[:, s:e], ref_o[:, s:e])
            assert torch.equal(cold_ht[idx], ref_ht[idx])
            naive_o, naive_ht = naive_recurrent_kda(
                reference_l2norm(q[:, s:e].contiguous()),
                reference_l2norm(k[:, s:e].contiguous()),
                v[:, s:e],
                g[:, s:e],
                beta[:, s:e],
                initial_state=h0[idx],
                output_final_state=True,
            )
            assert_triton_accuracy("cold_o_vs_naive", naive_o, cold_o[:, s:e])
            assert_close("cold_o_vs_naive", naive_o, cold_o[:, s:e], NPU_RMSE_RATIO_O)
            assert_close("cold_ht_vs_naive", naive_ht, cold_ht[idx : idx + 1].transpose(-1, -2), NPU_RMSE_RATIO_HT)
            resume_o, resume_ht = chunk_kda(
                q=q[:, s + offset : e].contiguous().clone(),
                k=k[:, s + offset : e].contiguous().clone(),
                v=v[:, s + offset : e].contiguous().clone(),
                g=g[:, s + offset : e].contiguous().clone(),
                beta=beta[:, s + offset : e].contiguous().clone(),
                initial_state=ckpt_state[idx : idx + 1].float().contiguous(),
                output_final_state=True,
                cu_seqlens=torch.tensor([0, e - (s + offset)], dtype=torch.int32, device=DEVICE),
                use_qk_l2norm_in_kernel=True,
            )
            assert_triton_accuracy("resume_o_vs_ref", ref_o[:, s + offset : e], resume_o)
            assert_triton_accuracy("resume_ht_vs_ref", ref_ht[idx : idx + 1], resume_ht)
            assert_close("resume_o_vs_naive", naive_o[:, offset:], resume_o, NPU_RMSE_RATIO_O)
            assert_close("resume_ht_vs_naive", naive_ht, resume_ht.transpose(-1, -2), NPU_RMSE_RATIO_HT)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("D", [192, 256])
@pytest.mark.skip_global_cleanup
@torch.inference_mode()
def test_chunk_kda_checkpoint_wide_head_dim(D: int):
    torch.manual_seed(44)
    B, T, H, ckpt_offset = 1, 320, 4, 128
    dtype = torch.bfloat16
    q = torch.randn(B, T, H, D, dtype=dtype, device=DEVICE)
    k = torch.randn(B, T, H, D, dtype=dtype, device=DEVICE)
    v = torch.randn(B, T, H, D, dtype=dtype, device=DEVICE)
    g = F.logsigmoid(torch.randn(B, T, H, D, dtype=torch.float32, device=DEVICE)).to(dtype)
    beta = torch.rand(B, T, H, dtype=dtype, device=DEVICE).sigmoid()
    h0 = torch.randn(1, H, D, D, dtype=torch.float32, device=DEVICE)
    h0_vk = h0.transpose(-1, -2).contiguous()

    cu_full = torch.tensor([0, T], dtype=torch.int32, device=DEVICE)
    ref_o, ref_ht = chunk_kda(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        initial_state=h0_vk.clone(),
        output_final_state=True,
        cu_seqlens=cu_full,
        use_qk_l2norm_in_kernel=True,
    )
    ckpt_state = torch.full((1, H, D, D), -7.5, dtype=dtype, device=DEVICE)
    cold_o, cold_ht = chunk_kda(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        initial_state=h0_vk.clone(),
        output_final_state=True,
        cu_seqlens=cu_full,
        use_qk_l2norm_in_kernel=True,
        checkpoint_state=ckpt_state,
        checkpoint_offsets=torch.tensor([ckpt_offset], dtype=torch.int32, device=DEVICE),
    )
    assert torch.equal(cold_o, ref_o)
    assert torch.equal(cold_ht, ref_ht)
    _, prefix_ht = chunk_kda(
        q=q[:, :ckpt_offset].contiguous().clone(),
        k=k[:, :ckpt_offset].contiguous().clone(),
        v=v[:, :ckpt_offset].contiguous().clone(),
        g=g[:, :ckpt_offset].contiguous().clone(),
        beta=beta[:, :ckpt_offset].contiguous().clone(),
        initial_state=h0_vk.clone(),
        output_final_state=True,
        cu_seqlens=torch.tensor([0, ckpt_offset], dtype=torch.int32, device=DEVICE),
        use_qk_l2norm_in_kernel=True,
    )
    assert torch.equal(ckpt_state, prefix_ht.to(dtype))

    resume_o, resume_ht = chunk_kda(
        q=q[:, ckpt_offset:].contiguous().clone(),
        k=k[:, ckpt_offset:].contiguous().clone(),
        v=v[:, ckpt_offset:].contiguous().clone(),
        g=g[:, ckpt_offset:].contiguous().clone(),
        beta=beta[:, ckpt_offset:].contiguous().clone(),
        initial_state=ckpt_state.float().contiguous(),
        output_final_state=True,
        cu_seqlens=torch.tensor([0, T - ckpt_offset], dtype=torch.int32, device=DEVICE),
        use_qk_l2norm_in_kernel=True,
    )
    assert_triton_accuracy("wide_resume_o", ref_o[:, ckpt_offset:], resume_o)
    assert_triton_accuracy("wide_resume_ht", ref_ht, resume_ht)
    assert_close("wide_resume_o", ref_o[:, ckpt_offset:], resume_o, NPU_RMSE_RATIO_O)
    assert_close("wide_resume_ht", ref_ht, resume_ht, NPU_RMSE_RATIO_HT)
