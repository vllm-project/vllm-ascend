from unittest.mock import patch

import pytest
import torch
import torch_npu

from vllm_ascend._310p.ops.fla.chunk_gated_delta_rule import (
    CHUNK_SIZE,
    _pad_varlen_to_chunk,
    _unpad_chunk_output,
    chunk_gated_delta_rule_pytorch,
)


def _cpu_rms_norm(x, weight, eps):
    """CPU fallback for torch_npu.npu_rms_norm used by l2norm_310p on CPU runners."""
    orig_dtype = x.dtype
    x32 = x.float()
    var = x32.pow(2).mean(-1, keepdim=True)
    x32 = x32 * torch.rsqrt(var + eps)
    out = (x32 * weight.float()).to(orig_dtype)
    return out, None


@pytest.fixture(autouse=True)
def _mock_npu_rms_norm():
    # conftest stubs npu_rms_norm with a bare MagicMock(); override with a CPU impl.
    with patch.object(torch_npu, "npu_rms_norm", side_effect=_cpu_rms_norm, create=True):
        yield


@pytest.mark.parametrize("total_tokens", [7, 64])
def test_chunk_gated_delta_rule_310_output_shape_and_dtype(total_tokens):
    torch.manual_seed(0)

    bsz = 2
    num_qk_heads = 2
    num_v_heads = 4
    kdim = 16
    vdim = 12

    q = torch.randn(bsz, total_tokens, num_qk_heads, kdim, dtype=torch.float16)
    k = torch.randn(bsz, total_tokens, num_qk_heads, kdim, dtype=torch.float16)
    v = torch.randn(bsz, total_tokens, num_v_heads, vdim, dtype=torch.float16)
    g = -0.2 * torch.rand(bsz, total_tokens, num_v_heads, dtype=torch.float32)
    beta = (0.15 + 0.35 * torch.rand(bsz, total_tokens, num_v_heads, dtype=torch.float32)).to(torch.float16)
    initial_state = torch.randn(bsz, num_v_heads, vdim, kdim, dtype=torch.float16)

    out, final_state = chunk_gated_delta_rule_pytorch(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=initial_state,
        output_final_state=True,
        cu_seqlens=None,
        head_first=False,
        use_qk_l2norm_in_kernel=True,
    )

    assert out.shape == v.shape
    assert out.dtype == v.dtype
    assert final_state is not None
    assert final_state.shape == initial_state.shape
    assert final_state.dtype == torch.float32


def test_chunk_gated_delta_rule_310_varlen_path():
    torch.manual_seed(0)

    bsz = 1
    total_tokens = 9
    num_qk_heads = 2
    num_v_heads = 4
    kdim = 16
    vdim = 12

    q = torch.randn(bsz, total_tokens, num_qk_heads, kdim, dtype=torch.float16)
    k = torch.randn(bsz, total_tokens, num_qk_heads, kdim, dtype=torch.float16)
    v = torch.randn(bsz, total_tokens, num_v_heads, vdim, dtype=torch.float16)
    g = -0.2 * torch.rand(bsz, total_tokens, num_v_heads, dtype=torch.float32)
    beta = (0.15 + 0.35 * torch.rand(bsz, total_tokens, num_v_heads, dtype=torch.float32)).to(torch.float16)
    cu_seqlens = torch.tensor([0, 4, 9], dtype=torch.long)
    initial_state = torch.randn(2, num_v_heads, vdim, kdim, dtype=torch.float16)

    out, final_state = chunk_gated_delta_rule_pytorch(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=initial_state,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        head_first=False,
        use_qk_l2norm_in_kernel=False,
    )

    assert out.shape == v.shape
    assert final_state is not None
    assert final_state.shape == initial_state.shape


def test_chunk_gated_delta_rule_310_varlen_tnd_path():
    torch.manual_seed(0)

    total_tokens = 9
    num_qk_heads = 2
    num_v_heads = 4
    kdim = 16
    vdim = 12

    q_tnd = torch.randn(total_tokens, num_qk_heads, kdim, dtype=torch.float16)
    k_tnd = torch.randn(total_tokens, num_qk_heads, kdim, dtype=torch.float16)
    v_tnd = torch.randn(total_tokens, num_v_heads, vdim, dtype=torch.float16)
    g_tnd = -0.2 * torch.rand(total_tokens, num_v_heads, dtype=torch.float32)
    beta_tnd = (0.15 + 0.35 * torch.rand(total_tokens, num_v_heads, dtype=torch.float32)).to(torch.float16)
    cu_seqlens = torch.tensor([0, 4, 9], dtype=torch.long)
    initial_state = torch.randn(2, num_v_heads, vdim, kdim, dtype=torch.float16)

    out_tnd, final_state_tnd = chunk_gated_delta_rule_pytorch(
        q=q_tnd,
        k=k_tnd,
        v=v_tnd,
        g=g_tnd,
        beta=beta_tnd,
        initial_state=initial_state,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        head_first=False,
        use_qk_l2norm_in_kernel=False,
    )

    out_bthd, final_state_bthd = chunk_gated_delta_rule_pytorch(
        q=q_tnd.unsqueeze(0),
        k=k_tnd.unsqueeze(0),
        v=v_tnd.unsqueeze(0),
        g=g_tnd.unsqueeze(0),
        beta=beta_tnd.unsqueeze(0),
        initial_state=initial_state,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        head_first=False,
        use_qk_l2norm_in_kernel=False,
    )

    assert out_tnd.shape == v_tnd.shape
    torch.testing.assert_close(out_tnd, out_bthd[0], rtol=1e-3, atol=1e-3)
    assert final_state_tnd is not None
    assert final_state_bthd is not None
    torch.testing.assert_close(final_state_tnd, final_state_bthd, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("column_offsets", [False, True])
def test_packed_padding_and_chunk_indices_share_sequence_offsets(column_offsets):
    tokens = torch.arange(129).reshape(1, 129, 1, 1)
    gates = tokens[..., 0]
    cu_seqlens = torch.tensor([0, 1, 1, 66, 129])
    if column_offsets:
        cu_seqlens = cu_seqlens.unsqueeze(-1)

    _, _, padded, _, _, metadata = _pad_varlen_to_chunk(tokens, tokens, tokens, gates, gates, cu_seqlens, CHUNK_SIZE)

    assert metadata.padded_offsets == [0, 64, 192, 256]
    assert metadata.chunk_indices == [0, 0, 1, 0, 1, 1, 2, 0]
    assert metadata.output_ranges == [(0, 1, 0), (1, 66, 64), (66, 129, 192)]
    assert metadata.state_rows == [0, 2, 3]
    torch.testing.assert_close(_unpad_chunk_output(padded, metadata.output_ranges, 129, False), tokens)
    torch.testing.assert_close(_unpad_chunk_output(padded, metadata.output_ranges, 129, True), tokens[0])
