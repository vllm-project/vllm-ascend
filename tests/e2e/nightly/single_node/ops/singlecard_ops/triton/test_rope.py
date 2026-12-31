import gc

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.rope import (
    rope_forward_triton,
    rope_forward_triton_siso,
)


@pytest.fixture(scope="module", autouse=True)
def _collect_garbage_after_module():
    yield
    gc.collect()


IS_NEOX_STYLE = [True, False]
DTYPES = [torch.bfloat16, torch.float16]
MAX_POSITION_EMBEDDINGS = [262144]

ORDINARY_ROPE_CASES = [
    pytest.param(*shape, dtype, is_neox, id=f"{name}-{dtype}-neox={is_neox}")
    for shape, name, neox_for_bf16 in (
        ((1, 64, 1, 64, 64), "small-full-rope", False),
        ((16, 96, 8, 64, 32), "q-head-tail-partial-rope", True),
        ((16, 64, 1, 128, 128), "full-rope-head128", False),
        ((16, 96, 8, 256, 256), "full-rope-head256", True),
    )
    for dtype, is_neox in ((torch.bfloat16, neox_for_bf16), (torch.float16, not neox_for_bf16))
]


def _ordinary_rope_cases(*, neox_for_bf16: bool) -> list:
    # The two input paths use complementary dtype/layout pairs at each rotary tail.
    tail_cases = [
        pytest.param(*shape, dtype, is_neox, id=f"{name}-{dtype}-neox={is_neox}")
        for shape, name in (
            ((1024, 96, 8, 256, 192), "large-partial-non-pow2-rope"),
            ((16, 64, 1, 128, 96), "non-pow2-cache-sin-offset"),
        )
        for dtype, is_neox in ((torch.bfloat16, neox_for_bf16), (torch.float16, not neox_for_bf16))
    ]
    return tail_cases + ORDINARY_ROPE_CASES


# SISO: use complementary dtype/layout pairs for the small shapes and keep all UB regressions.
SISO_CASES = [
    pytest.param(*shape, dtype, is_neox, id=f"{name}-{dtype}-neox={is_neox}")
    for dtype in DTYPES
    for shape, name, neox_for_bf16 in (
        ((1, 64, 64, 64), "small-full-rope", True),
        ((1024, 64, 256, 192), "large-partial-non-pow2-rope", None),
        ((16, 64, 128, 96), "non-pow2-rotary-dim", False),
        ((16, 64, 128, 128), "a2-non-neox-ub-guard", None),
        ((16, 64, 256, 128), "a2-non-neox-large-head-ub-guard", None),
    )
    for is_neox in IS_NEOX_STYLE
    if neox_for_bf16 is None or is_neox == (neox_for_bf16 == (dtype == torch.bfloat16))
]

SEEDS = [0]
DEVICES = [f"npu:{0}"]
DEFAULT_ATOL = 1e-3
DEFAULT_RTOL = 1e-3
FP8_E4M3_MAX = 448.0
FP8_ROPE_CASES = [
    pytest.param(1, 2, 1, 128, 128, id="single-token-full-rope"),
    pytest.param(17, 8, 1, 128, 64, id="partial-rope"),
    pytest.param(1024, 8, 1, 128, 128, id="multi-row-grid"),
    # Non-power-of-two rotary_dim: triggers sin-offset fix in fp8 kernel
    # path; old code used pad_rope_dim//2=64 instead of rope_dim//2=48
    # for rotary_dim=96 (pad_rope_dim=128).
    pytest.param(17, 8, 1, 128, 96, id="non-pow2-rope"),
    # Large head_dim with non-power-of-two rotary_dim: exercises both the
    # sin-offset fix and UB-based dynamic tile sizing in fp8 path.
    pytest.param(17, 8, 1, 256, 192, id="large-head-non-pow2-rope"),
]


def rotate_neox(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def rotate_gptj(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    x = torch.stack((-x2, x1), dim=-1)
    return x.flatten(-2)


def _rope_pytorch_native(query, key, cos, sin, rope_dim, is_neox_style) -> tuple[torch.Tensor, torch.Tensor | None]:
    """PyTorch-native implementation equivalent to forward()."""
    assert key is not None
    orig_dtype = query.dtype
    query_rot = query[..., :rope_dim].to(torch.float32)
    key_rot = key[..., :rope_dim].to(torch.float32)
    head_size = query.shape[-1]
    if rope_dim < head_size:
        query_pass = query[..., rope_dim:]
        key_pass = key[..., rope_dim:]

    if is_neox_style:
        cos = cos.repeat(1, 2).unsqueeze(-2).to(torch.float32)
        sin = sin.repeat(1, 2).unsqueeze(-2).to(torch.float32)
    else:
        cos = cos.repeat_interleave(2, dim=-1).unsqueeze(-2).to(torch.float32)
        sin = sin.repeat_interleave(2, dim=-1).unsqueeze(-2).to(torch.float32)

    rotate_fn = rotate_neox if is_neox_style else rotate_gptj
    query_rot = query_rot * cos + rotate_fn(query_rot) * sin
    key_rot = key_rot * cos + rotate_fn(key_rot) * sin

    if rope_dim < head_size:
        query = torch.cat((query_rot.to(orig_dtype), query_pass), dim=-1)
        key = torch.cat((key_rot.to(orig_dtype), key_pass), dim=-1)
    else:
        query = query_rot.to(orig_dtype)
        key = key_rot.to(orig_dtype)
    return query, key


def _rope_siso_pytorch_native(query, cos, sin, rope_dim, is_neox_style) -> tuple[torch.Tensor, torch.Tensor | None]:
    """PyTorch-native implementation equivalent to forward()."""
    assert query is not None
    orig_dtype = query.dtype
    query_rot = query[..., :rope_dim].to(torch.float32)
    head_size = query.shape[-1]
    if rope_dim < head_size:
        query_pass = query[..., rope_dim:]

    if is_neox_style:
        cos = cos.repeat(1, 2).unsqueeze(-2).to(torch.float32)
        sin = sin.repeat(1, 2).unsqueeze(-2).to(torch.float32)
    else:
        cos = cos.repeat_interleave(2, dim=-1).unsqueeze(-2).to(torch.float32)
        sin = sin.repeat_interleave(2, dim=-1).unsqueeze(-2).to(torch.float32)

    rotate_fn = rotate_neox if is_neox_style else rotate_gptj
    query_rot = query_rot * cos + rotate_fn(query_rot) * sin

    if rope_dim < head_size:
        query = torch.cat((query_rot.to(orig_dtype), query_pass), dim=-1)
    else:
        query = query_rot.to(orig_dtype)
    return query


def _rope_fp8_pytorch_native(
    query: torch.Tensor,
    key: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    rope_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """PyTorch reference for NeoX RoPE with a direct E4M3 store."""
    half = rope_dim // 2
    cos_sin = cos_sin_cache.index_select(0, positions).to(torch.float32)
    cos = cos_sin[:, :half].unsqueeze(-2)
    sin = cos_sin[:, half:rope_dim].unsqueeze(-2)

    def apply_rope(tensor: torch.Tensor) -> torch.Tensor:
        tensor = tensor.to(torch.float32)
        first = tensor[..., :half]
        second = tensor[..., half:rope_dim]
        rotated = torch.cat(
            (first * cos - second * sin, second * cos + first * sin),
            dim=-1,
        )
        if rope_dim < tensor.shape[-1]:
            rotated = torch.cat((rotated, tensor[..., rope_dim:]), dim=-1)
        return rotated.clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)

    return apply_rope(query), apply_rope(key)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize(
    "num_tokens,num_q_heads,num_k_heads,head_size,rotary_dim,dtype,is_neox_style",
    _ordinary_rope_cases(neox_for_bf16=True),
)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_rotary_embedding_triton_kernel(
    is_neox_style: bool,
    num_tokens: int,
    num_q_heads: int,
    num_k_heads: int,
    head_size: int,
    rotary_dim: int,
    dtype: torch.dtype,
    seed: int,
    device: str,
) -> None:
    torch.manual_seed(seed)
    torch.set_default_device(device)
    sin = torch.randn(num_tokens, rotary_dim // 2, dtype=dtype, device=device)
    cos = torch.randn(num_tokens, rotary_dim // 2, dtype=dtype, device=device)
    q_trt = torch.randn(num_tokens, num_q_heads, head_size, dtype=dtype, device=device)
    k_trt = torch.randn(num_tokens, num_k_heads, head_size, dtype=dtype, device=device)
    q_gold = torch.randn(num_tokens, num_q_heads, head_size, dtype=dtype, device=device)
    k_gold = torch.randn(num_tokens, num_k_heads, head_size, dtype=dtype, device=device)
    q_trt.copy_(q_gold)
    k_trt.copy_(k_gold)
    q_trt, k_trt = rope_forward_triton(q_trt, k_trt, cos, sin, rope_dim=rotary_dim, is_neox_style=is_neox_style)
    q_gold, k_gold = _rope_pytorch_native(q_gold, k_gold, cos, sin, rope_dim=rotary_dim, is_neox_style=is_neox_style)
    # Compare the results.
    torch.testing.assert_close(q_trt.view(q_gold.size()), q_gold, atol=DEFAULT_ATOL, rtol=DEFAULT_RTOL)
    torch.testing.assert_close(k_trt.view(k_gold.size()), k_gold, atol=DEFAULT_ATOL, rtol=DEFAULT_RTOL)
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("max_position_embeddings", MAX_POSITION_EMBEDDINGS)
@pytest.mark.parametrize(
    "num_tokens,num_q_heads,num_k_heads,head_size,rotary_dim,dtype,is_neox_style",
    _ordinary_rope_cases(neox_for_bf16=False),
)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_rotary_embedding_triton_kernel_with_cos_sin_cache(
    max_position_embeddings: int,
    is_neox_style: bool,
    num_tokens: int,
    num_q_heads: int,
    num_k_heads: int,
    head_size: int,
    rotary_dim: int,
    dtype: torch.dtype,
    seed: int,
    device: str,
) -> None:
    torch.manual_seed(seed)
    torch.set_default_device(device)
    cos_sin_cache = torch.randn(max_position_embeddings, rotary_dim, dtype=dtype, device=device)
    positions = torch.randint(low=0, high=max_position_embeddings, size=(num_tokens,), dtype=torch.int64, device=device)
    q_trt = torch.randn(num_tokens, num_q_heads, head_size, dtype=dtype, device=device)
    k_trt = torch.randn(num_tokens, num_k_heads, head_size, dtype=dtype, device=device)
    q_gold = torch.randn(num_tokens, num_q_heads, head_size, dtype=dtype, device=device)
    k_gold = torch.randn(num_tokens, num_k_heads, head_size, dtype=dtype, device=device)
    q_trt.copy_(q_gold)
    k_trt.copy_(k_gold)
    q_trt, k_trt = rope_forward_triton(
        q_trt, k_trt, cos_sin_cache=cos_sin_cache, positions=positions, rope_dim=rotary_dim, is_neox_style=is_neox_style
    )
    cos, sin = cos_sin_cache.index_select(0, positions).chunk(2, dim=-1)
    q_gold, k_gold = _rope_pytorch_native(q_gold, k_gold, cos, sin, rope_dim=rotary_dim, is_neox_style=is_neox_style)
    # Compare the results.
    torch.testing.assert_close(q_trt.view(q_gold.size()), q_gold, atol=DEFAULT_ATOL, rtol=DEFAULT_RTOL)
    torch.testing.assert_close(k_trt.view(k_gold.size()), k_gold, atol=DEFAULT_ATOL, rtol=DEFAULT_RTOL)
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")
@pytest.mark.parametrize(
    "num_tokens,num_q_heads,num_k_heads,head_size,rotary_dim",
    FP8_ROPE_CASES,
)
@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_rotary_embedding_triton_kernel_fp8(
    num_tokens: int,
    num_q_heads: int,
    num_k_heads: int,
    head_size: int,
    rotary_dim: int,
    device: str,
) -> None:
    if get_ascend_device_type() != AscendDeviceType.A5:
        pytest.skip("FP8 RoPE output requires Ascend A5")

    torch.manual_seed(0)
    torch.set_default_device(device)

    max_positions = max(num_tokens, 32)
    inv_freq = 1.0 / (10000 ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=device) / rotary_dim))
    freqs = torch.outer(
        torch.arange(max_positions, dtype=torch.float32, device=device),
        inv_freq,
    )
    cos_sin_cache = torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(torch.bfloat16)
    positions = torch.arange(num_tokens, dtype=torch.int64, device=device)

    query = torch.randn(num_tokens, num_q_heads, head_size, dtype=torch.bfloat16, device=device)
    key = torch.randn(num_tokens, num_k_heads, head_size, dtype=torch.bfloat16, device=device)
    # Position zero has cos=1 and sin=0, so these values exercise the
    # fixed-scale E4M3 clipping path without changing the expected sign.
    query[0, 0, 0] = FP8_E4M3_MAX * 2
    key[0, 0, 0] = -FP8_E4M3_MAX * 2

    expected_query, expected_key = _rope_fp8_pytorch_native(
        query,
        key,
        cos_sin_cache,
        positions,
        rotary_dim,
    )
    actual_query, actual_key = rope_forward_triton(
        query,
        key,
        cos_sin_cache=cos_sin_cache,
        positions=positions,
        rope_dim=rotary_dim,
        out_dtype=torch.float8_e4m3fn,
    )

    assert actual_query.dtype == torch.float8_e4m3fn
    assert actual_key.dtype == torch.float8_e4m3fn
    assert actual_query.shape == query.shape
    assert actual_key.shape == key.shape
    assert actual_query[0, 0, 0].to(torch.float32) == FP8_E4M3_MAX
    assert actual_key[0, 0, 0].to(torch.float32) == -FP8_E4M3_MAX
    torch.testing.assert_close(
        actual_query.to(torch.float32),
        expected_query.to(torch.float32),
        atol=0.125,
        rtol=0.125,
    )
    torch.testing.assert_close(
        actual_key.to(torch.float32),
        expected_key.to(torch.float32),
        atol=0.125,
        rtol=0.125,
    )
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("num_tokens,num_q_heads,head_size,rotary_dim,dtype,is_neox_style", SISO_CASES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_rotary_embedding_triton_kernel_siso(
    is_neox_style: bool,
    num_tokens: int,
    num_q_heads: int,
    head_size: int,
    rotary_dim: int,
    dtype: torch.dtype,
    seed: int,
    device: str,
) -> None:
    torch.manual_seed(seed)
    torch.set_default_device(device)

    if rotary_dim == -1:
        rotary_dim = head_size
    # Skip invalid combinations where rotary_dim > head_size (RoPE cannot
    # rotate more dimensions than the head has).
    if rotary_dim > head_size:
        pytest.skip(f"rotary_dim {rotary_dim} > head_size {head_size}")
    # The current SISO kernel processes all heads in one tile. These
    # non-NeoX shapes have known A2 UB overflow; skip them on A2/A3 pending
    # head tiling and retain coverage on A5.
    if (
        get_ascend_device_type() in (AscendDeviceType.A2, AscendDeviceType.A3)
        and not is_neox_style
        and (num_q_heads, head_size, rotary_dim) in ((64, 128, 128), (64, 256, 128), (64, 256, 192))
    ):
        pytest.skip("SISO RoPE large-head cases are skipped on Ascend A2/A3; pending kernel head tiling")
    sin = torch.randn(num_tokens, rotary_dim // 2, dtype=dtype, device=device)
    cos = torch.randn(num_tokens, rotary_dim // 2, dtype=dtype, device=device)
    q_trt = torch.randn(num_tokens, num_q_heads, head_size, dtype=dtype, device=device)
    q_gold = torch.randn(num_tokens, num_q_heads, head_size, dtype=dtype, device=device)
    q_trt.copy_(q_gold)
    q_trt = rope_forward_triton_siso(q_trt, cos, sin, rope_dim=rotary_dim, is_neox_style=is_neox_style)
    q_gold = _rope_siso_pytorch_native(q_gold, cos, sin, rope_dim=rotary_dim, is_neox_style=is_neox_style)
    # Compare the results.
    torch.testing.assert_close(q_trt.view(q_gold.size()), q_gold, atol=DEFAULT_ATOL, rtol=DEFAULT_RTOL)
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("max_position_embeddings", MAX_POSITION_EMBEDDINGS)
@pytest.mark.parametrize("num_tokens,num_q_heads,head_size,rotary_dim,dtype,is_neox_style", SISO_CASES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_rotary_embedding_triton_kernel_siso_with_cos_sin_cache(
    max_position_embeddings: int,
    is_neox_style: bool,
    num_tokens: int,
    num_q_heads: int,
    head_size: int,
    rotary_dim: int,
    dtype: torch.dtype,
    seed: int,
    device: str,
) -> None:
    torch.manual_seed(seed)
    torch.set_default_device(device)

    if rotary_dim == -1:
        rotary_dim = head_size
    # Skip invalid combinations where rotary_dim > head_size (RoPE cannot
    # rotate more dimensions than the head has).
    if rotary_dim > head_size:
        pytest.skip(f"rotary_dim {rotary_dim} > head_size {head_size}")
    # The current SISO kernel processes all heads in one tile. These
    # non-NeoX shapes have known A2 UB overflow; skip them on A2/A3 pending
    # head tiling and retain coverage on A5.
    if (
        get_ascend_device_type() in (AscendDeviceType.A2, AscendDeviceType.A3)
        and not is_neox_style
        and (num_q_heads, head_size, rotary_dim) in ((64, 128, 128), (64, 256, 128), (64, 256, 192))
    ):
        pytest.skip("SISO RoPE large-head cases are skipped on Ascend A2/A3; pending kernel head tiling")
    cos_sin_cache = torch.randn(max_position_embeddings, rotary_dim, dtype=dtype, device=device)
    positions = torch.randint(low=0, high=max_position_embeddings, size=(num_tokens,), dtype=torch.int64, device=device)
    q_trt = torch.randn(num_tokens, num_q_heads, head_size, dtype=dtype, device=device)
    q_gold = torch.randn(num_tokens, num_q_heads, head_size, dtype=dtype, device=device)
    q_trt.copy_(q_gold)
    q_trt = rope_forward_triton_siso(
        q_trt, cos_sin_cache=cos_sin_cache, positions=positions, rope_dim=rotary_dim, is_neox_style=is_neox_style
    )
    cos, sin = cos_sin_cache.index_select(0, positions).chunk(2, dim=-1)
    q_gold = _rope_siso_pytorch_native(q_gold, cos, sin, rope_dim=rotary_dim, is_neox_style=is_neox_style)
    # Compare the results.
    torch.testing.assert_close(q_trt.view(q_gold.size()), q_gold, atol=DEFAULT_ATOL, rtol=DEFAULT_RTOL)
    gc.collect()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend 950")
@pytest.mark.parametrize("multimodal", [False, True])
@torch.inference_mode()
def test_glm54_siso_rope_graph_replay(multimodal):
    from vllm_ascend.models.glm54.loop import interleaved_rope, mrope_axis_map

    torch.manual_seed(54)
    positions = torch.tensor([0, 1, 127, 512, 6678, 7941, 134999], device="npu")
    if multimodal:
        positions = torch.stack((positions, positions + 17, positions + 63))
    axes = torch.tensor(mrope_axis_map([8, 12, 12]), device="npu")
    frequency = 8000000 ** (-torch.arange(0, 64, 2, device="npu").float() / 64)
    index = torch.randn(positions.shape[-1], 32, 128, dtype=torch.bfloat16, device="npu") * 0.2

    def run():
        cos, sin = interleaved_rope(positions, frequency, axes, index.dtype)
        return rope_forward_triton_siso(index.clone(), cos, sin, rope_dim=64, is_neox_style=False)

    def check(output):
        # SISO consumes the first half of the duplicated MLA rotation cache.
        cos, sin = interleaved_rope(positions, frequency, axes, index.dtype)
        expected = _rope_siso_pytorch_native(index, cos[:, 0, 0, :32], sin[:, 0, 0, :32], 64, False)
        torch.testing.assert_close(output, expected, atol=DEFAULT_ATOL, rtol=DEFAULT_RTOL)

    check(run())
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, capture_error_mode="thread_local", auto_dispatch_capture=True):
        captured = run()
    positions.add_(5)
    graph.replay()
    torch.npu.synchronize()
    check(captured)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize(
    "num_q_heads,head_size,rotary_dim",
    [
        # single-head K, partial rotation (indexer lightweight K projection)
        (1, 128, 64),
        # multi-head Q, partial rotation (indexer Q projection)
        (64, 128, 64),
    ],
)
@pytest.mark.parametrize("num_tokens", [1, 4, 16])
@pytest.mark.parametrize("is_neox_style", [True, False])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_rotary_embedding_triton_kernel_siso_inplace_tail_preservation(
    num_tokens: int,
    num_q_heads: int,
    head_size: int,
    rotary_dim: int,
    is_neox_style: bool,
    dtype: torch.dtype,
    seed: int,
    device: str,
) -> None:
    torch.manual_seed(seed)
    torch.set_default_device(device)
    if rotary_dim > head_size:
        pytest.skip(f"rotary_dim {rotary_dim} > head_size {head_size}")

    # Pre-selected coefficients (indexer path feeds the kernel a pre-rotated cos/sin row).
    cos = torch.randn(num_tokens, rotary_dim // 2, dtype=dtype, device=device)
    sin = torch.randn(num_tokens, rotary_dim // 2, dtype=dtype, device=device)

    # --- contiguous input is rotated in place across successive calls ---
    src = torch.randn(num_tokens, num_q_heads, head_size, dtype=dtype, device=device)
    inp = src.clone()
    expected = _rope_siso_pytorch_native(src.clone(), cos, sin, rotary_dim, is_neox_style)

    out = rope_forward_triton_siso(inp, cos=cos, sin=sin, rope_dim=rotary_dim, is_neox_style=is_neox_style)
    torch.testing.assert_close(out, expected, atol=DEFAULT_ATOL, rtol=DEFAULT_RTOL)
    # In-place contract: the returned tensor aliases the contiguous input, so the
    # caller's original input is mutated (previous tests re-bind q_trt and would
    # still pass if the kernel returned a correct copy while leaving input intact).
    assert out.data_ptr() == inp.data_ptr()
    # The unrotated tail must be preserved exactly.
    if rotary_dim < head_size:
        assert torch.equal(out[..., rotary_dim:], src[..., rotary_dim:])

    # Second call on the already-rotated buffer rotates again and stays aliased.
    expected2 = _rope_siso_pytorch_native(expected.clone(), cos, sin, rotary_dim, is_neox_style)
    out2 = rope_forward_triton_siso(inp, cos=cos, sin=sin, rope_dim=rotary_dim, is_neox_style=is_neox_style)
    torch.testing.assert_close(out2, expected2, atol=DEFAULT_ATOL, rtol=DEFAULT_RTOL)
    assert out2.data_ptr() == inp.data_ptr()

    # --- non-contiguous input is copied; the caller's view stays unchanged ---
    wide = torch.randn(num_tokens, num_q_heads, head_size * 2, dtype=dtype, device=device)
    noncontig = wide[..., ::2]  # non-contiguous view (strides=2 even for 1x1xd)
    noncontig_snapshot = noncontig.clone()
    out3 = rope_forward_triton_siso(noncontig, cos=cos, sin=sin, rope_dim=rotary_dim, is_neox_style=is_neox_style)
    expected3 = _rope_siso_pytorch_native(noncontig_snapshot, cos, sin, rotary_dim, is_neox_style)
    torch.testing.assert_close(out3, expected3, atol=DEFAULT_ATOL, rtol=DEFAULT_RTOL)
    # The wrapper must not mutate the caller's non-contiguous view.
    assert torch.equal(noncontig, noncontig_snapshot)
    # The returned (contiguous copy) keeps the unrotated tail exactly.
    if rotary_dim < head_size:
        assert torch.equal(out3[..., rotary_dim:], noncontig_snapshot[..., rotary_dim:])
