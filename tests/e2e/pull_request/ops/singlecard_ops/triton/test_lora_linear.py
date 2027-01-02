# SPDX-License-Identifier: Apache-2.0

import gc
import itertools
from unittest.mock import patch

import pytest
import torch
from vllm import envs
from vllm.config import LoRAConfig
from vllm.lora.layers.utils import LoRAMapping

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.lora import triton_ops
from vllm_ascend.lora.lora_ops import (
    _LORA_TRITON_BLOCK_K,
    _LORA_TRITON_K_SPLIT,
    _LORA_TRITON_MAX_TOKENS,
    _lora_expand_kernel,
    _lora_expand_sliced_kernel,
    _lora_shrink_splitk_kernel,
)
from vllm_ascend.lora.punica_npu import PunicaWrapperNPU
from vllm_ascend.ops.triton import lora_expand, lora_shrink
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

# TP-local Qwen3.5-27B inference shapes. The single-slice case covers the
# transposed-B path; QKV and QKVZ cover three- and four-slice packed weights.
PROJECTION_SHAPES = {
    "o_proj": (1536, (5120,)),
    "qkv_proj": (5120, (1024, 512, 512)),
    "qkvz_proj": (5120, (1536, 512, 512, 1536)),
}
LORA_CASES = [
    pytest.param(tokens, projection, rank, id=f"{name}-{rank}")
    for tokens, projection, name, ranks in (
        (1, "o_proj", "decode-1", (8, 64)),
        (31, "qkv_proj", "mtp-31", (16, 32)),
        (128, "qkvz_proj", "max-tokens-128", (8, 64)),
    )
    for rank in ranks
]


def _ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


@pytest.fixture(scope="module", autouse=True)
def init_triton_device():
    torch.npu.set_device(0)
    init_device_properties_triton()
    yield
    gc.collect()
    torch.npu.empty_cache()


def _make_packed_weights(
    slice_rank: int,
    hidden_size: int,
    output_slices: tuple[int, ...],
) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor, bool]:
    a_slices = [torch.randn(slice_rank, hidden_size, dtype=torch.bfloat16, device="npu") * 0.01 for _ in output_slices]
    b_slices = [
        torch.randn(output_size, slice_rank, dtype=torch.bfloat16, device="npu") * 0.01 for output_size in output_slices
    ]
    packed_a = torch.cat(a_slices)

    if len(output_slices) == 1:
        return packed_a, b_slices, b_slices[0].contiguous(), True

    total_rank = slice_rank * len(output_slices)
    total_output = sum(output_slices)
    packed_b = torch.zeros(total_rank, total_output, dtype=torch.bfloat16, device="npu")
    rank_start = 0
    output_start = 0
    for output_size, b_slice in zip(output_slices, b_slices):
        packed_b[
            rank_start : rank_start + slice_rank,
            output_start : output_start + output_size,
        ].copy_(b_slice.T)
        rank_start += slice_rank
        output_start += output_size
    return packed_a, b_slices, packed_b, False


def _launch_lora_kernels(
    x: torch.Tensor,
    packed_a: torch.Tensor,
    packed_b: torch.Tensor,
    y: torch.Tensor,
    adapter_mask: torch.Tensor,
    output_slices: tuple[int, ...],
    slice_rank: int,
    scale: float,
    b_transposed: bool,
) -> None:
    token_count = x.size(0)
    total_rank = packed_a.size(0)
    output_size = y.size(1)
    block_m = 16 if token_count <= 8 else 32
    block_n = 1024 if token_count <= 8 and total_rank <= 48 else 512
    workspace = torch.empty(
        _LORA_TRITON_K_SPLIT,
        _LORA_TRITON_MAX_TOKENS,
        total_rank,
        dtype=torch.float32,
        device="npu",
    )

    _lora_shrink_splitk_kernel[(_LORA_TRITON_K_SPLIT, _ceil_div(token_count, block_m))](
        x,
        packed_a,
        workspace,
        token_count,
        x.size(1),
        RANK=total_rank,
        WORKSPACE_TOKENS=_LORA_TRITON_MAX_TOKENS,
        BLOCK_M=block_m,
        BLOCK_K=_LORA_TRITON_BLOCK_K,
        K_SPLIT=_LORA_TRITON_K_SPLIT,
    )

    use_sliced_expand = len(output_slices) > 1 and slice_rank >= 32
    if use_sliced_expand:
        tile_counts = [_ceil_div(size, block_n) for size in output_slices]
        tile_ends = list(itertools.accumulate(tile_counts))
        output_starts = [0, *itertools.accumulate(output_slices)]
        while len(tile_ends) < 4:
            tile_ends.append(tile_ends[-1])
        while len(output_starts) < 5:
            output_starts.append(output_size)
        _lora_expand_sliced_kernel[(sum(tile_counts), _ceil_div(token_count, block_m))](
            workspace,
            packed_b,
            y,
            adapter_mask,
            token_count,
            output_size,
            scale,
            TOTAL_RANK=total_rank,
            SLICE_RANK=slice_rank,
            WORKSPACE_TOKENS=_LORA_TRITON_MAX_TOKENS,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            K_SPLIT=_LORA_TRITON_K_SPLIT,
            TILE_END_0=tile_ends[0],
            TILE_END_1=tile_ends[1],
            TILE_END_2=tile_ends[2],
            OUTPUT_START_1=output_starts[1],
            OUTPUT_START_2=output_starts[2],
            OUTPUT_START_3=output_starts[3],
        )
        return

    _lora_expand_kernel[(_ceil_div(output_size, block_n), _ceil_div(token_count, block_m))](
        workspace,
        packed_b,
        y,
        adapter_mask,
        token_count,
        output_size,
        scale,
        RANK=total_rank,
        WORKSPACE_TOKENS=_LORA_TRITON_MAX_TOKENS,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        K_SPLIT=_LORA_TRITON_K_SPLIT,
        B_TRANSPOSED=b_transposed,
    )


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
@pytest.mark.parametrize("token_count,projection_name,slice_rank", LORA_CASES)
@torch.inference_mode()
def test_lora_linear_triton_accuracy(
    slice_rank: int,
    token_count: int,
    projection_name: str,
) -> None:
    torch.manual_seed(123)
    hidden_size, output_slices = PROJECTION_SHAPES[projection_name]
    x = torch.randn(token_count, hidden_size, dtype=torch.bfloat16, device="npu")
    packed_a, b_slices, packed_b, b_transposed = _make_packed_weights(
        slice_rank,
        hidden_size,
        output_slices,
    )
    y_initial = torch.randn(
        token_count,
        sum(output_slices),
        dtype=torch.bfloat16,
        device="npu",
    )
    y = y_initial.clone()
    adapter_mask = (torch.arange(_LORA_TRITON_MAX_TOKENS, device="npu") % 3 != 1).to(torch.bfloat16)
    scale = 0.5

    _launch_lora_kernels(
        x,
        packed_a,
        packed_b,
        y,
        adapter_mask,
        output_slices,
        slice_rank,
        scale,
        b_transposed,
    )
    torch.npu.synchronize()

    a_slices = packed_a.split(slice_rank)
    deltas = [(x.float() @ a_slice.float().T) @ b_slice.float().T for a_slice, b_slice in zip(a_slices, b_slices)]
    expected = y_initial.float() + torch.cat(deltas, dim=1) * adapter_mask[:token_count, None].float() * scale
    difference = y.float() - expected
    relative_l2 = torch.linalg.vector_norm(difference) / torch.linalg.vector_norm(expected)
    assert relative_l2.item() < 0.005

    if token_count > 1:
        inactive = ~adapter_mask[:token_count].bool()
        torch.testing.assert_close(y[inactive], y_initial[inactive], rtol=0, atol=0)

    del x, packed_a, packed_b, b_slices, y_initial, y
    gc.collect()
    torch.npu.empty_cache()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
@torch.inference_mode()
def test_lora_linear_triton_v2_aclgraph_capture_and_no_lora_skip() -> None:
    from types import SimpleNamespace

    from vllm_ascend.lora import lora_ops

    torch.manual_seed(456)
    token_count = 8
    hidden_size = 3584
    output_slices = (3584, 512, 512)
    slice_rank = 16
    scale = 1.0

    lora_config = SimpleNamespace(
        max_lora_rank=slice_rank,
        max_loras=1,
        fully_sharded_loras=False,
        lora_dtype=torch.bfloat16,
    )
    wrapper = PunicaWrapperNPU(
        max_num_batched_tokens=64,
        max_batches=64,
        device=torch.device("npu:0"),
        lora_config=lora_config,
    )
    wrapper.no_lora = False
    assert wrapper._single_lora_mask is not None
    mask = (torch.arange(token_count, device="npu") % 3 != 1).to(torch.bfloat16)
    wrapper._single_lora_mask[:token_count, 0].copy_(mask)

    x = torch.randn(token_count, hidden_size, dtype=torch.bfloat16, device="npu")
    packed_a_2d, b_slices, packed_b_2d, _ = _make_packed_weights(slice_rank, hidden_size, output_slices)
    a_slices = list(packed_a_2d.split(slice_rank))
    lora_a_stacked = [a.unsqueeze(0).unsqueeze(0).contiguous() for a in a_slices]
    lora_b_stacked = [b.unsqueeze(0).unsqueeze(0).contiguous() for b in b_slices]
    packed_lora_a = packed_a_2d.unsqueeze(0).unsqueeze(0).contiguous()
    packed_lora_b = packed_b_2d.unsqueeze(0).unsqueeze(0).contiguous()
    y_initial = torch.randn(token_count, sum(output_slices), dtype=torch.bfloat16, device="npu")
    y = y_initial.clone()

    # Simulate V2 ForwardContext (no `.capturing` attribute on ForwardContext).
    v2_fc = SimpleNamespace(additional_kwargs={})
    triton_hits: list[bool] = []
    orig_try_triton = lora_ops._try_lora_linear_triton

    def spy_try_triton(*args, **kwargs):
        hit = orig_try_triton(*args, **kwargs)
        triton_hits.append(hit)
        return hit

    with (
        patch.object(lora_ops, "is_forward_context_available", return_value=True),
        patch.object(lora_ops, "get_forward_context", return_value=v2_fc),
        patch.object(lora_ops, "_EXTRA_CTX", SimpleNamespace(capturing=None)),
        patch.object(lora_ops, "_try_lora_linear_triton", side_effect=spy_try_triton),
        patch.object(wrapper, "_lora_linear_matmul", side_effect=AssertionError("unexpected matmul fallback")),
    ):
        assert lora_ops._lora_is_capturing() is False
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            assert lora_ops._lora_is_capturing() is True
            lora_ops.lora_linear(
                wrapper._wrapper_id,
                y,
                x,
                lora_a_stacked,
                lora_b_stacked,
                scale,
                list(output_slices),
                packed_lora_a,
                packed_lora_b,
                True,
            )
        assert triton_hits == [True]

    # 100 deterministic ACLGraph replays must remain bitwise identical and accurate.
    first_replay = None
    for _ in range(100):
        y.copy_(y_initial)
        graph.replay()
        torch.npu.synchronize()
        if first_replay is None:
            first_replay = y.clone()
        else:
            assert torch.equal(y, first_replay)
    assert first_replay is not None

    deltas = [(x.float() @ a.float().T) @ b.float().T for a, b in zip(a_slices, b_slices)]
    expected = y_initial.float() + torch.cat(deltas, dim=1) * mask[:, None].float() * scale
    relative_l2 = torch.linalg.vector_norm(first_replay.float() - expected) / torch.linalg.vector_norm(expected)
    assert relative_l2.item() < 0.005
    inactive = ~mask.bool()
    torch.testing.assert_close(first_replay[inactive], y_initial[inactive], rtol=0, atol=0)

    # Pure-base (`no_lora=True`) graph capture must skip LoRA completely.
    wrapper.no_lora = True
    y_base = y_initial.clone()
    base_graph = torch.npu.NPUGraph()
    with (
        patch.object(lora_ops, "is_forward_context_available", return_value=True),
        patch.object(lora_ops, "get_forward_context", return_value=v2_fc),
        patch.object(lora_ops, "_EXTRA_CTX", SimpleNamespace(capturing=None)),
        patch.object(lora_ops, "_try_lora_linear_triton", side_effect=AssertionError("should skip when no_lora")),
        patch.object(wrapper, "_lora_linear_matmul", side_effect=AssertionError("should skip when no_lora")),
        torch.npu.graph(base_graph),
    ):
        lora_ops.lora_linear(
            wrapper._wrapper_id,
            y_base,
            x,
            lora_a_stacked,
            lora_b_stacked,
            scale,
            list(output_slices),
            packed_lora_a,
            packed_lora_b,
            True,
        )
    y_base.copy_(y_initial)
    base_graph.replay()
    torch.npu.synchronize()
    assert torch.equal(y_base, y_initial)

    del graph, base_graph, wrapper, x, y, y_initial, y_base, first_replay
    gc.collect()
    torch.npu.empty_cache()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A3, AscendDeviceType.A5), reason="Requires Ascend A3/A5"
)
@pytest.mark.parametrize("rank", [1, 8, 16, 32, 64, 320])
@torch.inference_mode()
@patch.object(envs, "VLLM_BATCH_INVARIANT", True)
def test_lora_linear_batch_invariance(rank: int) -> None:
    # For rank 8 the third draw crosses a BF16 rounding boundary at column 1933 for
    # fused decode vs. segmented prefill on A3. Keep the two CPU streams independent.
    weights = torch.Generator().manual_seed(24523)
    inputs = torch.Generator().manual_seed(24520)
    for _ in range(3):
        a = (torch.randn(1, 1, rank, 2048, generator=weights) * 0.05).bfloat16()
        b = (torch.randn(1, 1, 3072, rank, generator=weights) * 0.05).bfloat16()
        x = torch.randn(33, 2048, generator=inputs).bfloat16()[0]
        base = torch.randn(33, 3072, generator=inputs).bfloat16()[0]

    sizes = (4, 5, 33, 257) if rank == 8 else (5, 33, 64)
    wrapper = PunicaWrapperNPU(max(sizes), 4, "npu", lora_config=LoRAConfig(max_loras=2, max_lora_rank=rank))
    bank_a = torch.cat((a, a)).npu()
    bank_b = torch.cat((b, -b)).npu()

    def run(ids: tuple[int, ...]) -> torch.Tensor:
        rows = len(ids)
        # One decode row followed by up to three prompt segments. ID 0 maps to slot -1.
        prompts = ids[:1] + tuple(key for key, _ in itertools.groupby(ids[1:]))
        mapping = LoRAMapping(ids, prompts, is_prefill=rows > 1)
        wrapper.update_metadata(mapping, [1, 2], 3, 102400)
        y = base.repeat(rows, 1).npu()
        wrapper.add_lora_linear(y, x.repeat(rows, 1).npu(), (bank_a,), (bank_b,), 1.0, (3072,))
        return y.cpu()

    with (
        patch.object(lora_shrink, "_launch", wraps=lora_shrink._launch) as shrink,
        patch.object(lora_expand, "_launch", wraps=lora_expand._launch) as expand,
        patch.object(triton_ops, "bmm_batch_invariant", wraps=triton_ops.bmm_batch_invariant) as bmm,
    ):
        singles = torch.stack((base, run((1,))[0], run((2,))[0]))
        delta = b[0, 0].float() @ (a[0, 0].float() @ x.float())
        expected = base.float() + torch.stack((delta, -delta))
        torch.testing.assert_close(singles[1:].float(), expected, rtol=0.005, atol=1e-5)
        for rows in sizes:
            for ids in ((1,) * rows, (1, 2, 0) + (1,) * (rows - 3)):
                torch.testing.assert_close(run(ids), singles[list(ids)], rtol=0, atol=0)

    # Check both hybrid (rank 1) and full (rank 320) BI fallback, including
    # direct Punica calls where the global aten::bmm hook is not installed.
    calls = 2 + 2 * len(sizes)
    if rank in (1, 320):
        assert bmm.called and not expand.called
        assert shrink.call_count == (calls if rank == 1 else 0)
    else:
        assert not bmm.called
        assert [call.args[0] for call in shrink.call_args_list] == [lora_shrink._bgmv_rows_kernel] * calls
        assert [call.args[0] for call in expand.call_args_list] == [lora_expand._expand_vector_kernel] * calls
