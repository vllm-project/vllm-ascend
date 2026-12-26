import gc

import pytest
import torch
import torch.nn.functional as F
import torch_npu

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.utils import enable_custom_op

# enable internal format
torch_npu.npu.config.allow_internal_format = True
# enable vllm-ascend custom ops
enable_custom_op()


def _shared_dequant_swiglu_quant(
    hidden_states: torch.Tensor,
    weight_scale: torch.Tensor,
    activation_scale: torch.Tensor,
    swiglu_limit: int | float,
    output_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    if hidden_states.shape[0] == 0:
        output_shape = hidden_states.shape[:-1] + (hidden_states.shape[-1] // 2,)
        return (
            hidden_states.new_empty(output_shape, dtype=torch.int8),
            torch.empty(hidden_states.shape[:-1], dtype=torch.float32, device=hidden_states.device),
        )

    weight_scale = weight_scale.to(torch.float32)
    activation_scale = activation_scale.to(torch.float32).reshape(hidden_states.shape[:-1] + (1,))
    gate_up = hidden_states.to(torch.float32) * weight_scale * activation_scale

    half = gate_up.shape[-1] // 2
    limit = float(swiglu_limit)
    gate = gate_up[..., :half]
    up = gate_up[..., half:]
    # Skip clamp when limit == 0 (treated as "no clamp")
    if limit > 0.0:
        gate = torch.clamp(gate, max=limit)
        up = torch.clamp(up, min=-limit, max=limit)
    swiglu = F.silu(gate) * up
    if swiglu.dtype not in (torch.float16, torch.bfloat16):
        swiglu = swiglu.to(output_dtype if output_dtype in (torch.float16, torch.bfloat16) else torch.bfloat16)
    return torch_npu.npu_dynamic_quant(swiglu)


_REPRO_CASES = [
    pytest.param([4608, 2048], 0.0, None, id="large_2048_aligned"),
    pytest.param([2, 192], 0.0, None, id="small_192_misaligned"),
    pytest.param([4, 192], 0.0, None, id="small_192_misaligned_4rows"),
    pytest.param([8, 384], 0.0, None, id="small_384_aligned"),
    pytest.param([1, 256], 0.0, None, id="single_row_256_aligned"),
    pytest.param([127, 2048], 0.0, [0, 1, 0, 7, 4, 0, 115] + [0] * 25, id="skewed_experts"),
]


@torch.inference_mode()
@pytest.mark.parametrize("x_shape,clamp_limit,counts", _REPRO_CASES)
@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="Custom dequant regression targets Ascend A2/A3",
)
def test_npu_dequant_swiglu_quant_with_limit(x_shape, clamp_limit, counts):
    # Use values with non-trivial abs() so reduce-max is meaningful
    x = torch.randint(-100, 100, x_shape, dtype=torch.int32)
    scale_shape = (len(counts), x_shape[1]) if counts is not None else (x_shape[1],)
    weight_scale = torch.randn(scale_shape, dtype=torch.float32) * 0.1
    activate_scale = torch.randn((x_shape[0], 1), dtype=torch.float32) * 0.5

    x = x.npu()
    weight_scale = weight_scale.npu()
    activate_scale = activate_scale.npu()
    group_index = None
    ref_scale = weight_scale
    if counts is not None:
        group_index = torch.tensor(counts, dtype=torch.int64, device="npu")
        ref_scale = weight_scale.repeat_interleave(group_index, dim=0, output_size=x_shape[0])

    # 1. Golden reference (pure PyTorch + npu_dynamic_quant)
    output_golden, output_scale_golden = _shared_dequant_swiglu_quant(
        x,
        ref_scale,
        activate_scale,
        clamp_limit,
        torch.bfloat16,
    )

    # 2. Fused op (NPUGraph, same as production code)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, capture_error_mode="thread_local", auto_dispatch_capture=True):
        output, output_scale = torch.ops._C_ascend.npu_dequant_swiglu_quant(
            x=x,
            weight_scale=weight_scale,
            activation_scale=activate_scale,
            bias=None,
            quant_scale=None,
            quant_offset=None,
            group_index=group_index,
            activate_left=True,
            quant_mode=1,
            swiglu_mode=0 if group_index is not None else 1,
            clamp_limit=clamp_limit,
            glu_alpha=1.0,
            glu_bias=0.0,
        )
    graph.replay()

    # int8 quantization output: atol=1 covers the rounding error (max_abs=1 in all cases)
    torch.testing.assert_close(output.cpu(), output_golden.cpu(), atol=1, rtol=0.1)
    # Dynamic quant scale: relax tolerance to cover both aligned and non-64-aligned outDimy
    torch.testing.assert_close(output_scale.cpu(), output_scale_golden.cpu(), atol=1e-4, rtol=5e-3)

    gc.collect()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()
