# sigmoid_mul_dynamic_quant

## Description

- **Function**. Apply an elementwise sigmoid gate to full attention output and
  return the symmetric INT8 activation and FP32 per-token scale for the output projection.
- **Formula**. For each row, compute
  `y = bf16(attn_output * bf16(sigmoid(fp32(gate))))` and
  `scale = max(abs(fp32(y))) / 127`. Round `fp32(y) / scale` to nearest even
  and clamp to `[-127, 127]`. A zero row produces zero codes and a zero scale.
- **Algorithm flow**. Each vector core processes a contiguous range of rows,
  one row at a time. Core ranges begin on eight-row boundaries so a 32-byte
  block of scales has a single writer. Neither BF16 intermediate is stored in GM.
- **Supported modes**. Targets the Ascend Triton worker path with CANN
  `nearbyint`. Device compilation, accuracy and performance remain unverified.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `attn_output` | Input | Rank-local attention output | BF16 | Contiguous [T, H] |
| `gate` | Input | Gate logits for the same rows | BF16 | Contiguous [T, H] |
| `quantized` | Output | Signed activation codes | INT8 | Contiguous [T, H] |
| `scale` | Output | Multiplicative dequantization scales | FP32 | Contiguous [T] |

## Constraints

Both inputs must have matching shapes, finite values and the same NPU device.
Supported widths are 256, 512, 1024, 2048 and 4096. Empty batches return empty
outputs without launching a kernel. Outputs are fresh allocations. Inputs are unchanged.

The Qwen3.5 full attention caller selects the operator for a BF16
`AscendRowParallelLinear` with already sharded inputs and a symmetric dynamic
per-token INT8 key. Custom communication, batch-invariant mode, projections
requiring unquantized inputs and unsupported layouts keep the original path.
The decoder registers the local width during initialization. Token count and
rows per core are runtime parameters. The worker invokes
`vllm::triton_sigmoid_mul_dynamic_quant` with a fake implementation for graph
tracing and no declared mutations.

## Origin and Differences

- **Origin**. The reference is
  `torch_npu.npu_dynamic_quant(attn_output * torch.sigmoid(gate), dst_type=torch.int8)`.
- **Differences**. The fused operator reads the two tensors once and returns
  the inputs to the existing quantized matrix multiplication. The sigmoid
  gate has no extra multiplication by the gate logits as in SwiGLU.

## Test Cases

The single-card tests cover the 12800-by-4096 prefill, smaller TP widths,
short batches, zero rows, rounding ties and saturated gates. They compare
FP32 scales at `rtol=1e-6, atol=0` and check INT8 codes exactly except for
adjacent codes at verified FP32 rounding boundaries. A separate assertion
requires nearest-even codes for exactly representable signed half-integers.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_sigmoid_mul_dynamic_quant.py
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/patch/worker/test_qwen3_5_gate_quant.py tests/ut/model_executor/warmup/test_sigmoid_mul_dynamic_quant.py
```
