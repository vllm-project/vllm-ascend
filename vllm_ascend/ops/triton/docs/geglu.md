# GeGLU

## Description

[geglu](../activation/geglu.py) computes the tanh approximation of GELU on
the first half of each row and multiplies it by the second half.

- **Formula:** `gelu_tanh(gate).to(bfloat16) * up`.
- **Algorithm flow:** Each vector core processes complete tiles in a grid-stride loop. A tile contains 3072 or 2688 values from each half and never crosses a row boundary.
- **Supported modes:** Ascend 950 products with Triton. Other devices retain the native implementation. Hardware validation was performed on 950DT.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `x` | Input | Gate followed by up projection | BF16 | Contiguous `[M, 2 * D]` |
| `fallback` | Attribute | Native activation callable for unsupported inputs | Callable | N/A |
| Return | Output | GELU gate multiplied by up projection | BF16 | Contiguous `[M, D]` |

## Constraints

`AscendGeluAndMul` selects the wrapper on Ascend 950 with Triton. The wrapper validates inputs and selects tiling for
contiguous BF16 NPU matrices without gradients, `approximate="tanh"`,
`M >= 512`, positive `D` divisible by 3072 or 2688 and fewer than 2^31 input
elements. This keeps offsets in signed 32-bit range. Short eager batches
use the native implementation because dispatch overhead can outweigh
the device savings. Other unsupported inputs also use the native path.

For a 21504-wide projection, the 3072-element tile covers the full width.
The 2688-element tile covers local widths 10752, 5376 and 2688 at TP2,
TP4 and TP8 respectively. The 3072-element tile takes priority when both fit.

## Origin and Differences

The reference is vLLM's `GeluAndMul.forward_native`. For gate value x,
the kernel evaluates `x / (1 + exp(-sqrt(8/pi) * x * (1 + 0.044715 * x**2)))`
in FP32. It rounds the activation to BF16 before multiplication, preserving
the intermediate rounding of the two PyTorch operations without writing
the activation to global memory. The wrapper allocates its output and does not modify the input. Rounding only the final product can
change greedy token selection.

### Why preserve the intermediate?

On Ascend 950DT, `npu_geglu(x, dim=-1, approximate=1, activate_left=True)`
returned a BF16 activation matching PyTorch, but its fused product sometimes
differed from multiplying that activation by the up projection. For example,
with seed 44 and `torch.randn(128, 43008, device="npu", dtype=torch.bfloat16)`,
757163 of 2752512 products differed. All passed the BF16 elementwise bound
`abs(error) <= (1 + abs(reference)) / 64`, with maximum absolute error 0.0625.
This is a rounding difference within tolerance. A greedy token can still
change when logit margins are small. This implementation targets exact
agreement with the two-step reference on the tested inputs.

## Test Cases

`tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_geglu.py`
compares against PyTorch with zero tolerance for all finite BF16 gate
values with unit multipliers and for random products with multiple widths.
`tests/ut/ops/test_activation.py` covers fallback and dispatch boundaries.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_geglu.py
```

## Measuring JIT and memory costs

`WIDTH` and `BLOCK_SIZE` are compile-time values used for row and tile indexing. `num_tiles` uses `do_not_specialize`, so changing the batch row count does not itself create a new specialization. The pointer dtype and alignment class can still affect specialization. A new width or tile, compiler version, or incompatible cache may require compilation. For model-level measurements, count GeGLU JIT compilations separately during engine initialization and request processing. Record the input shapes and specialization keys for both phases.

Use a fresh `TRITON_CACHE_DIR` for the first process and reuse it in a
second process. Initialize the device and prepare the input before timing.
Synchronize before and after the first call for each width. Check the
Triton compilation listener's `cache_hit` flag. The first width also pays
one-time runtime setup costs. Report graph replay separately.

For 512 rows on one 950DT, the following first-call measurements were
collected in table order. Memory is the peak allocated increase over the
live input baseline after warmup, including the output. Allocator rounding
can affect the result.

| Width | Cold (ms) | Cache hit (ms) | Native peak (MiB) | Fused peak (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 21504 | 1397.15 | 169.87 | 60 | 22 |
| 10752 | 434.56 | 5.19 | 37 | 10.5 |
| 5376 | 439.57 | 4.68 | 26.5 | 5.25 |
| 2688 | 488.78 | 4.74 | 21.25 | 2.625 |

After releasing the output, allocated bytes returned to baseline in all
cases. With the captured graph and output live, the allocated increase
was 21 MiB native versus 22 MiB fused at width 21504 and equal at the
other three widths. These figures exclude reserved allocator pools and
driver memory.

## Serving measurements

To reproduce the serving comparison, run the two-step reference and the
fused implementation with the same model, explicit KV cache budget and
scheduler settings. On Gemma 4 31B IT (text only, BF16, TP1, Ascend 950DT),
we used `FULL_DECODE_ONLY`, 14 GiB of KV cache, 2048 batched tokens per
step, 32 sequences and no prefix caching. For example, with the model
served as `gemma4` and its tokenizer at `/model`:

```bash
vllm bench serve --model gemma4 --tokenizer /model --backend openai \
  --served-model-name gemma4 --endpoint /v1/completions --port 8019 \
  --dataset-name random --random-input-len 8192 --random-output-len 128 \
  --random-range-ratio 0 --max-concurrency 32 --num-prompts 32 \
  --seed 42 --num-warmups 1 --ignore-eos --temperature 0
```

Use seeds 42, 43 and 44 on both card assignments. Set the prompt count
to the larger of 5 and the concurrency. Excluding warmups, each implementation
served 540 requests. Output rate is total generated tokens divided by summed
benchmark duration. A win means higher output rate for a paired seed and
card assignment.

| Input tokens | Concurrency | Native tokens/s | Fused tokens/s | Wins |
|---:|---:|---:|---:|---:|
| 2048 | 1 | 32.17 | 33.24 | 6/6 |
| 2048 | 8 | 133.63 | 137.30 | 4/6 |
| 2048 | 32 | 153.48 | 155.52 | 3/6 |
| 8192 | 1 | 23.06 | 23.61 | 6/6 |
| 8192 | 8 | 45.53 | 46.12 | 3/6 |
| 8192 | 32 | 50.93 | 51.50 | 5/6 |

At concurrency 8 and 32, swapping cards reversed the direction of the
throughput change for seed 44 in all four cases. The 26,075-token KV
cache also limits how many long prompts can run together.
The 512-row threshold targets prefill. Small decode steps use the native
path, so serving TPOT differences do not establish a decode kernel speedup.

## Example

```python
import torch
from vllm_ascend.ops.triton.activation.geglu import geglu

x = torch.randn(512, 43008, device="npu", dtype=torch.bfloat16)
def native(x):
    gate, up = x.chunk(2, dim=-1)
    return torch.nn.functional.gelu(gate, approximate="tanh") * up

y = geglu(x, native)
assert y.shape == (512, 21504)
```
