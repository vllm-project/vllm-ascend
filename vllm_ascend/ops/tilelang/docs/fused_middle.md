# GLM5Next KDA verification with a fused middle

`FusedMiddle` is an explicit single-device operator for uniform-length BF16
GLM5Next verification on Ascend 950. Bind it to a layer after loading its
weights and allocating its caches. Rebind it if the weights or cache storage
are replaced. The model's default forward method selects its own operators.

```python
import torch

from vllm_ascend.ops.tilelang.megaKda.kda import FusedMiddle

with torch.inference_mode():
    verify = FusedMiddle(layer)
    workspace = verify.allocate(hidden_states)
    output = verify(hidden_states, metadata, workspace)
```

## Computation

A native BF16 matrix multiplication projects the input to Q, K, V, beta and
the inputs for the F/G gates. Depending on the device and shape, the two gate
projections run together in a separate TileLang kernel or inside the middle
kernel. The middle kernel performs four-tap causal convolution with SiLU,
normalizes Q and K, applies the ReplaySSM recurrence, updates the convolution
history and verification records, and applies gated RMSNorm. A second native
matrix multiplication projects the normalized activations back to hidden size.
Some measured shapes pad the row dimension for a native projection and return
only the valid rows.

## Inputs and outputs

| Argument | Contract |
| --- | --- |
| `hidden_states` | Contiguous BF16 tensor of shape `[B * T, 4096]` on the bound device. Each request has the same number of verification tokens, with `1 <= T <= 16`. |
| `metadata` | Contiguous int32 tensor of shape `[3, B]` on the same device. Rows contain valid convolution page IDs, checkpoint page IDs and accepted lengths, in request order. |
| `workspace` | Optional device buffers from `verify.allocate(hidden_states)`. Use a separate workspace for overlapping calls. |
| Return value | BF16 tensor of shape `[B * T, 4096]` backed by the output workspace. Reusing the workspace overwrites this result. |

The layer uses unsharded weights, 64 heads of width 128 and a four-tap convolution.
The bound caches must have capacity for the requested verification length. The
operator reads the FP32 checkpoint and writes verification records for later
replay. With a GLM5Next layer, correction, key, decay and normalized-key records
follow logical request order. Callers using the four-tensor cache interface
keep correction and key/gate records on the checkpoint pages. The model's
serving configuration can impose a lower token limit.

## Origin and validation

The schedules come from the [tuned multi-kernel benchmark](https://github.com/Biuapha/vllm-ascend/commit/26cbec39d8d66b71f351681d32fd36877c1fa2f3).
The archived curves in [PR #22370](https://github.com/vllm-project/vllm-ascend/pull/22370)
measure the full path including both native projections.

```sh
pytest -q tests/ut/ops/test_tilelang_kda.py
pytest -qs tests/e2e/pull_request/one_card/test_tilelang_a5.py -k kda
```
