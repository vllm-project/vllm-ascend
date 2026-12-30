# Huginn prefill SwiGLU

Huginn-0125 projects each token to 35,840 BF16 values. The fused prefill operator reads the gate and up halves directly from this matrix. It calculates SiLU in FP32, rounds to BF16, multiplies by the up half in FP32 and rounds the result to BF16. This preserves the intermediate rounding in `F.silu(gate) * up`.

| Parameter | Shape | Dtype | Layout |
|---|---|---|---|
| Gate/up input | `[rows, 35840]` | BF16 | Contiguous ND |
| SwiGLU output | `[rows, 17920]` | BF16 | Contiguous ND |

The model enables this path for batch-invariant Huginn LoopMax prefill on Ascend 910B3 with Triton available. The input remains intact. The kernel tiles independent output columns across vector cores and uses a runtime row count. Both linear projections continue to use their existing dispatch.

The tests compare BF16 bits with `F.silu(gate) * up` across prefill shapes, all gate input bit patterns and ACLGraph replay with updated inputs.

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_huginn_swiglu.py
```
