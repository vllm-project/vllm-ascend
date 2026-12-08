# Ascend C tensor Mul for Qwen3.5 output gates

This adapts the ACLNN build/registration and FP32 promotion approach in
[vllm-ascend PR 16339](https://github.com/vllm-project/vllm-ascend/pull/16339).
That PR implements **tensor times host scalar**. This operator implements
**tensor times tensor**; no gate tensor is copied to the CPU.

Supported contiguous ND inputs on A2/A3:

- Matching BF16, FP16 or FP32 dtypes, output dtype unchanged.
- Equal shapes, rank at most 8.
- `x=[N,H]`, `y=[N,1]`, output `[N,H]`.
- Empty output and unaligned tails.

`op_host/` defines the ACLNN schema, validates shapes/dtypes and selects tile/core
counts using the actual UB and AIV properties. `op_kernel/` uses DMA queues and
vector multiplication; BF16/FP16 compute in FP32 and round once to the input
dtype. The broadcast gate is loaded on the device. `custom_tensor_mul_torch_adpt.h`
contains native NPU and Meta bindings. `vllm_ascend/ops/tensor_mul.py` handles the
operand ordering for row broadcasts and retains ordinary PyTorch multiplication
for unsupported inputs.

Build through the repository's normal custom-op build, or build only this OPP
and the supplemental binding to retain an image's existing core ABI:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /vllm-workspace/vllm-ascend/csrc
# Use a fresh build directory when changing the --ops selection.
bash build.sh --pkg --ops=custom_tensor_mul --soc=ascend910_93
bash build/cann-ops-transformer*.run \
  --install-path=../vllm_ascend/_cann_ops_tensor_mul --install-for-all
python build_tensor_mul_extension.py
```

The standard custom-op initialization loads the supplemental OPP and binding.
A future full build registers the same schema and skips the supplemental DSO.

```python
from vllm_ascend.ops.tensor_mul import tensor_mul
output = tensor_mul(attention_output, gate)
```

The integration replaces the Qwen3.5 attention output gate and shared-expert
output gate. It does not fuse the sigmoid into Mul and does not change stream
selection or event dependencies at the model level. Model throughput requires
separate end-to-end measurement; a native Ascend C implementation alone does not
guarantee that every model scope will be fused by SuperKernel.
