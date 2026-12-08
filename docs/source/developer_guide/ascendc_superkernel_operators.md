# AscendC operators for Qwen3.5 SuperKernel

This guide describes the A3 operator adaptations in this change. The tested
integration is Qwen3.5/3.6 35B with disaggregated prefill and decode. These are
targeted model call replacements, not global overrides of PyTorch operators.
Unsupported layouts and data types retain the wrapper's original fallback.

## Operators and integration

| Original operation | AscendC implementation | Python entry point |
| --- | --- | --- |
| Tensor plus scalar | CustomScalarAdd | `ops.scalar_add.scalar_add` |
| Tensor multiplication | CustomTensorMul | `ops.tensor_mul.tensor_mul` |
| INT32 absolute value | CustomInt32Abs | `ops.int32_abs` |
| Sigmoid | CustomSigmoid | `ops.sigmoid` |
| Index view materialization | CustomIndexSlice | `ops.index_slice.index_slice` |
| RoPE cache indexing | CustomRopeCacheIndex | `ops.rope_cache_index` |
| QFA V quantization division | CustomA3RealDiv | `ops.a3_quant_ops.real_div` |
| Round to nearest, ties to even | CustomA3Round | `ops.a3_quant_ops.round_even` |
| Floating/integer clipping | CustomA3Clip | `ops.a3_quant_ops.clip` |
| Q descale transpose | CustomA3Transpose | `ops.a3_quant_ops.transpose_descale` |
| BF16/FP32/FP16 conversions | Four StaticCast operators | `ops.static_cast.static_cast` |

Python module paths in the table are relative to `vllm_ascend`.
The four conversion pairs are BF16 to FP32, FP32 to BF16, FP32 to FP16,
and BF16 to FP16. FP32 to INT8 is unchanged.

`CustomIndexSlice` also handles the INT32 first-column copy in GDN state indices;
it replaces the selected `cache_indices[:, 0].contiguous()` path. It does not
replace every `contiguous()` call. INT32 Abs keeps integer arithmetic, including
the original INT32 minimum-value behavior, without conversion through FP32.

The model integration lives in `attention/attention_a3_qfa.py`,
`attention/gdn.py`, `patch/worker/patch_qwen3_5.py`,
`ops/fused_moe/shared_experts.py`, `ops/fused_moe/token_dispatcher.py`,
`device/device_op.py`, and `ops/layernorm.py`.
QFA static warmup explicitly collects descriptors for internal native calls
that FX collection otherwise misses. It uses temporary tensors, not real KV
cache contents or model weights.

GDN prepare and gated RMSNorm continue using their original Triton implementations.
Their experimental AscendC replacements are excluded from this change.

## Prerequisites

Use an A3 development environment with matching CANN headers/libraries,
torch, torch_npu, vLLM, and vllm-ascend dependencies. Use the same supported
vLLM revision as this branch; this work was developed on a branch stacking
PRs 21802, 23401, and 23861, not independently validated on arbitrary main.
The optional MatMulV3 API override requires the compatible ops-nn source
described in `csrc/matmul_v3_opapi_patch/README.md`.

Build in a separate checkout and Python environment. Do not install new OPP
packages into an environment while existing workers are serving requests.

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
cd /path/to/vllm-ascend
```

## Build and install

Two integration routes exist: a complete repository custom-op build, or
supplemental bindings preserving an image's installed core extension ABI.
Do not copy prebuilt libraries between incompatible torch_npu/CANN versions.

For the supplemental route, build each vendor package separately with a fresh
`csrc/build` directory. Package build output must not be reused between selections.
For example, to install scalar Add:

```bash
cd /path/to/vllm-ascend/csrc
bash build.sh --pkg --ops=custom_scalar_add --soc=ascend910_93
# Select the single package produced by this build; inspect its filename first.
bash build/cann-ops-transformer*.run \
  --install-path=../vllm_ascend/_cann_ops_scalar_add --install-for-all
cd ..
python csrc/build_scalar_add_extension.py
```

Repeat for these groups, using a fresh build output for each selection:

| Package suffix / binding script suffix | `--ops` selection |
| --- | --- |
| scalar_add | custom_scalar_add |
| tensor_mul | custom_tensor_mul |
| int32_abs | custom_int32_abs |
| sigmoid | custom_sigmoid |
| index_slice | custom_index_slice |
| rope_cache_index | custom_rope_cache_index |
| quant_ops | custom_a3_real_div,custom_a3_round,custom_a3_clip,custom_a3_transpose |
| static_cast | bf16_to_fp32_static_cast,fp32_to_bf16_static_cast,fp32_to_fp16_static_cast,bf16_to_fp16_static_cast |

For group `NAME`, install into `vllm_ascend/_cann_ops_NAME` and execute
`python csrc/build_NAME_extension.py`. The builders produce supplemental
`vllm_ascend/_NAME_C.so` libraries. Where provided, bootstrap `.pth` hooks publish
vendor paths before torch_npu import; the ordinary custom-op bootstrap preserves
the other vendor paths. Build the installed wheel/core extension through the
normal repository build for the complete-build route instead.

MatMulV2 to MatMulV3 is an existing CANN API dispatch adaptation, not a new
matrix multiplication kernel. Follow the pinned ops-nn base, patch, API-only
build, and installer instructions in `csrc/matmul_v3_opapi_patch/README.md`.
The inaccessible canndev PR 82340 was not applied. No SDK source/library is
overwritten by that installer. QuantBatchMatmulV3 is also existing CANN code;
this change removes its static compilation exclusion rather than rewriting it.

## Call the public wrappers

```python
import torch
import torch_npu

from vllm_ascend.ops.scalar_add import scalar_add
from vllm_ascend.ops.tensor_mul import tensor_mul
from vllm_ascend.ops.index_slice import index_slice
from vllm_ascend.ops.static_cast import static_cast

x = torch.randn((16, 2048), device="npu", dtype=torch.bfloat16)
gate = torch.randn((16, 1), device="npu", dtype=torch.bfloat16)
y = scalar_add(x, 1.0)
z = tensor_mul(y, gate)
z_fp32 = static_cast(z, torch.float32)
indices = torch.arange(64, device="npu", dtype=torch.int32).reshape(16, 4)
first_column = index_slice(indices[:, :1]).view(-1)
```

Normal model calls use these wrappers automatically at the adapted call sites.
Do not monkey-patch all `torch.add`, `torch.mul`, indexing, or cast operations.
Gemma residual RMSNorm caches `gamma = 1 + weight` after weight loading and
updates its existing buffer on reload to preserve captured storage addresses.

## Enable and verify SuperKernel

Restart workers after installation. Enable both existing compilation options
on decode workers; incorporate this object into the deployment's existing
additional config rather than replacing other parallelism/KV settings:

```json
{
  "ascend_compilation_config": {
    "enable_static_kernel": true,
    "enable_super_kernel": true
  }
}
```

Prefill workers may leave both options disabled. Shared expert multistream
configuration and its synchronization must be retained. A native AscendC
kernel does not by itself prove SuperKernel fusion.

Use a new compilation cache for the changed source/runtime. Collect both
`kernel_details.csv` and the same worker process's `sk_graph_origin`,
`sk_fused_nodes`, and `sk_scope_split` metadata. Match executed `sk_...` names
to fusion members. Check for real execution, correct output, replay with changed
inputs, and absence of `sk_placeholder` records. Independent graph-external
calls or unsupported shapes can legitimately remain standalone kernels.

## Validation and limitations

Earlier A3 model profiling at input 16K, output 1K, concurrency 130 and 520
requests observed these replacements executing and several participating in
SuperKernel groups. It is historical integration evidence, not a fresh test
of this isolated review checkout or a controlled same-code performance A/B.
The operator work does not establish model-level quality equivalence; complete
accuracy evaluation, clean-environment rebuild and CI remain required.

The temporary worker patches target existing vLLM Qwen3.5 methods because those
call sites do not expose an operator-selection hook. Long term, replace these
patches with upstream extension points; keep fallbacks and signatures aligned
until then. Scope/role guards prevent unfused prefill placeholders and respect
shared-expert stream boundaries. No new user configuration key is introduced.

## Migration and rollback

Move source and rebuild OPP packages plus bindings in the destination
environment. Do not migrate compilation caches, profiler data, absolute-path
bootstrap hooks, or old binary backups as source dependencies.

For rollback, stop the affected workers, restore the previous source/wheel,
remove only the supplemental packages, DSOs and their generated startup hooks,
and regenerate the graph/static caches before restarting. Preserve other
custom operator vendors and the existing CANN installation.
