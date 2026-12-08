# AscendC floating scalar Add

CustomScalarAdd replaces floating `aclnnAdds_AddAiCore_Add` calls in the 35B
D-side paths. This is tensor plus scalar (`x + value`), not two-tensor Add.

The referenced with_superkernel CSV currently contains 24 headerless rows,
including BF16 `[2048]` Adds. The complete no_superkernel D-side CSV contains
BF16 `[2048]` and `[256]`, plus INT64 indexing Adds. Integer indexing is untouched.

## Implementation

- BF16, FP16, FP32 contiguous ND tensors of rank <= 8, including empty/scalar inputs.
- Separate input/output storage; no mutation, DMA copies handle unaligned tails.
- BF16/FP16 scalar attributes first round to the input dtype in the host adapter,
  matching original NPU Adds. The kernel promotes input to FP32, uses AscendC
  `Adds`, then rounds once to output dtype. For example `0.1` requires this scalar
  conversion; the model's `+1` is exactly representable.
- CPU, integer, unsupported layouts and unavailable custom extension retain
  original PyTorch behavior through `vllm_ascend.ops.scalar_add.scalar_add`.
- TilingParse and Meta implementations support static compilation. Actual fusion
  boundaries still depend on the captured graph and runtime scope.

## Model integration

- Gemma residual gamma precomputation uses scalar_add; gamma remains cached after
  loading, so the optimization removing runtime Adds is preserved.
- Qwen3.5 fused attention q_norm/k_norm gamma and optional attention/FFN layer
  scales use scalar_add. Integer index increments are not redirected.

## Build and load

From csrc, run `bash build.sh --pkg --ops=custom_scalar_add --soc=ascend910_93`.
Install its generated package under `vllm_ascend/_cann_ops_scalar_add` and run
`python csrc/build_scalar_add_extension.py` from the repository root.
The independent `_scalar_add_C.so` adds a schema without rebuilding the installed
core extension. utils loads it when custom ops are enabled. The build also installs
`vllm_ascend_scalar_add_env.py` and `000_vllm_ascend_scalar_add.pth` in the selected
container Python site-packages so the OPP path is available before torch_npu imports.
Existing MatMulV3, Cast, Mul and core binary files are retained.

## Rollback

Stop workers, restore the five original source files from the task before.tar.gz,
move the new scalar_add source module/operator and addon/OPP outside the package,
and remove the two scalar Add startup hook files. Restart workers afterward.
No service was started as part of this implementation.
