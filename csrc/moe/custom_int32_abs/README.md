# AscendC INT32 Abs for MoE indices

`CustomInt32Abs` computes out-of-place absolute values of contiguous INT32 ND
NPU tensors, rank <= 8. It replaces `torch.abs(sorted_indices)` in
`BaseDeviceAdaptor.npu_moe_token_unpermute`, called by the MoE token dispatcher.
Other Abs paths and the A5 override are unchanged.

## Integer semantics

The kernel uses AscendC `Duplicate`, INT32 `Sub` and INT32 `Max` on A3.
It never converts to floating point. Thus values beyond 2^24 remain exact.
Fixed-width negation preserves INT32_MIN as -2147483648, matching original
NPU torch.abs. DMA DataCopyPad handles unaligned tails; double-buffered queues
synchronize input/output transfers; vector barriers separate data dependencies.

The public wrapper `vllm_ascend.ops.int32_abs.int32_abs(x)` retains torch.abs
for other dtypes, noncontiguous layouts, unsupported rank or unavailable custom
ops. Rank > 8 retains the original CANN error rather than adding new support.
Empty tensors return an empty independent output without launching the kernel.

## Build and load

From csrc, run `bash build.sh --pkg --ops=custom_int32_abs --soc=ascend910_93`.
Install the generated package into `vllm_ascend/_cann_ops_int32_abs`, then run
`python csrc/build_int32_abs_extension.py` from the repository root.
The independent `_int32_abs_C.so` registers native and Meta implementations.
TilingParse is registered for static compilation. The selected container Python
gets `000_vllm_ascend_int32_abs.pth` and `vllm_ascend_int32_abs_env.py` to publish
the existing ASCEND_CUSTOM_OPP_PATH before torch_npu imports. Existing workers
must restart to use the installed API. No SDK or installed core .so is replaced.

## Validation

The original 35B D-side profiling contains 8686 INT32 Abs calls across ten
shapes: 16,32,48,64,80,96,128,160,256,1024. Validate all these shapes, tile and
alignment boundaries, scalar/empty/2D tensors, full-range integers and INT32_MIN
against both original NPU torch.abs and a widened INT64 CPU oracle, with repeated
exact comparisons. Unsupported dtypes/layouts retain their original behavior.
Device-adapter forwarding is tested by extracting the production method and
intercepting its downstream unpermute call; this is not full MoE/model execution.
The static graph test executes two consecutive CustomInt32Abs nodes in one
SuperKernel scope; model-level fusion boundaries and performance require a
separate full service run. No service is started by these operator validations.

## Rollback

Stop workers; restore the four existing source files from the task before.tar.gz;
move the new wrapper, addon, and isolated OPP outside the package; remove the two
INT32 Abs Python startup files, then restart workers.
