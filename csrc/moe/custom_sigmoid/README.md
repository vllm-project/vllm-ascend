# A3 AscendC Sigmoid adapter

The installed CANN 9.3.0.P257 provides `AscendC::Sigmoid` for DAV2201/A3,
implemented by Muls(-1), Exp, Adds(1), Duplicate(1) and Div in FP32.
This operator reuses that official API rather than implementing an approximation.
The current public ops-nn activation/sigmoid whole-operator definition registers
DAV3510/DAV9201/DAV9202/ascend5162, so it is not directly an A3 drop-in package.

References:
- https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/API/ascendcopapi/docs/en/api/SIMD-API/advanced_api/activation_functions/Sigmoid_api/Sigmoid.md
- https://gitcode.com/cann/ops-nn/blob/master/activation/sigmoid/op_host/sigmoid_def.cpp
- Installed implementation: aarch64-linux/asc/impl/adv_api/detail/activation/sigmoid/sigmoid_impl.h

## Integration

`CustomSigmoid` registers an isolated ACLNN operator plus PyTorch native/Meta
bindings. BF16 and FP16 inputs promote to FP32 for Sigmoid then round once to
the original dtype. FP32 inputs use the same API directly. Explicit scratch,
FP32 promotion/output and double-buffered DMA queues fit within the tiling UB
budget. DataCopyPad handles unaligned tails; TilingParse supports static compile.

The public `vllm_ascend.ops.sigmoid.sigmoid(x)` replaces attention output-gate
Sigmoid and the shared-expert output-gate Sigmoid. Attention gates can be strided
views of packed QKV. The wrapper materializes them with contiguous() when needed,
then calls the same native operator; unsupported types/devices/rank or unavailable
custom ops retain torch.sigmoid. Native storage is out of place and inputs are
unchanged. The original profiling contains 11312 BF16 calls over 20 shapes:
M in 1,2,3,4,5,6,8,10,16,64, with output width 1 or 4096.

## Build and rollback

From csrc run `bash build.sh --pkg --ops=custom_sigmoid --soc=ascend910_93`.
Install its package in vllm_ascend/_cann_ops_sigmoid, then run
`python csrc/build_sigmoid_extension.py` from the repository root.
The independent _sigmoid_C.so preserves the existing core ABI and prior patches.
utils loads the extension; the build installs 000_vllm_ascend_sigmoid.pth and
vllm_ascend_sigmoid_env.py in the container Python site-packages to publish the
vendor before torch_npu imports. No SDK file is replaced.

To revert, stop workers, restore the five existing source files from before.tar.gz,
move the new wrapper/addon/OPP out of the package and remove the two Sigmoid startup
hook files. Existing workers require restart. No service is started by this task.

## Verification scope

Compare to both original NPU Sigmoid and an independent FP64 CPU oracle;
include all 20 captured shapes, FP16/FP32, tails/empty/scalar inputs, wide ranges,
NaN/infinity and exhaustive BF16 bit patterns. Capture native/SuperKernel device
kernels separately; a successful single-operator static compile does not prove
full-model fusion boundaries or performance. Any noncontiguous materialization
copy remains a distinct concern from Sigmoid compute fusion.
