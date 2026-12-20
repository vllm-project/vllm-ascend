# MoonEP in vLLM Ascend

The Python Buffer and SHMEM lifecycle are in `vllm_ascend/moonep`. The runtime in
`csrc/moonep/runtime/` owns SHMEM initialization, symmetric memory and the UDMA queue layout.
vLLM's fused MoE integration imports this subpackage.

MoonEP requires Ascend950 (A5). The public PyTorch extension `vllm_ascend_C` builds the
`*_torch_adpt.cpp` adapters in the six operator directories and calls the MoonEP ACLNN
APIs from the `custom_transformer` CANN operator package. Each operator under
`csrc/moonep/moonep_*/` defines its interface and tiling in `op_host/` and its
device entry point in `op_kernel/`. Build the six device operators through the
vLLM Ascend custom-op package (`csrc/build_aclnn.sh`). The native MoonEP
CMake fragment builds the shared-memory runtime and adds the PyTorch adapters
to the public extension. Kernels run on the current NPU stream using the
existing Buffer storage.

Python submits all six operators through `torch.ops._C_ascend`. BF16 and
MXFP8 use the default and `mxfp8` overloads of `moonep_dispatch`. Weighted
Combine uses one entry for both transports. The Buffer supplies sync and
rank-local scratch for UDMA and reuses the allocation across its capacity
views. SHMEM initialization and finalization are managed separately.

Dispatch is registered as one ACLNN operator, MoonepDispatch, with four device
binaries for BF16 and MXFP8 on MTE and UDMA. The host selects the variant
using the activation dtype and the destination descriptor. MTE passes the
INT32 routing table directly. UDMA uses a UINT8 view of the same storage.

MXFP8 fused Dispatch writes activation rows and group32 scale rows to separate
contiguous planes of the symmetric receive window. Inference passes views of
both planes to GMM. UDMA sends dense activations from its registered workspace
and overlaps the MTE transfer of the scales.

Both MXFP8 Dispatch variants accept source-side deduplication with
`moonep_config.enable_source_deduplication` set to `true`. Start all EP ranks
with the same setting. Dispatch expands duplicate rows in both receive planes,
and weighted Combine applies the original weight to each expert output.

BF16 and W4A8MXFP inference supply the local SHMEM shard as the output of the
CANN grouped matmul down projection. Other output tensors use the prefix
publish operation. In both cases, ranks synchronize before weighted Combine.
One ACLNN operator has separate AIV binaries for MTE and UDMA. The BF16 hidden descriptor selects MTE, and the byte view of the same
BF16 storage selects UDMA. Both variants apply local FP32 route weights before
casting the token output to BF16.

Prefetch also ships separate MTE and UDMA binaries under one ACLNN name. The
launcher passes the INT32 expert IDs directly for MTE and uses a byte view of
those IDs for UDMA. Both kernels read the same INT32 layout.

Home GMM uses a single operator with device variants for BF16 and W4A8MXFP.
Host tiling selects the variant from the activation dtype. BF16 uses Cube
cores, and W4A8MXFP uses a 1:2 Cube-to-Vector ratio.

The Ascend950 build packages the MoonEP operators and builds the pinned
SHMEM submodule. The wheel installs the SHMEM libraries alongside the native
extension. CATLASS is shared with the other CANN operators in this tree.
