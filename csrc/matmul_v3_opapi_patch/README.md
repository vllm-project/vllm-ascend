# A3 MatMulV3 API dispatch override

This applies the A3 dispatch changes from
[ops-nn PR 9908](https://gitcode.com/cann/ops-nn/pull/9908), head
`b73295b37d0fbcb37be0c824f7163313152f0ca8`, based on
`a452f1cfc5ed268cecd714673845e0dcafe3130f` (branch `9.1.0`).

The patch makes `IsAlwaysUseMatMulV3()` true for A3, avoiding the original shape
whitelist in the ACLNN matmul API. Existing PyTorch linear calls and tensor
layouts are retained. Only the patched API library is installed in
`vllm_ascend/_cann_ops_matmul_v3/vendors/custom_matmulv3/op_api/lib/`.
The installed CANN supplies MatMulV3 kernels, tiling and operator definitions.
The SDK, original vLLM core extension and other custom OPP packages are retained.

The installer adds `vllm_ascend_matmul_v3_env.py` and
`000_vllm_ascend_matmul_v3.pth` to the selected container Python site-packages.
This stdlib-only hook sets the existing `ASCEND_CUSTOM_OPP_PATH` before importing
torch_npu, whose import caches the API library list. It preserves other vendors
and is inactive if this override library is absent. The ordinary utils bootstrap
also preserves this vendor path. Existing workers require restart.

## Build and install

Prepare an ops-nn checkout at the pinned base and apply `ops_nn_9908.diff`.
The official `--jit --ops=mat_mul_v3 --soc=ascend910_93
--vendor_name=custom_matmulv3` build configures the selected operators. The
required API-only target is:

```bash
cmake --build /path/to/ops-nn/build \
  --target cann-ops-nn-custom_matmulv3_linux-aarch64_ascendc_cust_opapi -j8
bash csrc/matmul_v3_opapi_patch/install_api_override.sh /path/to/ops-nn
```

The installer removes the build RPATH, which otherwise points at the generated
`libopapi_math.so` stub, and requires real SDK libraries to resolve at runtime.
The complete OPP package build also builds unrelated host components and needs
their dependencies. That complete package is not installed by this override.

## Validation scope

The 35B D-side profile has 37 BF16 `[M,K] @ [N,K].T` patterns, including scalar
shared-expert gates, attention output projections and LM head. Validate output
accuracy against the original API and confirm `MatMulV3` kernel names for each
pattern. Validate static compilation and graph replay separately from eager
execution. A MatMulV3 name alone does not prove SuperKernel fusion.

The associated `canndev#82340` page, API and diff returned HTTP 403 during this
change. The user authorized proceeding without this PR. Its content has not
been reviewed or applied. This implementation must
not be described as applying both PRs. Full model performance and the exact
model-level fusion boundaries need a later service run.

To revert, stop workers, remove the two startup hook files from the container
Python site-packages, and move `_cann_ops_matmul_v3` outside the package directory.
Restart workers after rollback. No SDK files were replaced.
