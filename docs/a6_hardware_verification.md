# A6 (Ascend960) Real-Hardware Verification Checklist

This document lists the items that **cannot be verified offline** without Ascend NPU hardware / CANN 9.3 toolchain. Please verify each item on the target hardware and record the exact result (pass/fail + logs/versions). Remove this scratchpad before opening the final upstream PR.

---

## 1. Build & Toolchain (A6 / A2 / A3 / A5 / 310P)

- [ ] **A6 `dav-9201` vs `dav-9202` target arch** (`CMakeLists.txt:61`, `csrc/cmake/scripts/util/const_var.py`)
  - CANN sources map `Ascend960PR` → `9201` and `Ascend960DT` → `9202`, while `CMakeLists.txt` currently passes `--npu-arch=dav-9201` for all `ascend960*`.
  - Verify on `ascend960dt` and `ascend960pr`:
    1. Does `cmake` + `bisheng` compile `vllm_ascend_kernels` cleanly with `--npu-arch=dav-9201`?
    2. Does `import vllm_ascend_C` succeed with zero unresolved symbols (confirming `link_asc_runtime_libs` linked `libascendc_runtime.a` + profiler shims)?
    3. Does `bisheng` accept `LINKER:--wrap=aclrtGetSocName`?
    4. Should `CMakeLists.txt` distinguish `ascend960pr` (`dav-9201`) vs `ascend960dt` (`dav-9202`)?
    5. Verify whether `ascend960pr` full SOC name in `csrc/cmake/scripts/util/const_var.py` should stay `Ascend960PR_969A1` (matching CANN trunk) or if the target SKU requires `Ascend960_9689`.
- [ ] **310P LoRA direct kernels build** (`CMakeLists.txt`)
  - Verify 310P CI still builds and imports `vllm_ascend_C` cleanly alongside the A6 `ASC` toolchain changes.
- [ ] **`csrc/CMakeLists.txt:42` `BUILD_WITH_3_8_PACKAGE`**
  - Currently checks only `"ascend950" IN_LIST ASCEND_COMPUTE_UNIT`. Confirm whether `ascend960dt`/`ascend960pr` also need `BUILD_WITH_3_8_PACKAGE=ON`.
- [ ] **`csrc/attention/attn_res_fwd/op_host/CMakeLists.txt:18` & `attn_res_fwd_tiling.cpp:73`**
  - Passes `-mllvm -cce-aicore-dcci-before-kernel-end=false` and `compileInfo_.regBase = true` on `ascend950` only. Verify whether A6 needs the same flag/tiling branch.
- [ ] **`csrc/third_party/catlass` submodule bump (`41bf90da` → `4f693de1`)**
  - Verify A2 / A3 / A5 / A6 custom op builds against `catlass` `4f693de1` (especially GDN `gdn_fwd_h_kernel.hpp`, `gdn_fwd_o_kernel.hpp`, `copy_l0c_to_ub.hpp`).
  - Confirm whether `catlass` `4f693de1` removed `catlass/debug.hpp` — `gdn_fwd_h_kernel.hpp` under `arch22/` and root `gemm/kernel/` still include it, so A2/A3 builds will fail if it was removed.
  - Verify `Arch::Ascend960DT` vs `Arch::Ascend950` selection in `gdn_fwd_o_kernel.hpp` and `gdn_fwd_h_kernel.hpp` for `9201` (PR) vs `9202` (DT).
- [ ] **`DeviceAdaptorFamily.A6` audit**
  - Five sites still check `== DeviceAdaptorFamily.FP8_OPTIMIZED` (`sfa_v1.py:363` `use_smla`, `ascend_config.py:837`, `expert_offload_config.py:39`, `msa_m3.py:159,723`). Verify on A6 which sites should include A6 or migrate to `HardwareCapability`.

---

## 2. Custom Operator Kernel & Tiling Verification on A6

- [x] **`grouped_matmul_situ_quant` removed from A6 build** (`csrc/moe/grouped_matmul_situ_quant/`)
  - Removed from A6 `build_aclnn.sh` and reverted `*_def.cpp`/`*.cpp` because `op_host/CMakeLists.txt:1` skips `ascend960*` and the kernel body is `#if __NPU_ARCH__ == 3510` only. Re-enable only after `9201`/`9202` kernel support is implemented and validated.
- [ ] **`scatter_nd_update_sk` & `moe_gating_top_k_hash` host tiling dispatch**
  - `scatter_nd_update_sk_tiling.cpp:532` and `moe_gating_top_k_hash_tiling.cpp:685` check `SocVersion::ASCEND950` only.
  - Confirm on A6 whether `dav-9201`/`9202` defines `__DAV_C310__` and runs regbase tiling keys or legacy keys, and verify whether `moe_gating_top_k_hash` is still needed in A6 `build_aclnn.sh`.
- [ ] **`hc_pre` / `hc_post` removed from A6 build**
  - `csrc/moe/hc_pre/` and `csrc/moe/hc_post/op_host/hc_post_def.cpp` have been reverted to `main`, removed from A6 `build_aclnn.sh`, and guarded by `#ifndef ASCEND_PLATFORM_960` in `csrc/torch_binding*.cpp`.
  - Verify on A6 that DeepSeek-V4, DeepSeek-V4.1, and GLM-5-Next all run cleanly via delivered `mhc_pre_sinkhorn` (`hc_mult == 4, hc_sinkhorn_iters == 20`) and PTA `torch_npu.npu_mhc_post`.

---

## 3. Delivered CANN 9.3 Operator Verification on A6

- [ ] **P0 `INDEXER_QUANT_CACHE_DELIVERED` (`indexer_quant_cache`)**
  - Verify DSV4's actual runtime `indexer_k_cache` and `indexer_scale_cache` shapes/dtypes on A6:
    - `cache`: 4-D `[blockNum, blockSize, 1, headDim]`, `uint8` / `float8_e4m3fn` / `float8_e5m2`
    - `cache_scale`: 4-D `[blockNum, blockSize, 1, scaleDim]`, `float32`
  - Verify `warmup_indexer_quant_scatter` runs **before** ACLGraph capture (during profiling forward) so `_sync_first_call` catches async aclnn errors without hitting runtime `107027`.
  - Verify E2E accuracy & perf on DeepSeek-V4. Once passing, remove `indexer_compress_epilog_v2` from A6 `build_aclnn.sh` and guard it with `#ifndef ASCEND_PLATFORM_960` in `csrc/torch_binding*.cpp`.
- [ ] **QLI C8 `layout_k="PA_BBND"`** (`device_op.py:2534, 2552`)
  - Verify `A6DeviceAdaptor.indexer_select_post_process` C8 path succeeds on A6 with `layout_k="PA_BBND"` and contiguous `query`/`key`.
  - Record actual delivered QLI metadata output size (comment conflict: `2048` in `dsa_v1.py` vs `1288` in `dsa_v41.py`) and confirm `self._qli_metadata` capacity in `dsa_v41.py` never overflows without `resize_()`.
- [ ] **`mhc_pre_sinkhorn` width & 3-D input & `out_flag=True` overhead**
  - Confirm whether `hc_width = 4096` actually works on A6 (`_HC_PRE_DELIVERED_WIDTHS = (4096, 7168)` currently notes `4096` is unmeasured).
  - Confirm whether the delivered A6 kernel accepts 3-D `[T, n, c]` natively (so `unsqueeze(1)`/`squeeze(1)` in `dsa_cann_ops.mhc_pre_sinkhorn` can be removed).
  - Record whether `out_flag=True` (allocating 5 FP32 backward tensors) causes noticeable memory/latency overhead on V4.1.
- [ ] **`compressor` delivered entry point**
  - Confirm whether the installed CANN 9.3.0 wheel on A6 accepts calling `torch.ops.cann_ops_transformer.compressor` directly (matching CANN trunk `compressor.py`), so `_OT_PYTHON_INTERFACE` in `dsa_cann_ops.py` can be deleted.
- [ ] **`dsa_v41.py` `pad_sparse_indices` & `defer_device_metadata(in_graph=True)`**
  - On A6, confirm whether pinning invalid slots to `0` is completely masked out by length masks (no NaN/null-page pollution in attention outputs).
  - Validate in-graph metadata capture + replay correctness on A6 (non-packed standard backend).
- [ ] **`swiglu_group_quant` (`cann_ops_nn`)**
  - Re-test `SWIGLU_GROUP_QUANT_DELIVERED` once CANN ships a fix for the `aclnnSwigluGroupQuantGetWorkspaceSize` segfault in GLM-5.3 profile forward.
- [ ] **`mhc_post` delivered vs PTA**
  - CANN trunk registers `mhc_post` for `DAV_9201`/`DAV_9202`. Check whether the installed A6 wheel ships it and matches PTA `torch_npu.npu_mhc_post` bitwise before considering switching `MHC_POST_PTA` to delivered.
- [ ] **`torch_npu.set_op_early_start` & `disable_op_early_start`**
  - Confirm A6 `torch_npu` exposes `set_op_early_start`, and verify E2E stability with `DISABLE_OP_EARLY_START` active on A6.

---

## 4. Follow-up Unit Tests & Docs (before upstream PR)

- [ ] Update existing UTs impacted by this branch:
  - `tests/ut/models/test_deepseek_v4_indexer.py:169` (`scale_cache=scale_cache`)
  - `tests/ut/models/test_deepseek_v4_compressor.py:236` (`slot_mapping=[[0, 1]]` null-block masking)
  - `tests/ut/models/test_deepseek_v4_weight_loader_reload.py:83` (`reset_weight_dependent_caches`)
  - `tests/ut/models/test_deepseek_v41_layer_plan.py:58,66` (pure-config `build_layer_plan()` check)
- [ ] Add CPU unit tests: `tests/ut/device/test_dsa_cann_ops.py` (and `test_cann_nn_ops.py` in PR 2).
- [ ] **`BARE_UINT8_FP4_NZ_CAST` (`w4a8_mxfp4.py`)**
  - Verify `npu_grouped_matmul` accepts bare `uint8` `FRACTAL_NZ` weights on A6, and confirm whether `use_expert_weight_list` (EPLB/MegaMoe) or SiTU layers need separate A6 NZ casting.
- [x] Document `enable_op_early_start` in `docs/source/user_guide/configuration/additional_config.md`.
- [ ] Run `bash format.sh ci` and mypy (Python 3.10/3.11/3.12).
