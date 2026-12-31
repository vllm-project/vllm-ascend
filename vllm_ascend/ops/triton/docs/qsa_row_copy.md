# Experimental QSA journal strided row copy

Status: unvalidated development candidate, default off. No NPU correctness or performance claim.

## Contract and caller

`qwen4_exp/qsa_row_copy.py` implements a fresh compact row gather and an in-place row scatter. `PageRowJournal(..., use_strided_row_copy=False)` retains the original PyTorch path by default. The strict boolean `tree_spec_config.qsa_strided_row_copy` explicitly selects it for supported target-owned eager QSA journals (general DFlash2 or terminal MTP); its default is `false`. Unsupported wrappers retain the reference path. A declined dispatch has `supported=False`, `launches=0` and a reason, then the journal calls its original reference path. A launch failure propagates rather than claiming a fallback passed.

Supported cache: NPU plain NCHW/ND storage, rank 3/4, row axis 1/2, BF16/FP32, positive injective cache strides including page/row/head/channel gaps and permutations. Values may be arbitrary nonnegative-stride read views, including broadcast/overlap. Slots are same-device positive-stride rank-1 int32/int64. Nonnegative slots must be less than pages * block, as already required by the cache-manager slot mapping. Negative slots read the actual safe cache page0/row0; they never write. Other ranks/dtypes/storage layouts decline before launch. Empty slots are explicitly reported as a zero-launch no-op, not kernel evidence. Positive out-of-range slots are outside the contract, not silently redefined as invalid.

Gathers use integer uint16/uint32 pointer views, with no floating conversion/arithmetic, preserving NaN payloads, signaling NaN bits and signed zero. Scatter first snapshots **all values and slots** in fresh compact storage in one kernel, then launches the write kernel on the same current stream. This preserves source/destination cycles and even slots reinterpreting the destination storage. The journal freezes its slot mapping at construction, matching its original frozen blocks/rows metadata.

Each feature tile writes rows in ascending order. Repeated valid slots therefore have a separately defined last-valid-row-wins policy. Original NPU advanced indexing has no defined conflicting-duplicate order: primary parity cases use unique valid slots, invalid slots colliding with real0, and same-value duplicates. Conflicting duplicates use a separate CPU ordered oracle; they are not compared to an undefined device race. Internally overlapping cache element layouts decline; aliasing other external read views remains supported. Concurrent external mutation is outside both reference and candidate contracts.

## Address and mask audit

Let `f` be the flattened payload coordinate. Cache address is `(max(slot,0)//B)*page_stride + (max(slot,0)%B)*row_stride + (f//F1)*feature0_stride + (f%F1)*feature1_stride`. Rank3 uses F1=1 and second stride0. Rank4 uses both remaining feature axes in their original order. Every address offset is int64; no integer passes through FP32. Gather masks are only the compact output extent; invalid negative slots remain readable safe0. Scatter masks are payload tail **and slot>=0**; it never clamps a write to0. Values/indices staging is complete before the first cache write. Only destination row payloads are written, leaving other pages and physical padding unchanged.

## Hardware / UB sketch

Baseline is a14. Intended Ascend device SoC, CANN, torch_npu and Triton versions must be recorded by the later managed validation manifest; they were not queried or assumed during local development. The visible profile proves whole-view AsStrided/ViewCopy materialization on a NHD/row-axis1 cache, not an axis2-only problem.

Use a 256-element tile and a physical-core-scale one-dimensional grid from `triton.runtime.driver.active.utils.get_device_properties(cache.device)['num_vectorcore']`. Gather/stage flatten compact rows and features and stride tiles across cores. Scatter partitions features across cores, then serializes rows to avoid duplicate-destination races. With BF16/FP32 data tiles the copy payload is 0.5/1KiB; int64 lanes, addresses, masks and temporary indices add several KiB. There are no reductions, cubes or full-cache UB tiles. Exact generated UB live set, blockification, launch overhead and row-loop cost remain unknown until compilation/trace; the design does not hardcode total core count or UB capacity. It is intentionally correctness-first and may need a later unique-slot fast path after validation.

## Evidence and handoff

The local CPU contract test only checks metadata/address/bit-pattern semantics and static launch structure. The managed NPU entry and frozen matrix live in task-local `strategy-agent/validate_qsa_row_copy.py`; no device execution has been performed. All planned dtype/rank/axis/stride/invalid/alias/NaN cases must run bytewise against an independent CPU PyTorch reference, check entire backing storage and actual launch counts, and consume the written cache in a second call. Preserve raw evidence and use the operator validation skill before claiming correctness. Whole-model APC/PD and performance remain separate downstream work.
