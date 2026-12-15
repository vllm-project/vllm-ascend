# Device-count AlltoAllV for FULL decode

The host-split AlltoAllV dispatcher copies routing counts to the CPU and waits
for an event before allocating its receive tensor. FULL decode capture cannot
execute that wait. The device-count dispatcher uses the CANN 9.3 AscendC HCCL
AlltoAllV API on A3 and A5 to keep routing-dependent counts and offsets on device.

## Scope and selection

The existing full-graph configuration selects this path for LoRA with AlltoAll
expert communication on A3 and A5. Selection is shared by eager prefill and captured
decode, so all participating ranks use the same wire protocol. The initial path
supports unquantized MoE weights; quantized execution is rejected until its
capacity-sized GMM contract is validated separately. The Torch extension and
custom OPP must be rebuilt together. No new serving flag is introduced.

Both A3 and A5 use the default AICPU server in `AscendC::Hccl`. A3 retains
its existing MC2 engine value (`0`). For `ascend950`, the operator registers
the AICPU server explicitly and supplies the AICPU engine (`2`) and payload
datatype during tiling. This keeps the launch service and communication
resources aligned without requiring `HCCL_OP_EXPANSION_MODE=CCU_SCHED`.

On A5 with CANN 9.3.0.P253, MC2 rejects `HCCL_DETERMINISTIC=strict` during
resource initialization. The default setting and `HCCL_DETERMINISTIC=true`
both passed two-device replay. The latter does not guarantee strict reduction
ordering. Batch-invariant mode sets `strict` in `vllm_ascend/batch_invariant.py`
and remains incompatible with this path on the tested stack.

## Counts and capacity

Each rank gathers a fixed-size expert histogram. Device operations derive the
send counts, receive counts and prefix offsets. The native operator transfers
these four vectors to UB and passes their live values to HCCL AlltoAllV.
MC2 registration supplies communication resources; the strategy stays AlltoAll.

For EP size `R`, source token bound `M`, top-k `K` and `L` local experts, receive
storage reserves `max(1, R * M * min(K, L))` rows. Top-k expert selections are
distinct. `M` uses the existing DP-wide token bucket prepared before execution,
including peers larger than the local batch and TP token sharding. This path
does not add or change that coordinator.

Storage capacity is not the communication count. Dispatch and reverse combine
send only device-counted rows. Expert GMMs use per-expert valid counts. Device
searches over cumulative counts reconstruct expert ownership with fixed tensor
shapes. Unused rows are masked with `where`, preventing unwritten GMM data or
NaNs from contributing. Combine restores the source token order and weights.

## Native LoRA payload contract

Hidden states and adapter metadata use the same counts, permutation and reverse
route. The native payload encoder and decoder consume a caller-owned device
slot-to-adapter-ID table (`punica_wrapper.moe_lora_slot_ids`) when provided.
Base tokens and unused rows carry `-1`. The existing LoRA projection boundaries
are preserved; only capacity-row reconstruction is added to their routing.

Cross-DP callers must synchronize adapter residency and supply that table before
execution. This is a prerequisite from the separate B1-B3 correctness work;
this change does not implement adapter loading, cache ownership, residency
collectives, token-metadata padding, or runner/worker hooks. A missing table for
cross-DP execution raises an error. Within one TP group, existing shared slot
identities can be transported directly. The original host-split eager helper
and AllGather path retain their existing behavior.

## Validation and costs

CPU tests cover EP2/EP4, top-k 1/2, unequal and empty sources, zero receive,
capacity bounds, changing routes and native payloads with different local slot
tables. The two-device test supplies the payload table explicitly, captures a
fixed bucket and compares dispatch/GMM/combine against an independent reference
while routes and adapter assignments change. It does not test a residency
manager or claim model-serving acceptance.

The native transport previously passed 42 replay checks, 14 GMM valid-row
checks and 56 pipeline checks on A3 with CANN 9.3.0.P253 and torch_npu
2.13.0.post1. Earlier Qwen/GLM model runs used additional LoRA and model patches,
as recorded in [RFC #23427](https://github.com/vllm-project/vllm-ascend/issues/23427).

On two Ascend 950DT devices with the same CANN and torch_npu versions, the
rebuilt AICPU OPP passed 56 native replay checks across FP16, BF16, FP32 and
INT64 (seven count matrices per datatype per rank). The two-device regression
passed 56 dispatch/GMM/combine checks across top-k 1 and 2, uneven and empty
sources, and changing routes and adapter slots. These are checks within one
pytest case. Model-level FULL decode on A5 still needs separate validation.

Capacity buffers reserve additional memory; sorting and masks visit their full
capacity while communication and expert matmuls use valid counts. Production
performance and peak memory still require measurement.
