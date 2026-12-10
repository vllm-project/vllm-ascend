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

The communication server is architecture-specific: A3 uses AICPU; A5 uses CCU.
The kernel server type and host MC2 resource engine must agree. A5 tiling also
supplies the payload datatype when preparing CCU resources. Adding the A5
hardware capability alone is insufficient: the `ascend950` operator registration
and the A5 custom-OPP build list must include `DeviceAllToAllV` as well.
The host tiling value is the `HcclCommConfig::hcclOpExpansionMode` encoding
(`6`, CCU scheduling), distinct from the kernel's `HCCL_SERVER_TYPE_CCU` value.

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
2.13.0.post1. The C++ transport is unchanged by the scope reduction. Earlier
Qwen/GLM model runs also used separate LoRA correctness/model patches; they are
combination evidence recorded in [RFC #23427](https://github.com/vllm-project/vllm-ascend/issues/23427),
not standalone acceptance of this isolated patch.

Capacity buffers reserve additional memory; sorting and masks visit their full
capacity while communication and expert matmuls use valid counts. Production
performance and peak memory still require measurement. A3/BF16 evidence does
not establish A5 or quantized FULL acceptance. A5 validation must use the CCU
operator and real two-device capture/replay; compiling the A3 AICPU kernel for
an A5 target does not establish that its communication resources can run.

The A5 follow-up passed 66 focused CPU tests and built the custom OPP and Torch
binding on CANN 9.3.0.P253. Its two-device native call reached CCU allocation but
failed before capture: `CcuJettyMgr::GetAvailableBatch` reported unavailable CCU
channels, and `HcclAllocComResourceByTilingV2` returned 4. A5 graph replay and
model FULL decode acceptance remain incomplete; package build success is not
a runtime pass.
