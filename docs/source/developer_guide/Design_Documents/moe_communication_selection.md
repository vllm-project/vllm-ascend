# MoE Communication Selection

MoE communication selection is implemented by `select_moe_comm_method` in
`vllm_ascend/ascend_forward_context.py`. The hardware profile supplies a
`MoECommPolicy`. The selector combines it with the model, EP topology, validated
Ascend configuration, and the current token count. The selected enum resolves to
an implementation in `vllm_ascend/ops/fused_moe/moe_comm_method.py`.

## Selection Order

The selector checks these conditions in order.

1. A dense model returns `None`.
2. EP disabled, or an EP group of size one, selects `ALLGATHER` through a
   fast path that does not query token capacity or the hardware policy.
3. LoRA with multiple EP ranks selects `ALLTOALL` and skips both lookups.
   The fused dispatch-FFN-combine operation cannot apply LoRA adapters.
4. A hardware policy of `ALLGATHER` selects `ALLGATHER`.
5. Otherwise, dispatch to the registered hardware policy below.

`ALLGATHER` names the selected implementation. A non-sequence-parallel path
can skip a redundant all-gather collective.

| Hardware Policy | Default Hardware | Selection After Common Gates |
| --- | --- | --- |
| `CAPACITY_AND_EXPERT_DENSITY` | A2, A6 | Prefer CANN MegaMoe where supported (A2), then fused mode with EP size at most 32. Without a fused path, use `MC2` only when tokens fit the standard MC2 capacity, EP size is at least 16, and experts per EP rank is at most 24. Otherwise use `ALLGATHER`. |
| `FUSED_OR_CAPACITY` | A3 | Prefer eligible CANN MegaMoe, then fused mode with EP size at most 32. Without a fused path, use `MC2` within capacity and `ALLTOALL` above it. |
| `CAPACITY_AND_WORLD_SIZE` | A5 | Check DeepGEMM MegaMoE first, then CANN MegaMoe. Each backend checks draft quantization. If neither applies, use `MC2` within capacity when EP size exceeds one. Above capacity use `ALLGATHER` when EP size is at most router top-k, or `ALLTOALL` otherwise. |
| `ALLGATHER` | 310P | Use `ALLGATHER`. |

The EP group spans DP, PCP, and TP ranks, but excludes PP stages. Expert density
and router top-k comparisons use that group.
For A2/A3, CANN MegaMoe additionally requires the corresponding hardware
capability, an available supported operator, enabled fused mode, no LoRA, and
`1 < EP size <= 64`. Configuration validation can reject or disable a fused
mode before the selector is called.

On A5, a requested DeepGEMM MegaMoE backend selects `FUSED_MC2` on either
side of the MC2 capacity threshold when the EP group supports it. For a draft
model, this path also requires `W4A8MXFP` experts. Other draft layouts fall
through to the CANN eligibility check.

The selector has no prefill/decode argument. A mixed chunked-prefill batch is
selected by token count and capacity, without classifying the whole batch as
prefill or decode. Deployment role can affect **buffer provisioning**, which is
a separate concern from phase-dependent selection.

## Configuration And Capacity

Set the fused mode through the typed [additional configuration](../../user_guide/configuration/additional_config.md).

```bash
vllm serve /models/model \
    --tensor-parallel-size 2 \
    --enable-expert-parallel \
    --additional-config '{"enable_fused_mc2": 1}'
```

| User Setting | Meaning |
| --- | --- |
| `enable_fused_mc2=0` | Disable fused mode. The hardware policy can still select ordinary MC2. |
| `enable_fused_mc2=1` | Request dispatch-FFN-combine, subject to hardware and model eligibility. |
| `enable_fused_mc2=2` | Request CANN MegaMoe where available and eligible. |
| `enable_fused_mc2=3` | Request MegaMoe with shared-expert fusion. This requires compatible hardware, model, and operator support. |
| `enable_prefill_mc2=true` | Provision capacity from the scheduler token budget. |
| `mega_moe_max_tokens` | Receive/output allocation budget, distinct from the per-rank input-token limit. |

Modes 2 and 3 are normalized internally to enabled fused mode with separate
MegaMoe capability state. Requesting DeepGEMM MegaMoE sets mode 3 during
configuration. Check the **validated** settings after startup. Model-level
SwiGLU limits and unsupported operator combinations can disable a requested
path. Mode 3 can also reject unsupported hardware and models during startup.

`set_mc2_tokens_capacity` calculates a batch token budget `B` from scheduler,
target graph, or request/speculative-query limits. PCP profiling and the target
graph shape grid also influence this budget. For TP size `T`, the effective
reserved token capacity follows this formula.

```text
per_rank = min(ceil(B / T), operator_input_limit)
mc2_tokens_capacity = per_rank * T
```

Current per-rank input limits are 512 for ordinary MC2, 512 for
dispatch-FFN-combine, and 16384 for CANN MegaMoe. Equal numeric limits for two
operators do not make their buffers or contracts interchangeable. The ordinary
MC2 fallback uses `min(mc2_tokens_capacity, 512 * T)` even when MegaMoe reserves
a larger capacity. The separate MegaMoe receive-token budget depends on
expert routing load. Increasing a scheduler budget or setting fused mode does
not prove that its actual dispatched load fits all buffers.

`num_tokens=None` is used during profiling and treated as within the ordinary
MC2 capacity check. Fused eligibility has priority over that check. Exceeding
a fused operator's own allocation limits can still fail at runtime. Keep
startup and profiling budgets within operator limits.

## Migration And Verification

The historical device-identity switch has been split into small policy
functions registered by the hardware profile. Phase-independent token/capacity
selection remains explicit. A2 now also has fused-path capability checks, and
A5 excludes PP from its EP-size calculation and checks draft quantization.

The legacy `VLLM_ASCEND_ENABLE_FUSED_MC2` environment variable is no longer
supported. Replace it with `additional_config.enable_fused_mc2`. Do not restore
an environment-variable fallback or make conflicting channels compete.

Run the policy, configuration, and implementation tests from the repository root.

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q \
    tests/ut/core/test_ascend_forward_context.py \
    tests/ut/config/test_ascend_config.py \
    tests/ut/ops/test_moe_comm_method.py \
    tests/ut/device/test_hardware_profile.py
```

Mocked hardware-policy tests do not establish hardware availability. For each
relevant real hardware/model/quantization/topology combination, record the
resolved configuration, actual implementation calls, initialization and mixed
prefill/decode execution, and output/accuracy results. Test both sides of the
capacity boundary, EP-off/EP-on, and supported fused modes.

For performance comparisons, keep the model weights, TP/DP/EP, quantization,
token inputs, concurrency, graph mode, cache state, warmup, and software/runtime
fixed. Compare the baseline and candidate for the **same setting**, preferably
with interleaved repetitions. Record TTFT, latency, throughput, communication
time, and peak memory. Comparing EP-off, ordinary MC2, and fused MC2 against one
another measures differences between strategies.
Trace/profiler instrumentation should run separately from timed measurements.
