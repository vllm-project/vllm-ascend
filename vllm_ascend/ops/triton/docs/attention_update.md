# Relative LSE preparation

`prepare_attention_update(lses, previous_anchor)` prepares up to sixteen FP32
LSE vectors for CANN `npu_attention_update`. MLA uses it for bounded history
merges; SFA and QSA reuse it through `AttentionChunkAccumulator`.

The first vector is absolute on the first call and relative to
`previous_anchor` on subsequent calls. Other vectors are absolute. The kernel
finds a common finite anchor and translates scores without rounding the anchor
back into the intermediate log mass. Inputs are one-dimensional tensors with
equal element counts and positive strides. Outputs are FP32 relative vectors
and a separate FP32 anchor; inputs are unchanged.

Empty sparse contributions use zero output and negative-infinity LSE. An
all-empty row retains a negative-infinity anchor and uses zero for subtraction,
avoiding infinity-minus-infinity. `merge_prefill_chunks(allow_empty=True)` makes
the native update's all-empty output zero and LSE negative infinity. A later
finite chunk then contributes normally. MLA's finite-prefix behavior is
unchanged.
The shared accumulator updates only the current chunk's query range. Overlapping
ranges retain their prior mass, and rows outside that range remain unchanged.

The launch uses 128 elements per program. Vector count, strides and presence
of a previous anchor specialize; the number of rows is explicitly excluded
from scalar specialization. Tensor contents do not specialize. There is no
new warmup registry or host synchronization.

This Ascend adapter preserves native attention-update semantics while keeping
large common score offsets separate. CPU MLA regressions exercise finite and
sentinel histories. The device test compares incremental accumulation with
an independent FP64 softmax, including all-empty rows, empty initial chunks,
and a late finite contribution:

```bash
pytest tests/ut/attention/test_mla_prefill_merge.py
pytest tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_kv_context_chunks.py
```
