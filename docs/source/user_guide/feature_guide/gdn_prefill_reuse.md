# GDN prefill workspace reuse on Ascend A5

For non-speculative TP1 inference, the GDN prefill implementation can reuse
temporary buffers across layers of the same batch. It refreshes the gate,
beta and recurrent inputs for each layer. The optimization is disabled by
default and does not require a vLLM Core patch.

## Check the operator package

Use a matching A5 FLA wheel and OPP installer built for your CANN environment.
FP32 export requires a CHUNK32 implementation that advertises
`fp32_checkpoint_chunk_sizes` containing 32 and accepts `checkpoint_offsets`
and `checkpoint_state`. Install the two artifacts into the same container
before starting a new server process. With an image that provides
`fla_npu_opp_manage`, run the following commands from the verified package directory.

```bash
sha256sum -c SHA256SUMS
python3 -m fla_npu_opp_manage --overlay --source ./flash_linear_attention_npu_a5-*.whl
python3 -m fla_npu_opp_manage --overlay --source ./fla_npu_linux-aarch64.run
python3 - <<'PY'
import torch
from vllm_ascend.attention.gdn import (
    _fla_prefill_exports_checkpoints,
    _get_fla_gdn_prefill_op,
)
assert _fla_prefill_exports_checkpoints(_get_fla_gdn_prefill_op(), torch.float32)
PY
```

Use exactly one wheel in that directory. Check that the final combination
is active. Installing the wheel alone can leave the overlay pending.

## Enable the path

Keep the model's SSM dtype by omitting the SSM cache dtype override.
For example, use the following flags with a model configured for FP32 SSM.

```bash
VLLM_ASCEND_GDN_PREFILL_REUSE=1 vllm serve "$MODEL" \
    --tensor-parallel-size 1 \
    --enable-prefix-caching \
    --additional-config '{"gdn_internal_prefill_checkpoints":true}'
```

The example uses APC alone. You may also set any supported
`--prefix-match-unit`. The same opt-in enables both workspace and Triton
launch handle reuse. It leaves checkpoint alignment unchanged. Eligible
PMU32 layers retain 32-token alignment. APC alone and other PMU settings
retain 64-token alignment. A step without an export target can still reuse
the gate and state-gather buffers. Check for
`Dispatching A5 GDN prefill with shared batch workspace` on the worker.

Merge the additional configuration with any existing options. The specialization
requires BF16 activations, 16 key heads, 32 value heads, head dimension 128,
aligned Mamba caching and a compatible FLA operator. Disable speculative
decoding, prefill context parallelism and microbatching for this setup.

BF16 SSM uses chunk intermediates. FP32 SSM uses the fused FP32 snapshot
output for internal boundaries and the final recurrent state for sequence-end
boundaries. A batch without checkpoint targets does not request snapshots.
The active state is still updated. Incompatible operators retain the regular
dispatch and alignment checks. They cannot enable this FP32 specialization
by casting BF16 intermediates.

After a prefill with an interior target, verify the log entry
`GDN prefill reuse with FLA snapshot`. For FP32, the cache, initial state,
snapshot and final state should all report `torch.float32`.

## Indexed checkpoint pages on A5

Keep `gdn_indexed_checkpoint_pages` off for standard FLA packages.
An experimental CHUNK32 wheel and OPP implementing the **GDN2** descriptor
are required together. The Python signature alone cannot verify the OPP.
With that pair installed, enable both options in the additional config.

```json
{
    "gdn_internal_prefill_checkpoints": true,
    "gdn_indexed_checkpoint_pages": true
}
```

For compatible interior boundaries, FLA reads the active page when a prior
state exists and writes both the final state and the requested checkpoint.
Only the convolution history needs a separate copy. The descriptor is shared
within one batch across compatible layers. Each layer uses its own storage.
The indexed path logs `GDN indexed checkpoint pages active` on first use.
Compacted batches and sequence ends use snapshot export. The matching
package accepts BF16 and FP32 snapshots in the cache dtype. A step without
a checkpoint still gathers the initial state normally.
