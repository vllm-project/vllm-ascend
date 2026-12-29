# Qwen4 canonical convolution history for Mooncake PD

Status: experimental interface; isolated operator and CPU protocol evidence do
not establish full PD correctness or performance.

Qwen4 GDN and PLE convolution allocations include speculative scratch rows.
Their physical sizes can differ when the producer uses ordinary MTP depth 1
and the decoder uses a different speculative budget. Mooncake's full-state
length guard correctly rejects transferring those unequal physical ranges.

Enable the following explicit option on both roles with Mooncake pull:

```json
{
  "qwen4_canonical_conv_history": {
    "version": 1,
    "components": ["gdn", "ple"]
  }
}
```

This object belongs in `kv_connector_extra_config`. Without it, existing
transfer descriptors and behavior are unchanged. Selected components are
restricted to known Qwen4 GDN and PLE bindings, BF16 SD convolution rows,
TP=PCP=DCP=1, and non-RecoverSSM operation. PP and DP placement remain supported.
The producer must use either no draft model or ordinary MTP depth 1; remote
decode requests must have producer `max_tokens=1`. Decoder depth is independent.
Layerwise push is unsupported.

The wire view contains the committed history H rows, with the actual view's
data pointer and physical page stride. GDN temporal state is still transferred
in full. Each layer's actual consumer attributes determine the logical window,
including PLE's suffix slice; the target's global budget is not a substitute
for a draft layer's depth. The physical allocation and native group transfer
ownership are unchanged. Private groups remain private. Unmatched producer
draft layers are not required to exist on the decoder.

Matched layers must explicitly advertise the same canonical-history contract;
all original Mamba equal-TP shape/length checks remain active. After READ, only
the loaded decoder blocks' logical scratch rows are zeroed using a basic view.
The receiving thread selects the cache's device and stream and synchronizes a
recorded device event before reporting completion. A CPU callback alone is not
device readiness. Other requests, history rows, physical rows outside the
logical window, and temporal state are preserved.

The supporting isolated tests cover full prefill, chunked final Q1, incoming
accepted offsets, canonical-prefix import and held-token replay for depths
1/2/7. A multi-token verification's committed history can instead start at
accepted-minus-one; this interface does not export arbitrary decode states.
Whole-model PD validation, including APC and pipeline boundaries, is required
before relying on the interface in a deployment.
