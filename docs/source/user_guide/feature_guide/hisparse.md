# HiSparse on Ascend

This document introduces HiSparse on Ascend, which keeps a Host mirror of sparse MLA KV rows and refills only the missing rows selected by attention to reduce the NPU cache capacity needed for long contexts, and describes how to configure, verify, and tune HiSparse for sparse RoPE MLA/SFA models served by Model Runner V2 on A3 and 950PR&950DT Products.

## Feature Introduction

HiSparse keeps a Host mirror of KV rows and refills only the missing
rows selected by attention. This reduces the NPU cache capacity needed for long
contexts. The Ascend backend is experimental.

### Working Principle

HiSparse keeps recent KV rows in the NPU Resident cache and uses the NPU Hot
cache for rows refilled from Host memory. The resolver checks the selected rows
against both NPU caches. Resident and Hot
hits can be read directly. For misses, HiSparse refills only the missing rows
from the Host KV mirror into Hot before attention runs. With speculative decoding,
the resolver considers the selected rows for all query tokens of a request
together before evicting Hot rows.

### Usage Scenarios

Use HiSparse with Model Runner V2 for long-context serving. For sparse MLA on
A3, Main KV uses INT8 values, BF16 RoPE and FP32 scales. Indexer KV uses INT8
values and FP16 scales. On 950PR&950DT Products, you can select BF16 or native
C8 (E4M3FN values with FP32 scales) independently for Main and Indexer KV.

With colocated Prefill and Decode on A3 or Ascend 950PR&950DT, you can
[combine HiSparse with AscendStore](#colocated-prefill-and-decode)
to reuse full KV blocks across requests with MemCache. Ascend 950 also
supports experimental [Mooncake Store transfers over HIXL](#experimental-direct-mooncake-store-transfers-over-hixl).

For disaggregated serving, [contribute spare Decode DRAM](#contributing-decode-dram-to-the-kv-pool)
for prefix reuse on Prefill with MemCache or Mooncake Store.

### Constraints and Limitations

**A3 L1 switch.** For both colocated and disaggregated serving over HCCS,
HiSparse requires LingQu Computing Network 1.5.0 or later on the L1 switch.
Version 1.5.1 is recommended. This requirement does not apply to RoCE.

#### KV cache formats

| Device | Attention backend | KV cache format | Example model |
| --- | --- | --- | --- |
| A3 | Sparse MLA (SFA) | INT8 C8 | [GLM-5.4](../../tutorials/models/GLM5.4.md#glm54-1m-a3) |
| A3 | QSA (P/D) | BF16 | [Qwen4-35B-A3B](../../tutorials/models/Qwen4-35B-A3B.md) |
| 950PR & 950DT | Sparse MLA (SFA) | BF16 or native E4M3FN C8 | [GLM-5.4 (950DT, C8)](../../tutorials/models/GLM5.4.md#glm54-1m-950dt) |

SFA requires a TopK divisible by 128. HiSparse does not support C4 or TurboQuant.

#### Parallelism and P/D transfer

Single-instance SFA supports PCP request sharding. HiSparse instances do not
support DCP.

For disaggregated Prefill/Decode (P/D), enable HiSparse only on **Decode** and
set `PP=1`, `PCP=1` and `DCP=1` there. Choose the **Prefill** settings below.

| Attention backend | Prefill for Pull | Prefill for layerwise Push |
| --- | --- | --- |
| SFA | [Optional DCP](#prefill-dcp-with-hisparse-on-decode) | Eager mode, `DCP=1` |
| QSA | `PCP=1`, `DCP=1` | Eager mode, `PCP=1`, `DCP=1` |

- For **layerwise Push**, use the same TP size on Prefill and Decode.
- **QSA** supports one or more KV heads per rank. Multi-head transfer requires matching TP sizes and does not support quantized KV.
- **Mooncake** requires `TP=1` on both endpoints for multi-head NHD. Use HND for unequal TP sizes.

#### Host memory and feature compatibility

- The HiSparse examples enable eager Host mirroring. Colocated AscendStore
  requires `eager_host_mirror=true` to save complete KV blocks. A
  [capacity-only Decode Store](#contributing-decode-dram-to-the-kv-pool)
  does not access the Host mirror. Keep the same HiSparse setting as for
  P/D without the Store.
- With `PCP > 1`, each worker has a private Host pool.
- Do not enable `additional_config.sparse_kv_offload_config.enabled` with HiSparse.
- **Auto host memory (`auto_total_host_mem_gib`)**: `hisparse_config.auto_total_host_mem_gib` automatically configures `HiSparseConnector` and, when prefix caching is enabled, `OffloadingConnector` for the Indexer cache so both pools cover the same token count. For MLA with private host pools, this budget applies **per rank** (for example, TP=8 at `64` GiB can use close to `512` GiB of host memory). It cannot be combined with `AscendStoreConnector`, `MooncakeConnectorStoreV1`, `UCMConnector`, `UCMConnectorV1`, `AscendOffloadingConnector`, `PCP > 1` with prefix caching, A3 HDK 25.5.1 MemFabric host mapping, or GLM5-Next FP8 LI (`indexer_kv_dtype="fp8"`).

Concurrent MemFabric Host pool initialization can exhaust contiguous physical
pages even when the host has enough free memory. If `offload.initialize()`
fails, check the MemFabric logs for `Try HalMemCreate failed ret:6`.

On A3, if `free -h` shows little free host memory and a large `buff/cache`
value, you can release clean page cache and reclaimable filesystem metadata
before retrying. Run the following as root on the affected host during
troubleshooting only. Rebuilding caches can temporarily slow other workloads
on the same host.

```bash
echo 3 > /proc/sys/vm/drop_caches
```

Dropping caches does not compact fragmented memory. If free memory is
sufficient but allocation still fails, see [FAQ 26](../../faqs.md#faq-host-pinned-memory-207001)
to check for free 2 MiB blocks and compact memory if needed.

## Feature Usage

### Environment Preparation

**A3 BIOS setup for 1M-token contexts.** In both colocated and disaggregated
deployments, apply these settings to each A3 server running HiSparse with
1 TB or 2 TB of host DRAM. This includes the Decode servers in the
disaggregated examples below.

[Upgrade the BIOS through iBMC](https://gitcode.com/Ascend/memcache/wiki/MemCache%E6%89%A9%E5%A4%A7A3%E5%8F%AF%E7%94%A8%E5%86%85%E5%AD%98%E7%A9%BA%E9%97%B4.md#32-%E9%80%9A%E8%BF%87ibmc%E5%8D%87%E7%BA%A7bios%E8%A1%A5%E4%B8%81)
to version 32.85 or a later version supported by your server model.
Then enable `MSD Base Address Adjust` to make more host memory accessible
to HiSparse over HCCS.

**A3 with HDK 25.5.x.** MemFabric host-memory mapping requires the A3
AccOffload extension. If it is missing, source the CANN environment and run
`mfcli kernel install --soc-version A3`.

#### A5 local URMA prefetch

Local URMA prefetch is **off by default** for both colocated serving and
disaggregated Decode. It copies missing KV rows from host memory to the local
NPU for follower layers. You can use cross-node KV transfer without enabling it.

**Check the deployment before enabling prefetch.**

- **Model and graphs.** Use an Ascend 950 and an SFA model such as GLM-5.2 with
  FP8 C8 KV rows (656 bytes) and at least one non-draft index group with one
  leader and three followers. Enable HiSparse and capture FULL decode graphs
  with `FULL_DECODE_ONLY` or `FULL_AND_PIECEWISE`. Leave `--enforce-eager` off.
  Omit `decode_cudagraph_capture_request_sizes` or provide a nonempty list
  in `--compilation-config`. An empty list disables decode capture. After the
  decode token budget is applied, at least one FULL decode graph for the
  target model must contain 1 to 1,024 tokens, including speculative tokens.
  Prefill, mixed batches, ineligible groups and batches with more than
  1,024 decode tokens stay on the standard path.
- **Parallelism.** Each worker needs a private pool. For P/D, use
  `TP=PP=PCP=DCP=1` on Decode and `transfer_backend=memfabric` on
  `MooncakeConnectorV2`. DP can exceed 1. Leave prefetch off for TP-shared
  host pools, including P/D Decode with TP > 1. Colocated TP workers can
  opt in when they have independent pools.
- **Host kernel.** Run `uname -r` on the worker host. On openEuler 24.03 LTS
  SP3 aarch64, we verified `kernel-6.6.0-145.3.43.174.oe2403sp3.aarch64`.
  Earlier builds such as `6.6.0-145.3.41.172` showed intermittent `ipourma0`
  transmit timeouts (`NETDEV WATCHDOG` or `queue stopped`). If the
  [ipourma fixes](https://github.com/vllm-project/vllm-ascend/pull/26131)
  are missing, upgrade the host kernel using your OS update repository,
  reboot and recheck `uname -r`. Other kernels can carry equivalent backports.
  Updating the container leaves the running host kernel unchanged.
- **Host memory.** [Reserve static huge pages](#reserve-static-huge-pages-on-a5-950pr-and-950dt)
  for all local pools. Eight 64 GiB reservations require 262,144 free
  2 MiB pages plus headroom for other users.
- **CANN and HComm.** For small-row bandwidth, use a build with the
  [HComm multi-channel URMA fix](https://gitcode.com/cann/hcomm/pull/7934).
  We tested CANN `9.3.0.P035` and `9.3.0.P036`.
- **MemFabric.** Use the paired `memfabric-hybrid` and `memcache-hybrid`
  versions pinned by your vLLM Ascend revision. The MemFabric AICPU kernel
  comes preinstalled in official A5 nightly images. After manually upgrading
  `memfabric-hybrid`, run `mfcli kernel install` in the same environment to
  reinstall the matching kernel. Verify the installation with `mfcli kernel info`.
  For UBoE, see the [P/D requirements](#prefill-and-decode-disaggregation).

Use an [A5 nightly image](../../developer_guide/contribution/nightly_ci_test.md)
that contains this option. Check the actual revisions before launching.
For example, on openEuler, run the following on the host.

```bash
image=swr.cn-north-12.myhuaweicloud.com/atlas_inference/vllm-ascend:nightly-ci-main-a5-openeuler
docker pull "$image"
docker run --rm --entrypoint cat "$image" /usr/share/vllm-ascend/build-info.json
```

For main-to-main testing, use the vLLM Core revision in
`.github/vllm-main-verified.commit`. If FULL capture fails with
`NPU graphs must be captured on a non-default stream`, check for a
mismatched Core installation, as observed with vLLM 0.35.0.

**Set the URMA channel count before startup.** To match our A5 tests, set
six channels in each worker container before starting vLLM or MemCache.

```bash
export MF_HYBM_URMA_CHANNEL_NUM=6
```

MemFabric defaults to one channel per peer, which can limit prefetch bandwidth
for 656-byte rows. Setting `enable_hisparse_urma_prefetch` to `true` does not
change the channel count. This environment variable also affects other URMA
transfers in the same process. For P/D over `device_urma`, set the same count
on both Prefill and Decode.

**Enable local prefetch.** Add the JSON boolean alongside `host_pool_gib`
in the existing `HiSparseConnector` in `--kv-transfer-config`. Use only
built-in connectors and leave `kv_connector_module_path` unset. For colocated
serving, keep `kv_role=kv_both` on `HiSparseConnector`. You can use it alone
or in a `MultiConnector` with `AscendStoreConnector` or `OffloadingConnector`.

For P/D, keep `"transfer_backend": "memfabric"` on both `MooncakeConnectorV2`
endpoints. For either Push or Pull, configure exactly one `MooncakeConnectorV2`
with `kv_role=kv_consumer` on Decode.
Place `HiSparseConnector` before it and enable prefetch only on the Decode-side
`HiSparseConnector` child shown below.

```json
{
  "kv_connector": "HiSparseConnector",
  "kv_role": "kv_consumer",
  "kv_connector_extra_config": {
    "host_pool_gib": 56,
    "enable_hisparse_urma_prefetch": true
  }
}
```

When you configure `HiSparseConnector`, vLLM supplies a default HiSparse
configuration if you omit `hisparse_config` from `--attention-config`.
Remove `hisparse_shared_urma` from existing HiSparse configurations.
HiSparse rejects this old key during initialization even if it is `false`.
With the new key set to `true`, unsupported configurations and prefetch
initialization failures stop startup. Omit the key or set it to `false` to
use the standard path.

### Colocated Prefill and Decode

Set `MODEL_PATH` to a checkpoint that supports 1M tokens (1,048,576 tokens). The C8
examples use a 56 GiB host pool as a starting point.
Adjust `host_pool_gib` for your model, KV cache format, and concurrency.

=== "A3"

    Use a model that supports INT8 C8 for both KV caches.

    ```bash
    export VLLM_USE_V2_MODEL_RUNNER=1

    vllm serve "$MODEL_PATH" \
      --max-model-len 1048576 \
      --block-size 128 \
      --kv-cache-dtype int8 \
      --attention-config '{"indexer_kv_dtype":"int8","hisparse_config":{"eager_host_mirror":true}}' \
      --kv-transfer-config '{
        "kv_connector": "HiSparseConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
          "host_pool_gib": 56,
          "transfer_backend": "memfabric"
        }
      }'
    ```

=== "A5"

    On A5 (950PR and 950DT), this example uses native FP8 C8 for both KV caches.

    ```bash
    export VLLM_USE_V2_MODEL_RUNNER=1

    vllm serve "$MODEL_PATH" \
      --max-model-len 1048576 \
      --block-size 128 \
      --kv-cache-dtype fp8 \
      --attention-config '{"indexer_kv_dtype":"fp8","hisparse_config":{"eager_host_mirror":true}}' \
      --kv-transfer-config '{
        "kv_connector": "HiSparseConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
          "host_pool_gib": 56,
          "transfer_backend": "memfabric"
        }
      }'
    ```

    For [local URMA prefetch](#a5-local-urma-prefetch) with TP > 1 (e.g. TP8),
    replace `"transfer_backend": "memfabric"` in this standalone `HiSparseConnector`
    with `"enable_hisparse_urma_prefetch": true` to keep a private pool per rank.

    For a model using BF16 HiSparse, set `--kv-cache-dtype bfloat16` and
    `"indexer_kv_dtype": "bf16"`. Recalculate the host pool size for BF16.

Both commands use MemFabric for host-memory mapping. To reuse full KV
blocks across requests, first [set up MemCache](kv_cache_pool_ascend_store.md#scenario-2-memcache-backend).
Replace `--kv-transfer-config` in the command for your hardware with the JSON
below. AscendStore saves and restores complete blocks of Host Source and NPU
Indexer pages. See [AscendStore settings](#ascendstore-settings) for the
MemCache protocol and other requirements.

```json
{
  "kv_connector": "MultiConnector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "connectors": [
      {
        "kv_connector": "HiSparseConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
          "host_pool_gib": 56,
          "transfer_backend": "memfabric"
        }
      },
      {
        "kv_connector": "AscendStoreConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
          "backend": "memcache",
          "load_async": true,
          "use_layerwise": false
        }
      }
    ]
  }
}
```

With local URMA prefetch off, omit `transfer_backend` from the HiSparse child
to use native ACL registration for a private pool. With prefetch on, each
worker uses its own MemFabric `SHARED+AICPU` pool even if you omit this field.
See [Monitoring AscendStore prefix reuse](#monitoring-ascendstore-prefix-reuse)
for the metrics to check after startup.

#### Automatic host memory budget

On 950PR&950DT Products or HDK 26.1+ (native ACL host-memory mapping), you can
use `hisparse_config.auto_total_host_mem_gib` to enable HiSparse together with
automatic Indexer offloading under prefix caching, splitting the per-rank host
memory budget between `HiSparseConnector` and `OffloadingConnector`:

```bash
VLLM_USE_V2_MODEL_RUNNER=1 vllm serve "$MODEL_PATH" \
  --block-size 128 \
  --kv-cache-dtype bfloat16 \
  --attention-config '{"indexer_kv_dtype":"bf16","hisparse_config":{"eager_host_mirror":true,"auto_total_host_mem_gib":64}}'
```

In MemFabric PD disaggregation with prefix caching enabled, Ascend orders the
auto-assembled `MultiConnector` as
`[HiSparseConnector, OffloadingConnector, MooncakeConnectorV2]` so Decode
checks its local CPU offload cache before requesting a remote prefill transfer.

#### Experimental direct Mooncake Store transfers over HIXL

On Ascend 950, enable prefix caching and use the colocated configuration
above with `backend=mooncake` and `load_async=true` on the AscendStore child.
For native ACL registration, leave local URMA prefetch off and omit
`transfer_backend` on the HiSparse child.
Follow the [Mooncake setup](kv_cache_pool_ascend_store.md#scenario-1-mooncake-backend)
to set `MOONCAKE_CONFIG_PATH` and `protocol=ascend`. Disable SSD offload,
SSD prefetch and sleep mode. Leave `ASCEND_ENABLE_USE_FABRIC_MEM` unset.

For multi-node deployments, verify connectivity between hosts for both HIXL endpoints.
Enable both endpoints before starting the scheduler and workers:

```bash
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["ub_ctp:device","ub_ctp:host"]}'
```

Use an isolated DDR pool. A [timed-out PUT](https://github.com/kvcache-ai/Mooncake/issues/4491)
can overwrite another object. Stop using the affected pool and rebuild it
from trusted data before reuse.

#### Request-sharded decode with AscendStore

Use the [colocated AscendStore configuration](#colocated-prefill-and-decode)
and set `--prefill-context-parallel-size`
greater than 1.
Use DCP=1 and PP=1 with KVPP disabled.
The `FULL` graph mode is unsupported.
Reuse existing external cache entries with PCP=1, and warm the cache after enabling PCP or changing TP or PCP size.

### Prefill and Decode Disaggregation

For QSA P/D with TP1, set `tp_size` to `1` in both the `prefill` and `decode`
sections of Mooncake's `kv_connector_extra_config`. Leave `VLLM_KV_CACHE_LAYOUT` unset.

For SFA serving, start Prefill and Decode on separate hosts with the same
checkpoint and KV formats. These examples use layerwise Push with eager Prefill.
Use matching TP sizes and keep PP, PCP and DCP at 1 on both hosts. Set
`transfer_backend` and `memfabric_transfer_protocol` on **both**
`MooncakeConnectorV2` endpoints. On Decode, put `HiSparseConnector` first
in `MultiConnector` and set `host_pool_gib` there.

`memfabric_transfer_protocol` controls cross-node transfer independently of
[local URMA prefetch](#a5-local-urma-prefetch). For native UB super-plane
transfer, leave `MF_DEVICE_URMA_ENABLE_UBOE` unset. For UBoE, set
`MF_DEVICE_URMA_ENABLE_UBOE=1` on both hosts. To use UBoE and local prefetch
together, use a build with the
[MemFabric coexistence fix](https://gitcode.com/Ascend/memfabric_hybrid/commit/67aade95e51ec720872b4f8b53bc260d1aba1b45)
or a backport. With `1.5.0.dev20261221`, local channel creation can fail
even when cross-node transfer works. We verified coexistence with MemFabric
`1.5.0.dev20261225`. Leave local prefetch off on affected builds.

On A5, [reserve static huge pages](#reserve-static-huge-pages-on-a5-950pr-and-950dt)
before starting Decode.

=== "A3"

    These commands use SDMA over HCCS on both hosts.

    **Prefill**

    ```bash
    export VLLM_USE_V2_MODEL_RUNNER=1

    vllm serve "$MODEL_PATH" \
      --enforce-eager \
      --port 8001 \
      --max-model-len 1048576 \
      --block-size 128 \
      --kv-cache-dtype int8 \
      --attention-config '{"indexer_kv_dtype":"int8"}' \
      --kv-transfer-config '{
        "kv_connector": "MooncakeConnectorV2",
        "kv_role": "kv_producer",
        "kv_port": 28000,
        "kv_connector_extra_config": {
          "transfer_backend": "memfabric",
          "memfabric_transfer_protocol": "sdma",
          "use_layerwise": true
        }
      }'
    ```

    **Decode**

    ```bash
    export VLLM_USE_V2_MODEL_RUNNER=1

    vllm serve "$MODEL_PATH" \
      --port 8002 \
      --max-model-len 1048576 \
      --block-size 128 \
      --kv-cache-dtype int8 \
      --attention-config '{"indexer_kv_dtype":"int8","hisparse_config":{"eager_host_mirror":true}}' \
      --kv-transfer-config '{
        "kv_connector": "MultiConnector",
        "kv_role": "kv_consumer",
        "kv_connector_extra_config": {
          "connectors": [
            {
              "kv_connector": "HiSparseConnector",
              "kv_role": "kv_consumer",
              "kv_connector_extra_config": {"host_pool_gib": 56}
            },
            {
              "kv_connector": "MooncakeConnectorV2",
              "kv_role": "kv_consumer",
              "kv_port": 28100,
              "kv_connector_extra_config": {
                "transfer_backend": "memfabric",
                "memfabric_transfer_protocol": "sdma",
                "use_layerwise": true
              }
            }
          ]
        }
      }'
    ```

=== "A5"

    **Prefill**

    ```bash
    export VLLM_USE_V2_MODEL_RUNNER=1

    vllm serve "$MODEL_PATH" \
      --enforce-eager \
      --port 8001 \
      --max-model-len 1048576 \
      --block-size 128 \
      --kv-cache-dtype fp8 \
      --attention-config '{"indexer_kv_dtype":"fp8"}' \
      --kv-transfer-config '{
        "kv_connector": "MooncakeConnectorV2",
        "kv_role": "kv_producer",
        "kv_port": 28000,
        "kv_connector_extra_config": {
          "transfer_backend": "memfabric",
          "memfabric_transfer_protocol": "device_urma",
          "use_layerwise": true
        }
      }'
    ```

    **Decode**

    ```bash
    export VLLM_USE_V2_MODEL_RUNNER=1

    vllm serve "$MODEL_PATH" \
      --port 8002 \
      --max-model-len 1048576 \
      --block-size 128 \
      --kv-cache-dtype fp8 \
      --attention-config '{"indexer_kv_dtype":"fp8","hisparse_config":{"eager_host_mirror":true}}' \
      --kv-transfer-config '{
        "kv_connector": "MultiConnector",
        "kv_role": "kv_consumer",
        "kv_connector_extra_config": {
          "connectors": [
            {
              "kv_connector": "HiSparseConnector",
              "kv_role": "kv_consumer",
              "kv_connector_extra_config": {"host_pool_gib": 56}
            },
            {
              "kv_connector": "MooncakeConnectorV2",
              "kv_role": "kv_consumer",
              "kv_port": 28100,
              "kv_connector_extra_config": {
                "transfer_backend": "memfabric",
                "memfabric_transfer_protocol": "device_urma",
                "use_layerwise": true
              }
            }
          ]
        }
      }'
    ```

After both services are ready, route requests through the
[D-first proxy](layerwise_and_sparse_kv_cache_offloading.md#4-start-the-pd-proxy).

#### Reserve static huge pages on A5 (950PR and 950DT)

Before starting workers on each host that allocates a shared HiSparse host
pool through MemFabric, reserve static HugeTLB pages on the host. If the
huge page mapping fails, MemFabric can fall back to a file in `/dev/shm`.
Independent TP groups can then contend for the same file and fail to start.

Check the default page size and current reservation on the host.

```bash
grep -E '^(Hugepagesize|HugePages_(Total|Free|Rsvd)):' /proc/meminfo
```

For example, with 2 MiB pages (`Hugepagesize: 2048 kB`), the following
command sets a host-wide target of 255,000 pages (about 498 GiB).
Adjust the target for all pools and other HugeTLB users on the host,
then run the command as root.

```bash
echo 255000 > /proc/sys/vm/nr_hugepages
```

Recheck `/proc/meminfo` before startup. Verify that
`HugePages_Free - HugePages_Rsvd` covers all independent pools.
For example, eight 56 GiB pools on one Decode host require 448 GiB
(229,376 free 2 MiB pages).

#### Contributing Decode DRAM to the KV pool

Start with the [P/D examples](#prefill-and-decode-disaggregation) and follow the
[AscendStore guide](kv_cache_pool_ascend_store.md) to connect both endpoints to
the same MemCache or Mooncake Store pool. Keep the existing HiSparse and
MemFabric P/D settings.

- **Prefill** — Wrap the existing `MooncakeConnectorV2` and an
  `AscendStoreConnector` in a `kv_producer` MultiConnector. Set
  `enable_lookup=true` on the Store for prefix reuse.
- **Decode** — Pass `--no-enable-prefix-caching` and append the following
  entry to `kv_connector_extra_config.connectors` in the Decode example.
  For Mooncake Store, change `backend` to `mooncake`.

```json
{
  "kv_connector": "AscendStoreConnector",
  "kv_role": "kv_consumer",
  "kv_connector_extra_config": {
    "backend": "memcache",
    "enable_lookup": false,
    "save_decode_cache": false,
    "use_layerwise": false
  }
}
```

The Decode Store contributes capacity without reading or saving request KV.

- Omit `store_tp_size` and keep `use_layerwise=false` on the Store,
  even when `MooncakeConnectorV2` uses layerwise Push.
- Budget the Store's DRAM separately from HiSparse's `host_pool_gib`.
- On non-A5 devices, including A3, Decode pooling requires HDK 26.1.0
  or later.

#### Prefill DCP with HiSparse on Decode

For SFA with [Prefill DCP](context_parallel.md#dcp-usage) greater than 1,
adapt the [P/D commands](#prefill-and-decode-disaggregation) as follows.
Layerwise Push to HiSparse requires DCP=1 on both hosts.

- **Both hosts** — Use MemFabric Pull (`"use_layerwise": false` on both `MooncakeConnectorV2` endpoints) and the [Pull proxy](../../tutorials/features/pd_disaggregation_mooncake_multi_node.md#7-example-proxy-for-deployment). For this example, set `--tensor-parallel-size 2 --block-size 128` on both hosts.
- **Prefill** — Add `--decode-context-parallel-size 2 --cp-kv-cache-interleave-size 128` and leave HiSparse disabled.
- **Decode** — Keep PCP=1 and DCP=1, with `HiSparseConnector` before `MooncakeConnectorV2`. Both hosts' kernel block sizes must match the Decode Host Source page size.

### Verifying the Feature

Send a request and check the server's metrics endpoint for the HiSparse miss
counter. The counter can stay at zero when selected rows are already on the NPU.

```bash
curl -fsS http://127.0.0.1:8000/metrics | grep '^vllm:hisparse_cache_misses_total'
```

With local URMA prefetch enabled, check **each worker** for nonzero
`HiSparse URMA bound` and `HiSparse URMA captured` counts. P/D Decode
workers also log `SHARED+AICPU pool ready`. Confirm
`HybmUrmaDeviceCopyMultiLane` in a steady-state Decode trace. A failed
URMA copy during graph replay cannot be retried with AIV gather.

#### Monitoring AscendStore prefix reuse

For disaggregated serving, check the counters on Prefill.
Clear only the local Prefill cache with
`POST /reset_prefix_cache?reset_external=false` before replaying requests.
An external reset can invalidate shared Mooncake Store entries.

Check the server's `/metrics` endpoint for `vllm:external_prefix_cache_hits_total`
and `vllm:ascend_store_load_get_keys_total`. Replay a multi-block prefix after
it leaves the local cache but while the external pool still holds it. Both
counters should increase without additional local hits. Compare outputs
using deterministic sampling to rule out incorrect reuse.

### Optional TENT Environment Setup

These settings apply only to a standalone Mooncake Store using MemFabric.
HiSparse serving does not support the `mooncake_memfabric` backend.
The HIXL and P/D examples above do not require TENT.

Set the following variables on both the Store client and the remote holder.
Use the same `MF_STORE_PROTOCOL` on both hosts: `device_rdma` for RDMA or
`device_urma` for URMA.

```bash
export MC_USE_TENT=1
export MF_STORE_PROTOCOL=device_rdma
export MC_STORE_MEMCPY=0
unset MC_FORCE_TCP
export MC_TENT_CONF='{"transports":{"memfabric":{"enable":true}},"policy":[{"name":"default_memory","segment_type":"memory","transports":["memfabric"]}]}'
```

## Configuration Parameters

| Parameter | Description |
| --- | --- |
| `hisparse_config` | Enables Core HiSparse for the supported sparse Attention backend. |
| `hisparse_config.auto_total_host_mem_gib` | Total host memory budget in GiB for automatic HiSparse configuration (`HiSparseConnector` + `OffloadingConnector` for Indexer under prefix caching). For MLA with private host pools, this budget covers HiSparse and the Indexer **per rank** (with TP=8 on one node, setting `64` GiB can consume close to `512` GiB of host memory). Users of A3 HDK 25.5.1 (which needs `"transfer_backend":"memfabric"`) or `AscendStoreConnector` must use explicit `--kv-transfer-config`. |
| `eager_host_mirror` | Keep `true` for this foundation; Core maintains the Host KV mirror. |
| `host_pool_gib` | Host pool size in GiB. With PCP > 1, budget this amount per worker for the planned context lengths and concurrency. |
| `enable_hisparse_urma_prefetch` (`HiSparseConnector`) | Boolean in `kv_connector_extra_config`, default `false`. Set to `true` to require [A5 local URMA prefetch](#a5-local-urma-prefetch). |
| `device_buffer_size` | Per-request Hot capacity in KV rows. It must hold the deduplicated union of rows selected during speculative verification and fit the resolver's on-chip UB budget. |
| `kv_cache_dtype` / `indexer_kv_dtype` | Select Main and Indexer KV formats independently from model-weight quantization. |
| `use_layerwise` (`MooncakeConnectorV2`) | Set in `kv_connector_extra_config` on both Prefill and Decode. With `false` (default), Decode pulls KV from Prefill. With `true`, Prefill pushes each layer's KV to Decode as it becomes ready. |

### AscendStore settings

The table covers colocated serving. For P/D roles and Store settings, see
[Contributing Decode DRAM to the KV pool](#contributing-decode-dram-to-the-kv-pool).

| Parameter | Description |
| --- | --- |
| `kv_connector` / `kv_role` | In `--kv-transfer-config`, use `MultiConnector` with one `HiSparseConnector` and one `AscendStoreConnector`. Set `kv_role=kv_both` on the parent and both children. |
| `backend` / `load_async` | In the AscendStore child's `kv_connector_extra_config`, set `load_async=true` and choose `backend=memcache` or `backend=mooncake` (experimental HIXL `ub_ctp`). |
| `use_layerwise` / `discard_partial_chunks` | For whole-block caching, set `use_layerwise=false` and `discard_partial_chunks=true` on `AscendStoreConnector`. |
| `protocol` | For MemCache, use `host_tcp` on one node. Across nodes, MemCache also supports `device_sdma` and `device_urma`. For Mooncake Store, use `ascend`. |
| `hisparse_config.eager_host_mirror` | Set to `true` in `--attention-config`, including for Prefill-only saves. |
| `prefill_context_parallel_size` | Use `1`, or a larger size with the request-sharded decode configuration above. |

For `device_urma`, we recommend setting `"transfer_backend": "memfabric"`
in the `HiSparseConnector` child's `kv_connector_extra_config`.

To fall back to local computation after an external load fails, set
`kv_load_failure_policy=recompute` in `--kv-transfer-config`.
