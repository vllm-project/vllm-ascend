# KV Cache Pool Troubleshooting Guide

This guide provides a structured troubleshooting methodology for KV cache pooling and Prefill-Decode (PD) disaggregation in vLLM Ascend. It covers both supported KV pool stacks, cross-node P2P KV transfer, and optional routing/orchestration integration:

- **Route A (`MemCache + MemFabric`)**: `AscendStoreConnector` (`backend="memcache"`) + `memcache_hybrid` (`MetaService` / `LocalService` / `UBSIO`) + `memfabric_hybrid` (`SMEM` / `HYBM` / `HCOM`).
- **Route B (`Mooncake + HIXL`)**: `AscendStoreConnector` (`backend="mooncake"`) and PD connectors (`MooncakeConnectorV1` / `MooncakeConnectorV2` / `MooncakeD2RHConnectorV1` / `MultiConnector`) + `Mooncake Store` / `TransferEngine` (Classic & TENT) + CANN `HIXL` (`HIXL_CS` / `ADXL`).
- **Optional Orchestration Layer**: Proxy servers (`load_balance_proxy_server_example.py`) and cluster orchestrators such as [MindIE Motor](../deployment_guide/using_mindie_motor.md) (`KV Conductor`, `Coordinator`, `Controller`).

Use this guide alongside [KV Cache Pool (Ascend Store)](kv_cache_pool_ascend_store.md) for deployment configuration, [KV Trace](kv_trace.md) for Model Runner V2 address-plan verification, and [Public FAQ](../../faqs.md) for general vLLM Ascend setup issues.

!!! note "Hardware and software coverage"

    This guide covers **Atlas A2 (910B RoCE)**, **Atlas A3 (910C HCCS/SDMA/FabricMem)**, and **Ascend 950DT / 950PR (A5 UB/UBoE/Host RoCE)** deployments across CANN 8.x/9.x, `memcache_hybrid`, `memfabric_hybrid`, `Mooncake`, and CANN `HIXL`/`ADXL`. Reference logs and metrics in this guide were captured on Ascend 950DT (CANN 9.3.0), while hardware-specific differences for Atlas A2 and Atlas A3 are explicitly tagged in each section.

---

## 1. Architecture and 6-Layer Fault Demarcation

Almost every KV pool or PD disaggregation failure stems from a single failing boundary across six layers. Always isolate the owning layer **before** tuning parameters or restarting the cluster.

### 1.1 Unified Control Plane and Data Plane Topology

```mermaid
flowchart TB
    L0["L0: Routing / Orchestration (Optional)<br/>Load-Balance Proxy / MindIE Motor (Coordinator, KV Conductor)"]
    L1["L1: vLLM & vLLM-Ascend Connector<br/>AscendStoreConnector / MooncakeConnectorV1 & V2 / MultiConnector"]

    subgraph RA["Route A: MemCache + MemFabric"]
        L2A["L2A: MemCache (backend=memcache)<br/>MetaService / LocalService / UBSIO (L3 SSD)"]
        L3A["L3A: MemFabric Hybrid<br/>SMEM (ConfigStore / etcd) + HYBM (GVA / BM) + HCOM"]
    end

    subgraph RB["Route B: Mooncake + HIXL"]
        L2B["L2B: Mooncake Store (backend=mooncake)<br/>mooncake_master / HTTP Metadata / FileStorage (SSD)"]
        L3B["L3B: Mooncake TransferEngine (Classic / TENT)<br/>AscendDirectTransport / MemFabricTransport (PD P2P)"]
        L4B["L4: CANN Communication & Runtime<br/>HIXL (HIXL_CS / ADXL) / HCCL / HCCP / ACL Runtime"]
    end

    L5["L5: Hardware, OS, Driver & Interconnect<br/>A2 (RoCE) | A3 (HCCS / SDMA / FabricMem) | A5 (UB / UBoE / Host RoCE)<br/>Linux Buddy / Hugepages / NUMA / Switch PFC & DSCP"]

    L0 -->|"HTTP / ZMQ KV Events"| L1
    L1 --> L2A
    L1 --> L2B
    L1 -.-> L3B
    L2A --> L3A
    L2B --> L3B
    L3B --> L4B
    L3A -->|"HAL / URMA / SDMA / HCOM"| L5
    L4B --> L5
```

### 1.2 Rapid Fault Demarcation Decision Tree

```mermaid
flowchart LR
    S["KV Pool / PD<br/>Issue"] --> Q1{"Startup / Init<br/>or Runtime?"}

    Q1 -->|"Startup / Init"| S1{"Earliest Error<br/>Signature?"}
    S1 -->|"Config / qos_priority /<br/>MMC_LOCAL_CONFIG_PATH"| F1["L1 Connector & Config<br/>Section 3.1"]
    S1 -->|"AccLink errno:111 /<br/>Client not available"| F2["L2/L3 Control Plane & HA<br/>Section 3.2"]
    S1 -->|"207001 / EL0018 / ENOMEM /<br/>HalMemCreate / 0x1f466"| F3["L3/L5 Memory & Hugepages<br/>Section 3.3"]
    S1 -->|"503900 / EI0014 / HCOM 101 /<br/>protocol_desc / CheckQpReady"| F4["L4/L5 Interconnect & Protocol<br/>Section 3.4"]

    Q1 -->|"Runtime"| R1{"Primary<br/>Symptom?"}
    R1 -->|"0% L1 hit<br/>(no errors)"| F5["L0 Routing + L1 Hash Seed<br/>Sections 3.5 & 3.6"]
    R1 -->|"Hang / Timeout<br/>(103901 / 107020 / 507046)"| F6["First Error: L2 -> L3 -> L4 plog<br/>Section 3.5"]
    R1 -->|"Garbled Output /<br/>Accuracy Drop"| F7["CHECKSUM=1 + kv_trace<br/>Section 3.5"]
    R1 -->|"TTFT / TPOT /<br/>Goodput Drop"| F8["Compute vs H2D vs Eviction<br/>Section 4"]
```

### 1.3 Symptom-to-Layer Quick Lookup Matrix

| Symptom / Log Signature | Primary Layer | Route | First Command / Check |
| :--- | :--- | :--- | :--- |
| `Invalid key <ock.mmc.log_path>` / `MMC_LOCAL_CONFIG_PATH is not set` (`rc=-3000`) | L1 / L2A | Route A | Inspect `mmc-local.conf` keys and <code>env &#124; grep MMC_</code> |
| `ValueError: Invalid qos_priority ... QoS must be an integer in [0, 4]` | L1 | Both | Check `kv_connector_extra_config.qos_priority` and `MF_DEVICE_UB_QOS` |
| `MemCache (hybm) store initialization failed ... version.info` | L1 / L5 | Route A | Check `/usr/local/Ascend/driver/version.info` mount inside container |
| `Trying to connect to 127.0.0.1:6000 errno:111` (when Meta is on another port) | L2A | Route A | Check `mmc-local.conf` for typo `meta_service.config_store_url` instead of `local_service.config_store_url` |
| `master_client.cpp:468 Client not available` / `retry 1/20` | L2B | Route B | `curl http://<master>:9003/health` and check `mooncake.json` `master_server_address` |
| `Failed to allocate memory: 207001` / `EL0018` / `mmap ... Cannot allocate memory` | L3 / L5 | Both | Check `/proc/buddyinfo` 2 MB blocks, `grep -i huge /proc/meminfo`, `mfcli mem scan` |
| `protocol_desc=ub_rtp:device conflicts with InterconType=2` (`ErrorNo: 503900`) | L4 | Route B | Unset conflicting `ASCEND_GLOBAL_RESOURCE_CONFIG` or align with board interconnect type |
| `SocketHandShakePlugin: connect() ... Connection refused [111]` (`openSegment failed`) | L3B | Route B | Verify peer TransferEngine RPC IP/port and host firewall (`HCCL_IF_IP` / `local_hostname`) |
| `[Channel] Create failed ... HixlCSClientConnect failed, timeout:33064 ms` | L4 / L5 | Route B | Inspect HIXL plog EID/plane (`plane_pg_0` on standalone A5 without a scale-out switch) and `hccn_tool`/`urma_admin` |
| `TransferEngine initialization previously failed. Restart the process...` | L1 / L3B | Route B | Find the **first** initialization error earlier in the same log, fix it, then restart the process |
| `Failed to start put ... insufficient space` (`rc=-200`) / `MMC_NOT_ENOUGH_MEMORY (-3016)` | L2 | Both | Check `:9003/metrics/summary` or MetaService `/metrics`; lower eviction high watermark or add DRAM |
| `BUFFER_OVERFLOW (-10)` during `FileStorage::AllocateBatch` | L2B | Route B | Increase `MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES` (1 GB aligned on FabricMem) |
| `OffloadObjectHeartbeat failed ... SEGMENT_NOT_FOUND (-101)` | L2B / L1 | Route B | Raise `mooncake_master --client_ttl=120` when `enable_cpu_binding=true` |
| `External prefix cache hit rate: 0.0%` with healthy store & non-zero stored keys | L0 / L1 | Both | Verify identical `PYTHONHASHSEED=0`, `lcm_block_size` <= prompt length, and KV event delivery |
| `507018` (`HybmBatchWrite` AICPU) / `107020` (`HYBM NOTIFY_WAIT`) | L3A / L4 | Route A | Run `mfcli kernel info`, check `libcann_hybm_kernel.so` and `device_urma` link health |
| `507046` / `103901` (`HIXL` timeout / `NOTIFY_WAIT` hang under concurrency) | L4 / L5 | Route B | Check timeout hierarchy (`MC_TRANSFER_TIMEOUT > 2 * ASCEND_TRANSFER_TIMEOUT`) and RoCE PFC/DSCP |
| `Deserialize container size: 0 exceeds limit: 1048576` on `is_exist` miss | L2A | Route A | Known benign log spam on MemCache 1.3.0 (`Ascend/memcache#414`); ignore on miss or upgrade |

---

## 2. 5-Minute Triage and Evidence Collection SOP

### 2.1 The Golden Rules of Demarcation

1. **First-Error Timeline Rule**: Never start debugging from the last Python traceback (`EngineCore failed to start` or `RuntimeError: Mooncake KV transfer failed`). Cascading failures hide the real root cause. Sort logs from **vLLM API/EngineCore**, **MetaService / `mooncake_master`**, **MemFabric / Mooncake TransferEngine**, and **CANN plog** by UTC/local timestamp and locate the **earliest** `ERROR` or `E` line.
2. **Control Plane vs. Data Plane Split**:
    - Failure in **milliseconds** (`errno:111`, `Connection refused`, `rc=-3000`, `ValueError`, `ErrorNo: 503900` during `Initialize`) is almost always **config, port, mount, or TCP handshake** (L1–L3).
    - Failure after **exact timeout boundaries** (`3000 ms`, `5000 ms`, `33064 ms`, `60000 ms`, `120000 ms`) is almost always **link/channel negotiation, network drop, PFC pause storm, or device stream hang** (L3–L5).
3. **Always Compare Against Golden Logs**: Confirm whether initialization, memory registration, and a 2-turn prefix hit pass before investigating concurrency or performance.

### 2.2 End-to-End L1 Hit Verification & Dual-Route Golden Logs Baseline

Before investigating concurrency or performance issues, verify that KV blocks truly round-trip through the L1 DRAM pool (rather than hitting local L0 HBM prefix cache) using a 3-step probe:

1. Start `vllm serve` with `--enable-prefix-caching`, `VLLM_SERVER_DEV_MODE=1`, `PYTHONHASHSEED=0`, and your configured `AscendStoreConnector` backend (`memcache` or `mooncake`).
2. Confirm `lcm_block_size` in EngineCore startup logs (`[pool_worker.py:253]`) and pick a shared prefix length `>= lcm_block_size` (for hybrid MLA + Mamba models such as GLM-5.3, `lcm_block_size` can be larger than the default attention block size).
3. Run Turn 1 → wipe L0 HBM via `/reset_prefix_cache` → run Turn 2 with the same prefix and inspect `/metrics`:

```bash
# Turn 1: Prime shared prefix into L1 pool (expect external_prefix_cache_hits_total = 0)
curl -sS http://127.0.0.1:<port>/v1/completions -H "Content-Type: application/json" \
  -d '{"model":"<your-model>","prompt":[...prefix_tokens_ge_lcm_block_size...,9001],"max_tokens":8,"temperature":0}'

# Wipe L0 HBM prefix cache so Turn 2 MUST load from the L1 pool
curl -sS -X POST http://127.0.0.1:<port>/reset_prefix_cache

# Turn 2: Same prefix + different suffix -> verify L1 external hit
curl -sS http://127.0.0.1:<port>/v1/completions -H "Content-Type: application/json" \
  -d '{"model":"<your-model>","prompt":[...prefix_tokens_ge_lcm_block_size...,9002],"max_tokens":8,"temperature":0}'

# Verify Prometheus counters (expect prefix_cache_hits_total=0 and external_prefix_cache_hits_total > 0)
curl -sS http://127.0.0.1:<port>/metrics | grep -E 'external_prefix_cache_hits_total|ascend_store_load_get_duration_seconds_sum|prefix_cache_hits_total'
```

Compare your startup logs and Turn 2 metrics against these reference healthy baselines (Ascend 950DT, CANN 9.3.0, `lcm_block_size=8320`, `TP=1`, shared prefix `8320` + suffix `128` tokens):

=== "Route A: MemCache + MemFabric (device_urma)"

    **1. Healthy MetaService startup (`mmc-meta.conf`):**

    ```text
    INFO [MMC mmc_configuration.cpp:159 LoadFromFile] Loaded 7 config items:
    INFO [MMC mmc_configuration.cpp:167 LoadFromFile]   ock.mmc.meta_service_url = tcp://127.0.0.1:39400
    INFO [MMC mmc_configuration.cpp:167 LoadFromFile]   ock.mmc.meta_service.config_store_url = tcp://127.0.0.1:39401
    INFO [MMC mmc_configuration.cpp:167 LoadFromFile]   ock.mmc.meta_service.metrics_url = http://127.0.0.1:39402
    INFO [MMC mmc_configuration.cpp:167 LoadFromFile]   ock.mmc.evict_threshold_high = 70
    INFO [MMC mmc_configuration.cpp:167 LoadFromFile]   ock.mmc.evict_threshold_low = 60
    ```

    **2. Healthy vLLM EngineCore + HYBM UB_CTP initialization:**

    ```text
    INFO [factory.py:62] Creating v1 connector with name: AscendStoreConnector and engine_id: ...
    INFO [pool_worker.py:253] use_hybrid: True, use_mamba: True, num_kv_cache_groups: 5, hash_block_size: 8320, lcm_block_size: 8320
    INFO [MMC mmc_configuration.cpp:167 LoadFromFile]   ock.mmc.local_service.protocol = device_urma
    INFO [HYBM hybm_gva_version.cpp:199 HalGvaPrecheck] Driver version V5 found
    INFO [HYBM hybm_entry.cpp:116 hybm_init] hybm init successfully, library version: 1.3.0, ..., deviceId: 0
    INFO [HYBM device_urma_transport_manager.cpp:484 InitLocalDeviceInfoLocked] device_urma selected protocol=UBC_CTP mainboardId=39 deviceId=0 rankId=0
    INFO [HYBM ... GetKernelFilePath] device_urma kernel json path: /usr/local/Ascend/cann-9.3.0/opp/vendors/cust/op_impl/aicpu/hybm/config/libcann_hybm_kernel.json
    INFO [HYBM device_urma_transport_manager.cpp:789 OpenDevice] device_urma OpenDevice success, rank: 0 rankCount: 4 devPhyId: 6
    INFO [HYBM hybm_conn_based_segment.cpp:468 AllocMemory] Successfully allocated DRAM memory via halMemAlloc. addr:0x100003000000 size:4294967296
    ```

    **3. Healthy L1 External Prefix Cache Hit (`POST /reset_prefix_cache` between Turn 1 and Turn 2):**

    ```text
    # Turn 1 (cold prime -> save to MemCache DRAM): 8448 prompt tokens
    # POST /reset_prefix_cache -> {"success":true} (clears L0 HBM)
    # Turn 2 (reuse from MemCache DRAM): 8320 / 8448 tokens hit from L1 (98.48%), 0 from L0 HBM
    vllm:prefix_cache_hits_total{engine="0",model_name="example-model"} 0.0
    vllm:external_prefix_cache_queries_total{engine="0",model_name="example-model"} 16896.0
    vllm:external_prefix_cache_hits_total{engine="0",model_name="example-model"} 8320.0
    vllm:ascend_store_load_get_duration_seconds_count{engine="0",model_name="example-model"} 1.0
    vllm:ascend_store_load_get_duration_seconds_sum{engine="0",model_name="example-model"} 0.0034808999989763834
    vllm:ascend_store_load_get_keys_total{engine="0",model_name="example-model"} 4.0
    vllm:ascend_store_delayed_release_requests{engine="0",model_name="example-model"} 0.0
    ```

=== "Route B: Mooncake Store + HIXL"

    **1. Healthy `mooncake_master` startup & `:59003/metrics/summary` after Turn 1 + Turn 2:**

    ```text
    I1128 22:02:59.893661 master_admin_service.cpp:324] Master admin server started on port 59003
    I1128 22:02:59.893697 master_service.cpp:3759] Restore lifecycle -> Serving
    I1128 22:03:46.430490 master_service.cpp:1126] client_id=..., action=mount_segment, segment_name=192.0.2.10:16468
    I1128 22:03:59.894937 master_admin_service.cpp:315] Master Admin Metrics: role=leader, state=serving, service_ready=true, master={Mem Storage: 16.87 MB / 4.00 GB (0.4%) | ... | Keys: 4 (soft-pinned: 0) | Clients: 1 | ... Ping=1.00/1.00 ... | Eviction: Success/Attempts=0/0, AllocFail=0, PartialAlloc=0}
    ```

    **2. Healthy Mooncake TransferEngine + HIXL initialization (in stdout & CANN `plog`):**

    ```text
    # Mooncake TransferEngine (stdout/stderr):
    I1128 22:04:59.252750 ascend_direct_transport.cpp:120] install AscendDirectTransport for: 192.0.2.10:12824
    I1128 22:04:59.262406 transfer_executor_base.cpp:310] Set LocalCommRes to:{"version":"1.3"}
    I1128 22:05:01.681941 transfer_executor_base.cpp:407] Success to initialize adxl engine:192.0.2.10:20688
    I1128 22:05:01.685066 ascend_allocator.cpp:592] aclrtMallocHost suc, addr: 0x100003000000

    # CANN HIXL debug plog (ASCEND_GLOBAL_LOG_LEVEL=1):
    [INFO] GE [hixl_options.cc:412][HIXL] Parse:  option key: "adxl.LocalCommRes", value: "{"version":"1.3"}"
    [INFO] GE [hixl_cs_server.cc:643][HIXL] Listen:[HixlServer] start to listen on 192.0.2.10:20694
    [INFO] GE [hixl_engine.cc:103][HIXL] Initialize:[HixlEngine] initialize success, local_engine:192.0.2.10:20694, endpoint_count:1, auto_connect:1
    [INFO] GE [hixl_engine.cc:126][HIXL] RegisterMem:[HixlEngine] register mem success, ..., type:host, len:4294967296
    [INFO] GE [hixl_engine.cc:126][HIXL] RegisterMem:[HixlEngine] register mem success, ..., type:device, len:24833402880
    ```

    **3. Healthy L1 External Prefix Cache Hit (`MOONCAKE_STORE_CHECKSUM=1` enabled for integrity checking):**

    ```text
    # Turn 1 (cold prime) -> POST /reset_prefix_cache -> Turn 2: 8320 / 8448 tokens hit from L1 (98.48%), 0 from L0 HBM
    vllm:prefix_cache_hits_total{engine="0",model_name="example-model"} 0.0
    vllm:external_prefix_cache_hits_total{engine="0",model_name="example-model"} 8320.0
    vllm:ascend_store_load_get_duration_seconds_sum{engine="0",model_name="example-model"} 0.024006339997868054
    vllm:ascend_store_load_get_keys_total{engine="0",model_name="example-model"} 4.0
    ```

### 2.3 Component Log Locations, Debug Switches & One-Click Collection

| Layer / Component | Default Log Location | Enable Verbose Debug | Health / Metrics Endpoint or CLI |
| :--- | :--- | :--- | :--- |
| **L1: vLLM / vLLM-Ascend** | stdout / stderr | `VLLM_LOGGING_LEVEL=DEBUG`, `--additional-config '{"kv_pool_range_debug":true}'` | `curl http://127.0.0.1:8000/metrics` (`vllm:ascend_store_*`, `vllm:external_prefix_cache_*`) |
| **L2A: MemCache** | `/var/log/memcache_hybrid/` (or `ock.mmc.log_path` in `mmc-meta.conf` only) | `ock.mmc.log_level = debug` | `curl -sS http://<meta_ip>:<metrics_port>/metrics` (`memcache_*`) |
| **L3A: MemFabric Hybrid** | `/var/log/memfabric_hybrid/` (incl. `ptracer` telemetry) | `export MF_LOG_LEVEL=0` (`0`=DEBUG, `1`=INFO, `2`=WARN, `3`=ERROR) | `mfcli version`, `mfcli kernel info`, `mfcli mem scan`, `mfcli logs --output-dir=/tmp` |
| **L2B: Mooncake Store** | `--log_dir` / glog stderr (`--alsologtostderr=true`) | `--v=1`, `MOONCAKE_STORE_CHECKSUM=1` | `curl http://<master>:9003/health`, `/metrics/summary`, `/metrics` |
| **L3B: Mooncake TransferEngine** | glog stderr | `MC_LOG_LEVEL=INFO` (or `DEBUG`), `MC_TE_METRIC=1` | 5 s periodic transport metrics log (`MC_TE_METRIC=1`) |
| **L4: CANN / HIXL / HCCL** | `/root/ascend/log/{run,debug}/plog/` (override via `ASCEND_PROCESS_LOG_PATH`) | `ASCEND_GLOBAL_LOG_LEVEL=1` (`0`=DEBUG, `1`=INFO, `2`=WARN, `3`=ERROR), `ASCEND_SLOG_PRINT_TO_STDOUT=0` | `msnpureport -f` (device firmware `device_fw.log`), `msprof` |
| **L5: Hardware / OS / Net** | `dmesg`, `/proc/buddyinfo`, `/proc/meminfo` | N/A | `npu-smi info`, `hccn_tool`, `urma_admin show`, `ethtool <nic>` |
| **L0: MindIE Motor (Optional)** | Coordinator / Controller / KV Conductor logs | `MOTOR_LOG_LEVEL=DEBUG` | Coordinator `/metrics`, KV Conductor `/events` & hit-rate telemetry |

Run this **60-second evidence triage bundle** whenever an incident occurs:

```bash
# 1. Host memory fragmentation (2 MB buddy blocks) & hugepages
ps=$(getconf PAGESIZE 2>/dev/null || echo 4096)
awk -v ps="$ps" 'BEGIN {o=0; while ((2^o)*ps < 2097152) o++} $4=="Normal" {s+=$(5+o)} END {print "free_2mb_blocks=" (s+0)}' /proc/buddyinfo
grep -iE 'MemAvailable|HugePages|Hugepagesize|Hugetlb' /proc/meminfo

# 2. NPU health, HBM usage, and active processes
npu-smi info

# 3. Route A one-click collector (collects OS, HDK, CANN, MemCache, MemFabric, plog, dmesg)
mfcli logs --output-dir=/home/kvpool_triage --hours=2

# 4. Route B master summary & HIXL plog error scan
curl -sS http://127.0.0.1:9003/metrics/summary
grep -rnE '\[ERROR\].*\[HIXL\]|ErrorNo: (10390|20390|50390)|507018|507046|107020|207001|EL0018|EI0014' \
  "${ASCEND_PROCESS_LOG_PATH:-/root/ascend/log}" | head -n 50

# 5. Collect device-side firmware/SDMA/CQE logs when timeouts or hangs occur
msnpureport -f
```

!!! warning "Avoid writing large diagnostic archives to `/`"

    CANN `plog` directories and `msnpureport -f` archives can grow to multiple gigabytes. Always point `--output-dir`, `ASCEND_PROCESS_LOG_PATH`, and `mooncake_master --log_dir` to a high-capacity data volume (for example `/home` or `/data`), not `/`.

---

## 3. Layer-by-Layer Deep Diagnosis SOP

### 3.1 Startup, Container Mounts & Version Compatibility (L1 / L5)

Run this checklist whenever `vllm serve` exits before printing `Application startup complete`:

1. **Driver `version.info` mount check (Route A)**:
   `MemFabric` (`HYBM`) validates the host Ascend driver `Innerversion` inside `/usr/local/Ascend/driver/version.info`. Containers that mount only `/usr/local/Ascend/driver/lib64` trigger:

   ```text
   RuntimeError: MemCache (hybm) store initialization failed with return code -1.
   A common cause is an Ascend driver version that does not meet the memfabric minimum requirement,
   or a missing/empty driver version file at /usr/local/Ascend/driver/version.info (detected Innerversion: <unknown>).
   ```

   **Fix**: Mount the full driver directory `-v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro` and verify `cat /usr/local/Ascend/driver/version.info` inside the container.

2. **Required container mounts by hardware generation**:
    - **All platforms**: `/usr/local/Ascend/driver`, `/usr/local/sbin/npu-smi`, `/etc/hccn.conf`, `/usr/local/dcmi`.
    - **Ascend 950DT / 950PR (A5) UB/UBoE**: Additionally mount `/dev/ummu`, `/dev/uburma`, `/usr/bin/urma_admin`, `/usr/bin/urma_perftest`, and `/etc/hccl_rootinfo.json` (when using `--privileged` or explicit `--device` mappings). On A5, disable custom-op signature verification via `npu-smi set -t custom-op-secverify-*` if required by your HDK release before loading custom AICPU kernels.

3. **Shared library & duplicate `.so` conflicts**:
    - **Route A**: Ensure `LD_LIBRARY_PATH` includes `memcache_hybrid/lib` and `memfabric_hybrid/lib` from the **exact active Python environment** (`python3 -c "import memcache_hybrid; print(memcache_hybrid.__file__)"`). Mixing two Python site-packages or leftover `memfabric 1.2.0` duplicate `.so` paths causes `unpack response body failed, result: -1` or immediate aborts ([vllm-ascend#20066](https://github.com/vllm-project/vllm-ascend/issues/20066)).
    - **Route B**: Include `site-packages/mooncake` and `/usr/local/lib` in `LD_LIBRARY_PATH`, and verify `ldd $(python3 -c "import hixl; print(hixl.__file__)")` resolves `libcann_hixl.so` from the active `ASCEND_HOME_PATH`.

4. **Strict configuration validation pitfalls**:
    - **Missing `MMC_LOCAL_CONFIG_PATH`**: `ERROR [MMC mmc.cpp:309 mmc_init] MMC_LOCAL_CONFIG_PATH is not set` (`rc=-3000`).
    - **Meta-only keys in `mmc-local.conf`**: Keys such as `ock.mmc.log_path` are accepted in `mmc-meta.conf`, but **strictly rejected** in `mmc-local.conf`:

      ```text
      Invalid key <ock.mmc.log_path>.
      ERROR [MMC mmc.cpp:239 LoadAndValidateConfig] Failed to setup config
      ```

    - **Invalid `qos_priority`**: Both `MemcacheBackend` and `MooncakeBackend` validate `qos_priority` as an integer in `[0, 4]` at startup and fail fast:

      ```text
      ValueError: Invalid qos_priority 9 in kv_connector_extra_config: QoS must be an integer in [0, 4].
      ```

    - **HiSparse protocol constraint**: Using HiSparse with `AscendStoreConnector` requires `ock.mmc.local_service.protocol = host_tcp` in `mmc-local.conf`; any other value fails fast during connector initialization.

### 3.2 Control Plane, Metadata Service & HA Failover (L2 / L3)

=== "Route A: MemCache MetaService + SMEM ConfigStore"

    1. **Verify `MetaService` liveness & metrics**:

       ```bash
       curl -sS http://<meta_ip>:<metrics_port>/metrics | grep -E '^memcache_(total_capacity|allocated_bytes|stored_keys|alloc_failures|evict_operations)'
       ```

       Note: Use `curl` (some minimal Python HTTP clients fail with `IncompleteRead` if the server closes connections without chunked framing).

    2. **Catch the silent `config_store_url` copy-paste trap ([Ascend/memcache#381](https://gitcode.com/Ascend/memcache/issues/381))**:
       If you copy `ock.mmc.meta_service.config_store_url` from `mmc-meta.conf` into `mmc-local.conf` (instead of `ock.mmc.local_service.config_store_url`), `LoadFromFile` **accepts the key without error**, then `AccLink` silently falls back to `127.0.0.1:6000`:

       ```text
       INFO [MMC mmc_configuration.cpp:167 LoadFromFile]   ock.mmc.meta_service.config_store_url = tcp://127.0.0.1:39401
       INFO [AccLink acc_tcp_server_default.cpp:536 ConnectToPeerServer] Trying to connect to 127.0.0.1:6000 errno:111, retry times:0
       ```

       **Fix**: Always use `ock.mmc.local_service.config_store_url` in `mmc-local.conf`.

    3. **SMEM membership & scale-out startup failures**:
        - `AutoRanking failed`: `ock.mmc.local_service.world_size` is smaller than the total number of joining ranks across all nodes/instances.
        - `SmemNetGroupEngine join timeout`: Slow model weight loading or large DRAM registration exceeds the default join timeout (120 s in older builds, [Ascend/memfabric_hybrid#668](https://gitcode.com/Ascend/memfabric_hybrid/issues/668)). Raise `MF_GROUP_JOIN_MAX_TIMEOUT` and `HCCL_EXEC_TIMEOUT`.
        - **etcd HA failover (`-3004` / client-only `init_bm=False` failure)**:
            - Reserve a dedicated port range via `MF_CONFIG_STORE_PORT_START` / `MF_CONFIG_STORE_PORT_END` so HA leader failover does not fail with port starvation.
            - On older MemCache builds prior to [Ascend/memcache#365](https://gitcode.com/Ascend/memcache/issues/365), scheduler-only (`init_bm=False`) processes failed to discover dynamic etcd leader ports and tried static `meta_service_url`; upgrade MemCache to a release containing `#365`.
        - **Process freeze (`SIGSTOP`) DRAM loss**: If a `LocalService` stalls beyond the ConfigStore heartbeat timeout (60 s), older releases reconnected without replaying BM registration, leaving `memcache_total_capacity_bytes{medium="dram"}` permanently reduced ([Ascend/memcache#394](https://gitcode.com/Ascend/memcache/issues/394)); restart the affected worker or upgrade.

=== "Route B: Mooncake Master + HTTP Metadata Server"

    1. **Verify `mooncake_master` readiness and active segments**:

       ```bash
       curl -sS http://<master_ip>:9003/health
       curl -sS http://<master_ip>:9003/metrics/summary
       ```

       Confirm `service_ready=true`, `Clients > 0`, and `Mem Storage` denominator equals the sum of mounted `global_segment_size` across all contributing workers.

    2. **Diagnose `Client not available` / retry loops**:
       When `master_server_address` is unreachable or `mooncake_master` is down, the client retries 20 times before aborting:

       ```text
       E1128 22:04:15.255744 master_client.cpp:468] Client not available
       W1128 22:04:15.256403 real_client.cpp:1189] Failed to create client on port 13769, retry 1/20
       ```

       Check port reachability (`nc -zv <master_ip> 50088`), `metadata_server` HTTP reachability (`http://<meta_ip>:8080/metadata`), and ensure HTTP proxy variables (`http_proxy`, `https_proxy`, `HTTP_PROXY`, `HTTPS_PROXY`) are **unset** so local requests do not route through a corporate proxy.

    3. **Stale segments & `SEGMENT_NOT_FOUND (-101)`**:
        - When restarting vLLM during debugging, restart `mooncake_master` together or wait for `client_ttl` expiry to avoid `warn=segment_already_exists`.
        - If `OffloadObjectHeartbeat failed, error code is SEGMENT_NOT_FOUND` appears with `enable_cpu_binding=true`, vLLM-Ascend's `bind_cpus()` / `migratepages` starved Mooncake's background Ping thread under the default `client_ttl=10`. Raise `mooncake_master --client_ttl=120` and upgrade Mooncake to `> v0.3.11` for automatic `LOCAL_DISK` remounting.

### 3.3 Memory Allocation, Hugepages, Alignment & MR Registration (L3 / L5)

Host memory and NPU memory failures produce look-alike `out of memory` errors with completely different root causes. Use this table to distinguish them immediately:

| Error Signature | True Resource Exhausted | Diagnostic Command | Resolution |
| :--- | :--- | :--- | :--- |
| `aclrtMallocHostWithCfg ... 207001` / `EL0018` / `ascend_allocator.cpp:589 Failed to allocate memory: 207001` (`rc=-600`) | **Host 2 MB contiguous pinned memory** (Linux buddy fragmentation or oversized `global_segment_size`) | `awk` on `/proc/buddyinfo` (order 9 for 4 KB page, order 5 for 64 KB page) | Drop clean page cache (`echo 3 > /proc/sys/vm/drop_caches`) + compact (`echo 1 > /proc/sys/vm/compact_memory`) before start; verify `global_segment_size` fits free RAM. See [FAQ #26](../../faqs.md#faq-host-pinned-memory-207001). |
| `Unable to alloc size:4294967296 with hugepage via mmap, error: 12, Cannot allocate memory` | **OS HugePages (`HugePages_Total=0`)** or **NUMA-local contiguous pool = 0 GB** | `grep -i huge /proc/meminfo` & `mfcli mem scan` | Note: `MemCache LocalService` automatically falls back from `mmap` to `halMemAlloc` on A5, whereas `mfcli benchmark` fails unless hugepages are allocated. On A5, **clean residual 1 GB / 2 MB hugepages** before production `vllm serve` to avoid performance degradation. |
| `DevMemAllocHugePageManaged` failed / `torch.OutOfMemoryError` on NPU | **NPU HBM capacity** | `npu-smi info` (HBM-Usage) | Lower `--gpu-memory-utilization`, `--max-model-len`, or enable `--no-disable-hybrid-kv-cache-manager` for DeepSeek-V4 ([vllm-ascend#9975](https://github.com/vllm-project/vllm-ascend/issues/9975)). |
| `ibv_cmd_create_cq failed, ret 12` | **NPU Device OS system memory** (NOT HBM!) — common with too many QP/CQ pairs across large TP/DP | Check `plog` for `ibv_cmd_create_cq` (`ENOMEM`) vs HBM free | Reduce concurrent HIXL connections, lower `global_segment_size` / region count, or upgrade CANN/HDK ([cann/hixl#382](https://gitcode.com/cann/hixl/issues/382), [Mooncake#4916](https://github.com/kvcache-ai/Mooncake/issues/4916)). |
| `adxl MallocMem` / `aclrtMapMem` returns `Invalid_Argument` | **Alignment violation**: HCCS requires **2 MB** alignment; A3 `ASCEND_ENABLE_USE_FABRIC_MEM=1` requires **1 GB** integer multiple | Inspect `global_segment_size` and `MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES` | Round `MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES` to an integer multiple of `1 GiB` (default 1.25 GiB fails on FabricMem!). Note MemCache aligns `dram.size` up to `1 GB` automatically (`ValidateLocalServiceConfig`). |
| `AddVaInfo failed: address overlap` | **MemFabric GVA reservation mismatch** | Compare `ock.mmc.local_service.max.dram.size` across all nodes | Keep `max.dram.size` (and `max.hbm.size`) identical across all ranks in the same MemFabric group. |
| `HalMemCreate ret: 6` | **Kernel 6.6 `alloc_contig_range` / HCCS address window / NUMA fragmentation** | `mfcli mem scan` & <code>dmesg &#124; tail</code> | Verify per-NUMA free contiguous capacity (an individual NUMA node can report `0.00 GB` free contiguous memory even when total host `MemAvailable` is large). Reclaim cache or rebalance NUMA binding. |
| `0x1f466` during RDMA MR registration (>30 GB) | **NIC 4K Memory Region (MR) table limit** | Check `hybm` / `hixl` register region count | Register fewer, larger contiguous buffers or enable hugepages/large-segment allocation. |
| `ENOSPC` under `HOST_SHM` / `/dev/shm` | **Container `--shm-size` exhausted or stale shm files** | `df -h /dev/shm` & `ls -la /dev/shm` | Increase Docker `--shm-size` and clean stale shm files from crashed processes. |

### 3.4 Interconnect & Link Establishment Across A2 / A3 / A5 (L4 / L5)

#### Hardware Generation Differences

| Dimension | Atlas A2 (Ascend 910B) | Atlas A3 (Ascend 910C SuperPoD) | Ascend 950DT / 950PR (A5) |
| :--- | :--- | :--- | :--- |
| **Primary Data Fabric** | Intra/inter-node **RoCE** (`HCCL_INTRA_ROCE_ENABLE=1` for intra-node) | Intra-SuperPoD **HCCS** (`SDMA` / `FabricMem`), inter-SuperPoD **RoCE** | **Unified Bus (UB)** (`UB_CTP` / `UB_MEM` / `UB_RTP`), **UBoE**, and **Host RoCE** |
| **MemCache Protocol (`ock.mmc.local_service.protocol`)** | `device_rdma` (do **not** leave template default `device_sdma` on A2, [MindIE-Motor#960](https://gitcode.com/Ascend/MindIE-Motor/issues/960)) or `host_rdma` / `host_tcp` | `device_sdma` (intra-SuperPoD HCCS) or `device_rdma` / `host_rdma` | `device_urma` (UB), `device_uboe` (UBoE), `host_rdma` (1825 NIC), `host_tcp` |
| **Mooncake / HIXL Key Env** | Standard `HCCL_IF_IP`, `/etc/hccn.conf`; ensure matching TLS across nodes | `ASCEND_ENABLE_USE_FABRIC_MEM=1` (LCN >= 1.5, 1 GB alignment); note dual-die isolation on same card ([cann/hixl#1037](https://gitcode.com/cann/hixl/issues/1037)) | `ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'` (auto-discovery on CANN 9.2+/9.3); set `ASCEND_GLOBAL_RESOURCE_CONFIG` **only** when matching board `InterconType` |
| **`hccn_tool` CLI Syntax** | `hccn_tool -i 0 -link -g`<br/>`hccn_tool -i 0 -ip -g`<br/>`hccn_tool -i 0 -tls -g`<br/>`hccn_tool -i 0 -pfc -g` | Same `-i <id> -<cmd> -g` syntax as A2, plus 1520 switch HCCS map checks | **New argument order (`mode` first!)**: do not reuse the A2/A3 order. Refer to the mode-first `hccn_tool` commands in the [HIXL Troubleshooting Handbook](https://gitcode.com/cann/hixl/wiki/HIXL%E5%B8%B8%E8%A7%81%E9%97%AE%E9%A2%98%E5%AE%9A%E4%BD%8D%E6%89%8B%E5%86%8C.md) (section `A5常见问题` > `常见网络配置排查`: `UB`, `UBoE`, `UB-RTP`, `Host RoCE`, `TLS`)<br/>Plus UB EID check: `urma_admin show` |

#### Differentiating HIXL's Two Internal Paths (`HIXL_CS` vs. `ADXL`)

Always grep CANN debug `plog` (`ASCEND_GLOBAL_LOG_LEVEL=1`) to identify which internal HIXL path is active before analyzing errors or performance:

```bash
grep -rnE 'HixlServer|HixlClient|UbMemEndpoint|AdxlInnerEngine|Connect statistic info|Direct transfer statistic info' \
  "${ASCEND_PROCESS_LOG_PATH:-/root/ascend/log/debug/plog}" | head -n 40
```

- **`HIXL_CS` path** (used on A5 with `LocalCommRes version:1.3`, `protocol_desc`, or `FabricMem`): Logs `[HixlServer]`, `[HixlClient]`, `[UbMemEndpoint]`, `[Channel] Create`, `HixlCSClientConnect`. **Does not** emit 80-second `Direct transfer statistic info` EVENT summaries; use `msprof` instead.
- **`ADXL` direct HCCL path** (classic A2/A3 RoCE/HCCS): Logs `AdxlInnerEngine`, `HcclCommPrepare`, and periodic 80-second `EVENT` records (`Connect statistic info`, `Direct transfer statistic info`).

#### High-Frequency Link-Establishment Failures

1. **Layer 3 Handshake vs. Layer 4 Data Channel Demarcation**:
    - **Layer 3 TCP handshake failure (0.2 ms fast fail)**:

      ```text
      E1128 22:19:50.634300 transfer_metadata_plugin.cpp:1291] SocketHandShakePlugin: connect()192.0.2.10:59999: Connection refused [111]
      E1128 22:19:50.634320 transfer_engine_py.cpp:1097] batchTransferSync: openSegment failed for 192.0.2.10:59999
      ```

      **Root cause**: Wrong peer IP/port, peer process exited, `VLLM_HOST_IP`/`HCCL_IF_IP` empty (note `hixl_utils.cc:333 IP is invalid: , listen info = :20651` when `$HOST_IP` is unset!), or firewall blocking TCP handshake.

    - **Layer 4 HIXL channel timeout (`3000 ms` / `33064 ms` hang)**:

      ```text
      [Channel] Create failed, local=[protocol=ub_ctp, addr=EID[00000000003f0300:00100000df25eb05], devPhyId=7],
        remote=[protocol=ub_ctp, addr=EID[00000000003f0300:00100000df25cb05], devPhyId=6], type=0, index=1 [endpoint.cc:303]
      [HixlClient] Exchange endpoint info failed. peer:192.0.2.10:20602 [hixl_cs_client.cc:1321]
      HixlCSClientConnect failed, timeout:33064 ms [hixl_cs.cc:296]
      ```

      **Root cause**: TCP handshake succeeded, but UB/RoCE data-plane channel creation timed out. On standalone 8-card A5 servers without an external scale-out switch, auto-generated `plane_pg_0` (`003f:0300` scale-out EID) has no remote peer and loops `errNo=114 (EALREADY)` until timeout ([cann/hixl#1059](https://gitcode.com/cann/hixl/issues/1059)). On multi-node A2/A3 RoCE clusters, check `hccn_tool -i <id> -tls -g` (TLS switch must match on all nodes!), `hccn_tool -i <id> -link -g`, and cross-node `hccn_tool -i <id> -ping -g address <peer_ip>`.

2. **`protocol_desc` vs. `InterconType` conflict on A5**:

   ```text
   E19999: protocol_desc=ub_rtp:device conflicts with InterconType=2 [GenScaleOutByProtocolDesc][endpoint_generator_v2.cc:238]
   Failed to initialize AdxlEngine after 4 attempts, status: 503900
   ```

   **Root cause**: Forcing `ub_rtp:device` (or `roce:device` / `ub_mem:device`) when the board topology (`atlas_850_1.json`) reports `InterconType=2`. **Fix**: Leave `ASCEND_GLOBAL_RESOURCE_CONFIG` unset (using `ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'`) or configure only a protocol descriptor supported by the board's interconnect topology.

3. **Same-card multi-process `EI0014` (`Ranktable_Check_Failed`) & `kv_port` collisions**:
    - Two HIXL engines sharing one card collide unless given distinct `comm_resource_config.listen_port` values.
    - Keep vLLM `kv_port` outside HIXL/ADXL's dynamic listen range `[20000, 20000 + N * 1000)` and assign non-overlapping `kv_port`, `lookup_rpc_port`, `HCCL_IF_BASE_PORT`, `HCCL_NPU_SOCKET_PORT_RANGE`, and (for D2RH) `d2rh_zmq_port` / `d2rh_scheduler_ready_port` per instance.
    - In `mfcli benchmark --protocol host_tcp`, passing the default wildcard `tcp://0.0.0.0:10005` triggers `[HCOM service_imp.cpp:151] Driver start failed, res:101`; always pass a routable interface IP via `--nic tcp://<host_ip>:<port>`.

### 3.5 Runtime Transfer, Lease, Hang & Consistency Troubleshooting (L1–L4)

#### 1. Enforce the Timeout Hierarchy (Mooncake + HIXL)

Violating the timeout ordering causes silent target-buffer corruption or premature retries. Mooncake TransferEngine explicitly warns when the budget is inverted:

```text
W1128 22:07:43.067240 transfer_executor_base.cpp:181] MC_TRANSFER_TIMEOUT (30s) does not cover the Ascend transfer budget:
a transfer that hits ASCEND_TRANSFER_TIMEOUT (33064ms) is retried up to 2 times, so the outer deadline must be greater than 67s,
or a batch transfer can return while the Ascend transport is still writing the target buffer.
Raise MC_TRANSFER_TIMEOUT or lower ASCEND_TRANSFER_TIMEOUT.
```

Always enforce these inequalities:

- `MC_TRANSFER_TIMEOUT (s) > 2 × ASCEND_TRANSFER_TIMEOUT (s) + margin` (for example, `ASCEND_TRANSFER_TIMEOUT=15000` ms → `MC_TRANSFER_TIMEOUT=45` s; or default `33064` ms → `MC_TRANSFER_TIMEOUT >= 75` s).
- `mooncake_master --default_kv_lease_ttl (ms) > max(ASCEND_CONNECT_TIMEOUT, ASCEND_TRANSFER_TIMEOUT)`.
- On RoCE clusters, keep `HCCL_RDMA_TIMEOUT` aligned so an RDMA retry storm does not outlive `ASCEND_TRANSFER_TIMEOUT` ([cann/hixl#1090](https://gitcode.com/cann/hixl/issues/1090)).

#### 2. `TransferEngine initialization previously failed` Latch Guard

If a process retries `TransferEngine` initialization after an earlier failure, vLLM Ascend intentionally latches the failure to prevent native transport leaks ([Public FAQ #8](../../faqs.md#8-does-vllm-ascend-support-prefill-decode-pd-disaggregation-feature)):

```text
[Attempt 1] RuntimeError: TransferEngine initialization failed with ret_value: -1. Restart the process before retrying.
[Attempt 2] RuntimeError: TransferEngine initialization previously failed. Restart the process before retrying to avoid leaking native resources.
```

**Action**: Scroll **up** to Attempt 1's native error (such as `ErrorNo: 503900` or `CheckIp`), fix the root cause, and **restart the worker process**.

#### 3. Device Stream Hang / AICPU Faults (`507018`, `507046`, `107020`, `103901`)

- **`507018` (`AclrtSynchronizeStream` / `HybmBatchWrite` AICPU error)**:
    1. Run `mfcli kernel info` and confirm `state: installed` and `cann-hybm-compat.tar.gz` is listed in `ascend_package_load.ini`. If missing, run `mfcli kernel install`.
    2. Check `python3 -c "import memfabric_hybrid"` (importing triggers kernel registration on older packages) and verify `device_urma` is not suffering early-active link mismatch ([Ascend/memfabric_hybrid#626](https://gitcode.com/Ascend/memfabric_hybrid/issues/626)).
- **`107020` (`HYBM NOTIFY_WAIT` timeout)** or **`507046` / `103901` (`HIXL` `NOTIFY_WAIT` timeout under concurrency, [cann/hixl#1111](https://gitcode.com/cann/hixl/issues/1111))**:
    1. Collect `msnpureport -f` and grep `device_fw.log` for `sdma move COMPERR ERROR` or `error cqe`.
    2. Check peer process liveness (did a peer rank crash mid-write?) and verify switch PFC / DSCP consistency (Section 4.3).
    3. On Route A, verify `memcache_hybrid` / `memfabric_hybrid` includes the disconnect drain-window alignment fix ([Ascend/memfabric_hybrid#659](https://gitcode.com/Ascend/memfabric_hybrid/issues/659)) and Meta lock-free cleanup fix ([Ascend/memcache#390](https://gitcode.com/Ascend/memcache/issues/390)).

#### 4. Zero (`0%`) L1 External Prefix Cache Hit Rate Checklist

When the store is healthy (`Clients > 0`, `stored_keys > 0`) yet `vllm:external_prefix_cache_hits_total` stays `0`, check these **five exact causes** in order:

1. **`PYTHONHASHSEED` mismatch**:
   Without a fixed `PYTHONHASHSEED=0` across every instance and restart, Python randomizes hash seeds per process. Even against a warm shared pool, a mismatched hash seed drops the L1 hit rate to `0.0%` and forces full prefill recomputation.
2. **Prompt shorter than `lcm_block_size`**:
   Check startup log `[pool_worker.py:253] hash_block_size: ..., lcm_block_size: ...`. For hybrid MLA + Mamba models (for example GLM-5.3), `lcm_block_size` can be `1152` or `8320` tokens; prompts shorter than one aligned block never produce a full hashable block for L1 storage.
3. **Key format drift across upgrades or topology**:
   Layerwise keys encode `model[@group_id][@pp{pp_rank}]@hash@rank`. Upgrading across strided-MLA or changing `--served-model-name`, TP, or PP invalidates existing keys in a shared pool.
4. **Disabled lookup or `consumer_is_to_load=false` on Decode**:
   In PD + Pool (`MultiConnector`) deployments where only Prefill reads/writes L1, verify Decode intentionally sets `consumer_is_to_load=false` while Prefill sets `kv_role="kv_producer"` and `enable_prefix_caching=true`.
5. **Eviction before reuse**:
   Check `memcache_evict_operations_total` or Mooncake `Eviction: keys=...`; if the pool capacity is smaller than the active working set, keys are evicted before Turn 2 arrives.

#### 5. Garbled Output, Silent Data Corruption & PD Isolation Probes

- **Data integrity verification (Route B)**: Enable `export MOONCAKE_STORE_CHECKSUM=1` on Mooncake clients. Any in-flight RDMA/UB corruption or overwritten buffer surfaces deterministically as `CHECKSUM_MISMATCH (-801)` instead of silent garbage tokens.
- **Address-plan verification (L1 MRV2)**: Enable `--additional-config '{"kv_trace":{"enabled":true,"action":"log"}}'` (see [KV Trace](kv_trace.md)) to detect slot-mapping swaps, shifted writes, or logical-block-order violations (`kv_trace.violation`), and `--additional-config '{"kv_pool_range_debug":true}'` to emit `[KVPOOL_RANGE_DEBUG]` structured range traces.
- **Decode-side PD isolation without Prefill (`MooncakeConnectorV2`)**: Send a direct request to the Decode instance with `kv_transfer_params.do_virtual=true` and `do_remote_prefill=true` (see [Single-Node PD Verification](../../tutorials/features/pd_disaggregation_mooncake_single_node.md#decode-health-probes-without-a-prefill-service)) to verify whether D-side scheduling and inference are healthy independently of P→D KV transfer.
- **Load failure policy**: Set `kv_load_failure_policy` (`"recompute"` vs. `"fail"`) deliberately—use `"fail"` during integration testing so `-704` / `-800` / `-3102` failures surface immediately instead of silently degrading to recomputation.

### 3.6 Optional Orchestration & Routing-Layer Demarcation (L0 — Proxy / MindIE Motor)

When vLLM Ascend runs behind a load-balancing proxy or an orchestrator such as [MindIE Motor](../deployment_guide/using_mindie_motor.md) (`Coordinator`, `Controller`, `KV Conductor`), demarcate **L0 routing faults** from **L1–L4 KV pool faults** before inspecting NPU logs:

1. **Prefix-aware routing misses (`KV Conductor` hit rate << expected)**:
    - **Duplicate `--kv-events-config` flag ([Ascend/MindIE-Motor#968](https://gitcode.com/Ascend/MindIE-Motor/issues/968))**: Inspect the rendered `vllm serve` command line (`ps -ef | grep vllm`). If `--kv-events-config` appears twice, the second copy can reset `publisher=null` and `enable_kv_cache_events=false`, silently starving KV Conductor of all cache events.
    - **Sharded `AscendStore` events dropped under `MultiConnector` / PCP ([Ascend/MindIE-Motor#932](https://gitcode.com/Ascend/MindIE-Motor/issues/932))**: Under PCP/TP sharded writes, only one worker emits `BlockStored(medium=cpu)`; event aggregators that intersect worker events drop L1 CPU events, causing KV Conductor to miss L1-cached prefixes.
    - **`block_size_mismatch` / `PYTHONHASHSEED`**: Confirm KV Conductor's configured block size matches vLLM's logged `hash_block_size` (especially for hybrid Mamba/MLA models) and all engine replicas share `PYTHONHASHSEED=0`.
2. **PD Proxy mismatch**:
    - `MooncakeLayerwiseConnector` / `MooncakeConnectorV2` (`use_layerwise=true`) requires `load_balance_proxy_layerwise_server_example.py` (routes D first, then P). Using the non-layerwise proxy (`load_balance_proxy_server_example.py`, P first then D) causes request hangs or missing remote metadata.
3. **Kubernetes / Pod device ID & failover drift**:
    - **Unprivileged Pod physical vs. logical NPU ID ([Ascend/MindIE-Motor#961](https://gitcode.com/Ascend/MindIE-Motor/issues/961), [#924](https://gitcode.com/Ascend/MindIE-Motor/issues/924))**: When Ascend Device Plugin mounts `/dev/davinci2..5` into an unprivileged container, CANN expects logical indices `0..3`, not physical IDs `2..5`.
    - **DP rank drift after Pod rebuild ([Ascend/MindIE-Motor#898](https://gitcode.com/Ascend/MindIE-Motor/issues/898))**: If DP group initialization hangs after a Pod restart, verify `Endpoint.id` / `--data-parallel-rank` starts from `0` with no orphaned stale endpoints.
    - **Instance health vs. backend errors**: Check whether `FaultManager` / `ScaleP2D` evicted an instance because of `Coordinator native metrics request failed` or NPU health alarms rather than a KV pool transport bug.

---

## 4. Performance Degradation and Bottleneck Localization

### 4.1 Performance Triage Decision Tree

```mermaid
flowchart LR
    P["Performance<br/>Regression"] --> M1{"Degraded KPI?"}

    M1 -->|"TTFT spikes<br/>(L1 hit OK)"| P1["Check L1 Load Latency & Lookup"]
    P1 --> P1a["1. [Metric] vllm:ascend_store_load_get_duration_seconds<br/>2. [Metric] Master ExistKey batch latency<br/>(https://gitcode.com/Ascend/memcache/issues/424)<br/>3. [Tool] mfcli benchmark / msprof (H2D / Fabric BW)"]

    M1 -->|"TTFT spikes<br/>(L1 hit dropped)"| P2["Check Eviction & Hashing"]
    P2 --> P2a["1. [Metric] memcache_evict_operations_total / Mooncake Eviction<br/>2. [Config] PYTHONHASHSEED=0 / KV Conductor routing<br/>3. [Issue] SSD warm-up stalls<br/>(https://gitcode.com/Ascend/memcache/issues/401)"]

    M1 -->|"TPOT spikes<br/>(concurrency)"| P3["Check HBM Preemption & D2H"]
    P3 --> P3a["1. [Log] NPU KV cache usage >= 99% (preemption)<br/>2. [Metric] vllm:ascend_store_delayed_release_blocks growing<br/>3. [Log] ptracer URMA batch copy waits (NUMA / UB QoS)<br/>(https://gitcode.com/Ascend/memfabric_hybrid/issues/703)"]

    M1 -->|"Low fabric<br/>bandwidth"| P4["Isolate Fabric vs Small-IO vs OS"]
    P4 --> P4a["1. [Tool] urma_perftest / mfcli benchmark<br/>2. [Log] plog avg size / msprof aclrtMallocWithCfg<br/>(https://gitcode.com/cann/hixl/issues/1089)<br/>3. [Config] RoCE PFC/DSCP (hccn_tool) & A5 hugepages (mfcli mem scan)"]
```

### 4.2 Metrics & Profiling Toolchain

1. **vLLM-Ascend Connector Prometheus Metrics (`GET /metrics`)**:
    - `vllm:external_prefix_cache_hits_total` / `vllm:external_prefix_cache_queries_total`: True L1 pool hit ratio.
    - `vllm:ascend_store_load_get_duration_seconds`: Per-worker non-layerwise `Backend.get` latency histogram (buckets `1 ms` to `4 s`). High P95 here with normal store metrics isolates the bottleneck to **H2D / fabric transfer**.
    - `vllm:ascend_store_delayed_release_requests` & `vllm:ascend_store_delayed_release_blocks`: If these gauges climb monotonically, asynchronous KV saves (`put`) are backlogged and pinning HBM blocks, directly triggering vLLM preemption and TPOT spikes.
2. **Backend Control-Plane Metrics**:
    - **MemCache (`http://<meta_ip>:<metrics_port>/metrics`)**: Track `memcache_allocated_bytes{medium="dram"}` vs. `memcache_total_capacity_bytes`, `memcache_segment_fragmentation_bytes`, `memcache_alloc_failures_total`, `memcache_evict_operations_total`, `memcache_evict_running`, `memcache_get_hits_dram_total` vs. `memcache_get_hits_ssd_total`.
    - **Mooncake (`http://<master_ip>:9003/metrics/summary`)**: Track `Mem Storage` utilization, `Eviction: Success/Attempts`, `AllocFail`, `PartialAlloc`, `Batch Requests` (`PutStart`, `Get`, `ExistKey`), and `Promotion` (`in_flight`, `failed`, `expired`, `rejected`).
3. **Fabric & Kernel Profiling (`msprof`, `mfcli benchmark`, `HIXL` EVENT stats, `ptracer`)**:
    - **CANN `msprof`** (especially required for `HIXL_CS` / A5 UB where 80 s ADXL EVENT logs are not emitted):

      ```bash
      msprof --output=/home/kvpool_prof --application="python3 <your_probe_or_script>"
      ```

      Inspect `mindstudio_profiler_output/op_statistic_*.csv`, `api_statistic_*.csv`, and `task_time_*.csv`. Example real capture on Ascend 950DT (CANN 9.3.0, Mooncake Store H2D/D2H):

      ```text
      # op_statistic.csv:
      Device_id,OP Type,Core Type,Count,Total Time(us),Min Time(us),Avg Time(us),Max Time(us),Ratio(%)
      6,RunAicpuThreadInit,AI_CPU,128,97044.332,432.598,758.159,37353.758,73.427
      6,HixlSyncTransferContext,AI_CPU,2,1444.153,96.28,722.077,1347.873,1.093

      # api_statistic.csv (key transfer / sync / allocator calls):
      host,acl,aclrtSynchronizeStreamWithTimeout,144093.78,258,558.503,106.94,37395.71
      host,acl,aclrtMallocWithCfg,2207.02,640,3.448,2.15,16.14
      host,acl,aclrtMemcpy,17397.92,1031,16.875,10.34,74.81
      ```

      High `aclrtMallocWithCfg` counts per IO point to descriptor allocation overhead ([cann/hixl#1089](https://gitcode.com/cann/hixl/issues/1089)); dominant `aclrtSynchronizeStreamWithTimeout` / `NOTIFY_WAIT` time points to fabric congestion or remote stall.

    - **MemFabric `mfcli benchmark` & `ptracer`**:
      Isolate raw fabric throughput outside vLLM:

      ```bash
      # Note: mfcli benchmark allocates 4 GiB DRAM via hugepage mmap per rank; ensure HugePages are
      # configured before running, and clear residual hugepages before launching production vllm serve.
      mfcli benchmark write --protocol device_urma --ip tcp://<host_ip>:39500 \
        --copysize 2097152 --batchsize 4 --copy-count 200 --world-size 2 --local-rank-size 2
      ```

      For live MemFabric latency breakdowns (submit vs. wait-completion), inspect `ptracer` telemetry under `/var/log/memfabric_hybrid/`.

    - **HIXL `ADXL` 80-second EVENT stats (A2 / A3)**:
      Grep `plog` for `Direct transfer statistic info` and check `avg size` and `bandwidth`: small `avg size` (< 64 KB) indicates uncoalesced block transfers; large gap between `transfer` time and `real copy` time on `FabricMem` indicates queuing or host scheduling overhead.

### 4.3 Top Production Performance Pitfalls & Fixes

| Bottleneck | Signature | Root Cause | Mitigation |
| :--- | :--- | :--- | :--- |
| **Multi-to-one RoCE incast + PFC/DSCP mismatch** | Transfer latency jumps from ~30 ms to >10 s under multi-P → 1-D or pool-read fan-in | Missing or asymmetric PFC / DSCP-to-TC / ECN mapping on NPU or ToR switch causes packet drops and RoCE retransmission timeouts | Align `hccn_tool -i <id> -pfc -g` and `-dscp_to_tc -g` across all NPU ports and switch queues (documented HIXL case: 10 s → 30 ms). |
| **URMA / UBoE default QoS 0 tail latency** | `ptracer` shows occasional multi-second `URMA batch copy` waits, triggering MMC lease expiry ([Ascend/memfabric_hybrid#703](https://gitcode.com/Ascend/memfabric_hybrid/issues/703)) | Default QoS `0` receives low fabric scheduling priority under concurrent collective/PD traffic | Raise `qos_priority` (`[0, 4]`, higher = higher priority) in `kv_connector_extra_config` (injects `MF_DEVICE_UB_QOS` for MemCache and `store.comm_resource_config.qos` for Mooncake). |
| **Small-IO fixed latency & ACL allocator contention** | 32 KB multi-instance IO throughput fails to scale linearly ([cann/hixl#1089](https://gitcode.com/cann/hixl/issues/1089)) | Per-IO `AllocateDeviceDescBuf` contends on the ACL allocator lock | Coalesce contiguous blocks into larger batch transfers (`layerwise_max_transfer_blocks`, aligned KV layouts) and avoid oversubscribing HIXL instances per process. |
| **Metadata `batch_is_exist` jitter blocking scheduler** | `ExistKey` lookup spikes to tens of seconds, exploding TTFT ([Ascend/memcache#424](https://gitcode.com/Ascend/memcache/issues/424)) | MetaService lock contention during eviction/cleanup or oversized unbatched lookup RPCs | Upgrade MemCache (includes lock-scope fixes `#390`, `#424`), tune `evict_threshold_high`/`low` headroom, and monitor `vllm:ascend_store_load_get_duration_seconds`. |
| **Eviction thrashing before SSD flush** | High `Eviction: Attempts` + rising `AllocFail` while SSD stays underutilized | `eviction_high_watermark_ratio` too high (e.g., 0.95) or `eviction_ratio` too small to absorb one `BatchPut` burst | Lower `--eviction_high_watermark_ratio` (0.75–0.85) and raise `--eviction_ratio` so free headroom exceeds peak single-batch write size. |
| **A5 residual hugepages & NUMA imbalance** | Slow DRAM allocation or H2D throughput collapse on specific ranks | Residual 1 GB / 2 MB hugepages left from earlier benchmarks, or uneven free contiguous memory across NUMA nodes (`mfcli mem scan` showing 0 GB on one NUMA node) | Clear residual hugepages before launching vLLM on Ascend 950; verify per-NUMA free memory with `mfcli mem scan` and enable NUMA-aligned CPU binding (`--pid=host` in Docker so `uvb_poll_window_thread` is visible). |
| **Layerwise prefetch / transfer tuning** | Compute stalls waiting for next layer's KV load | `layerwise_prefetch_layers` too low to hide H2D latency or `layerwise_max_transfer_blocks` flooding the bus | Tune `layerwise_prefetch_layers` and `layerwise_max_transfer_blocks` in `kv_connector_extra_config`; see [Mooncake Layerwise Adaptation](mooncake_layerwise_adaptation_and_optimization.md). |

---

## 5. High-Frequency Community Issue FAQ

The entries below aggregate recurring production issues across `vllm-ascend`, `Ascend/memcache`, `Ascend/memfabric_hybrid`, `kvcache-ai/Mooncake`, `cann/hixl`, and `Ascend/MindIE-Motor`.

### 5.1 Startup, Configuration & Deployment

Status legend: ✅ Resolved · 🟡 Partially resolved or mitigation only · ❌ Unresolved. Status was last verified against the linked issues on 2026-12-02.

#### Q1: `MemCache (hybm) store initialization failed with return code -1` ("driver does not support mf")

- **Status**: 🟡 Partially resolved — [vllm-ascend#20929](https://github.com/vllm-project/vllm-ascend/issues/20929) was closed by [vllm-ascend#21700](https://github.com/vllm-project/vllm-ascend/pull/21700) (merged 2026-11-26, on `main` and `releases/v0.34.0`): the bare `assert res == 0` is replaced by a `RuntimeError` that reports the return code, the detected `Innerversion`, and the mount hint. The fail-fast precheck before weight loading proposed in the same issue is not implemented, so the failure is still detected only after the weights load.
- **Exact symptom**: Startup fails inside `MemcacheBackend._setup_store()` with `detected Innerversion: <unknown>` (`AssertionError` on versions before the fix) ([vllm-ascend#20929](https://github.com/vllm-project/vllm-ascend/issues/20929)).
- **Root cause**: Container mounted only `/usr/local/Ascend/driver/lib64`, omitting `/usr/local/Ascend/driver/version.info` required by MemFabric's driver whitelist precheck.
- **Resolution**: Mount `-v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro` and verify `version.info` contains a supported HDK `Innerversion`.

#### Q2: MemCache worker connects to `127.0.0.1:6000` despite configuring a custom port

- **Status**: ❌ Unresolved — [Ascend/memcache#381](https://gitcode.com/Ascend/memcache/issues/381) is still open: MemCache neither rejects nor warns about Meta-only keys in `mmc-local.conf`. Use the workaround below.
- **Exact symptom**: `Trying to connect to 127.0.0.1:6000 errno:111` even though `MetaService` is listening on another port ([Ascend/memcache#381](https://gitcode.com/Ascend/memcache/issues/381)).
- **Root cause**: `mmc-local.conf` accidentally used `ock.mmc.meta_service.config_store_url` instead of `ock.mmc.local_service.config_store_url`. MemCache loads the meta key without warning and falls back to default port `6000`.
- **Resolution**: Replace with `ock.mmc.local_service.config_store_url = tcp://<meta_ip>:<port>`.

#### Q3: `Invalid key <ock.mmc.log_path>` or `Disk path not exist` in `mmc-local.conf`

- **Status**: 🟡 Partially resolved — `Disk path not exist`: ✅ Resolved, [Ascend/memcache#369](https://gitcode.com/Ascend/memcache/issues/369) was transferred to [openeuler/ubs-io#83](https://gitcode.com/openeuler/ubs-io/issues/83) (closed 2026-10-09; fix merged by [PR #316](https://gitcode.com/openeuler/ubs-io/pull/316) on develop and [PR #317](https://gitcode.com/openeuler/ubs-io/pull/317) on release/1.2), where an omitted `ubsio.disk.path` now defaults to empty and selects diskless mode. `Invalid key <ock.mmc.log_path>`: no upstream issue was found; it is the misconfiguration described below, and the valid keys are those in the `mmc.conf` shipped with your version ([Ascend/memcache `config/mmc.conf`](https://gitcode.com/Ascend/memcache/blob/master/config/mmc.conf)).
- **Exact symptom**: `LoadAndValidateConfig Failed to setup config` (`rc=-1`) ([Ascend/memcache#369](https://gitcode.com/Ascend/memcache/issues/369), `Disk path not exist` only).
- **Root cause**: `ock.mmc.log_path` is only valid in `mmc-meta.conf`, not `mmc-local.conf`. When enabling L3 SSD (`storage.enabled = true`), omitting or misconfiguring the backing filesystem path also fails config validation.
- **Resolution**: Remove `ock.mmc.log_path` from `mmc-local.conf`; verify exact SSD keys against `memcache_hybrid/config/mmc-local.conf` shipped with your installed version.

#### Q4: Duplicate `.so` or `unpack response body failed, result: -1` after upgrading MemFabric / MemCache

- **Status**: ✅ Resolved — [vllm-ascend#20066](https://github.com/vllm-project/vllm-ascend/issues/20066) (closed 2026-10-30): fixed in MemFabric `1.3.0 / 20261024.1` by [Ascend/memfabric_hybrid PR #1197](https://gitcode.com/Ascend/memfabric_hybrid/pull/1197); use an image that bundles this build (for example `quay.io/ascend/vllm-ascend:nightly-main-a3-openeuler`).
- **Exact symptom**: Process aborts during import/init or fails RPC unpacking ([vllm-ascend#20066](https://github.com/vllm-project/vllm-ascend/issues/20066)).
- **Root cause**: `LD_LIBRARY_PATH` contains libraries from two different Python environments or conflicting `memfabric_hybrid 1.2.0` shared libraries.
- **Resolution**: Audit `echo $LD_LIBRARY_PATH | tr ':' '\n'` and keep only the active Python environment's `memcache_hybrid/lib` and `memfabric_hybrid/lib`.

#### Q5: Standalone MemCache `LocalService` started before vLLM hangs device stream on A3

- **Status**: ❌ Unresolved — [Ascend/memcache#412](https://gitcode.com/Ascend/memcache/issues/412) is still open; maintainers could not reproduce it on HDK 26.1.0 / CANN 9.1.0 / MemFabric 1.2.0 (2026-11-20). Workaround: let standalone `LocalService` finish initializing before launching vLLM, and try the `v0.30.0` GA image.
- **Exact symptom**: Engine device stream hangs during startup in disaggregated standalone deployment on A3 ([Ascend/memcache#412](https://gitcode.com/Ascend/memcache/issues/412)).
- **Root cause**: Startup ordering and device context conflict when standalone `LocalService` claims NPU/HCCS resources before vLLM workers initialize.
- **Resolution**: Follow the documented startup order (start `MetaService`, then vLLM/LocalService in the validated sequence, or use in-process mode where supported).

#### Q6: etcd HA mode fails on client-only (`init_bm=False`) PD/DP scheduler processes

- **Status**: ✅ Resolved — [Ascend/memcache#365](https://gitcode.com/Ascend/memcache/issues/365) (closed 2026-09-30, label `resolved`): upgrade `memcache_hybrid` to a release that contains the `#365` fix.
- **Exact symptom**: `MetaNetClient connect <ip>, port <port> failed` on EngineCore scheduler when `MetaService` runs in etcd HA mode ([Ascend/memcache#365](https://gitcode.com/Ascend/memcache/issues/365)).
- **Root cause**: Older `MmcClientDefault` (`init_bm=False`) bypassed etcd leader discovery and connected to the static `meta_service_url`.
- **Resolution**: Upgrade `memcache_hybrid` to a release containing `#365` and verify `MF_CONFIG_STORE_PORT_START` / `MF_CONFIG_STORE_PORT_END`.

### 5.2 Memory, Hugepages & Alignment

Status legend as in 5.1. Status was last verified against the linked issues on 2026-12-02.

#### Q7: `207001` / `EL0018` host OOM even though `free -h` shows hundreds of GB available

- **Status**: 🟡 Mitigation only — the failure mode is documented in [Public FAQ #26](../../faqs.md#faq-host-pinned-memory-207001) (added by [vllm-ascend#23143](https://github.com/vllm-project/vllm-ascend/pull/23143)); no upstream fix issue exists because the cause is host memory fragmentation, not a software defect. [cann/hixl#1024](https://gitcode.com/cann/hixl/issues/1024) (closed 2026-11-14) is related but has a different signature.
- **Exact symptom**: `aclrtMallocHostWithCfg, error code is 207001` or `ascend_allocator.cpp:589 Failed to allocate memory: 207001` (`rc=-600`) ([Public FAQ #26](../../faqs.md#faq-host-pinned-memory-207001)). The related [cann/hixl#1024](https://gitcode.com/cann/hixl/issues/1024) instead fails with `RegisterMem: ErrorNo: 503900` on a 70 GB host segment.
- **Root cause**: Ascend pinned host memory requires contiguous 2 MB buddy blocks (or configured `global_segment_size` exceeds contiguous capacity).
- **Resolution**: Check `/proc/buddyinfo` 2 MB count; run `echo 3 > /proc/sys/vm/drop_caches && echo 1 > /proc/sys/vm/compact_memory` before starting vLLM; verify `global_segment_size` per rank × local ranks fits available RAM.

#### Q8: `adxl MallocMem` / `aclrtMapMem` `Invalid_Argument` or `FileStorage init` segfault on A3 FabricMem

- **Status**: 🟡 Partially resolved — `MallocMem` `Invalid_Argument(EL0003)` with `userDevId is invalid`: ✅ Resolved, [cann/hixl#991](https://gitcode.com/cann/hixl/issues/991) (closed 2026-11-09) was fixed on 2026-10-08 by HIXL [PR !1359](https://gitcode.com/cann/hixl/pull/1359) (master) and [PR !1360](https://gitcode.com/cann/hixl/pull/1360) (9.2.0). `aclrtMapMem` `Invalid_Argument` / `FileStorage init` segfault from the unaligned 1.25 GB buffer: no upstream issue was found; the alignment requirement is documented by [vllm-ascend#10953](https://github.com/vllm-project/vllm-ascend/pull/10953).
- **Exact symptom**: Startup crashes when `ASCEND_ENABLE_USE_FABRIC_MEM=1` and `enable_ssd_offload=true` (`MallocMem` case: [cann/hixl#991](https://gitcode.com/cann/hixl/issues/991)).
- **Root cause**: FabricMem requires every allocation to be an integer multiple of **1 GB**, while Mooncake's default `MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES` (1.25 GB) is not 1 GB-aligned.
- **Resolution**: Set `MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES` to an integer multiple of `1073741824` (for example `2147483648` = 2 GB). Also check [KV Cache Pool FAQ Issue 8](kv_cache_pool_ascend_store.md#issue-8-lazy-init-for-kv-pool-with-fabric-memory-and-specific-models) for HDK < 26.1 lazy-init behavior.

#### Q9: `BUFFER_OVERFLOW (-10)` during Mooncake SSD offload reads

- **Status**: ❌ Unresolved — [Mooncake#4758](https://github.com/kvcache-ai/Mooncake/issues/4758) is still open and its fix [Mooncake#4795](https://github.com/kvcache-ai/Mooncake/pull/4795) (bounded wait on the staging arena) is still under review. Workaround confirmed in the issue: `MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES=17179869184` (16 GiB) made all four concurrent SSD reads succeed.
- **Exact symptom**: `FileStorage::AllocateBatch` fails with `error_code=-10` ([Mooncake#4758](https://github.com/kvcache-ai/Mooncake/issues/4758)).
- **Root cause**: The per-rank SSD staging buffer (`MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES`) is independent of `global_segment_size` and too small for concurrent batch reads.
- **Resolution**: Increase `MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES` (keeping 1 GB alignment if FabricMem is active).

#### Q10: `HalMemImport 65534` on PCIe standard cards using `host_rdma`

- **Status**: ✅ Resolved — [Ascend/memfabric_hybrid#654](https://gitcode.com/Ascend/memfabric_hybrid/issues/654) and [#656](https://gitcode.com/Ascend/memfabric_hybrid/issues/656) (closed 2026-11-13 and 2026-11-05, label `resolved`): the fix was merged to master on 2026-11-05 by [PR !1589](https://gitcode.com/Ascend/memfabric_hybrid/pull/1589). Upgrade `memfabric_hybrid` to a build that contains it.
- **Exact symptom**: `smem_bm_create2` fails with `HalMemImport 65534` when creating a hybrid pool on standard PCIe cards ([Ascend/memfabric_hybrid#654](https://gitcode.com/Ascend/memfabric_hybrid/issues/654), [#656](https://gitcode.com/Ascend/memfabric_hybrid/issues/656)).
- **Root cause**: `host_rdma` was mistakenly treated as VMM/FABRIC-capable for DRAM segment import.
- **Resolution**: Upgrade `memfabric_hybrid` to a release containing the `#654`/`#656` fix.

#### Q11: DeepSeek-V4 startup OOM or MemCache 4× over-allocation with layerwise `PP=1`

- **Status**: 🟡 Partially resolved — DeepSeek-V4 startup OOM: [vllm-ascend#9975](https://github.com/vllm-project/vllm-ascend/issues/9975) (known-issues tracker, closed 2026-12-01) records `--no-disable-hybrid-kv-cache-manager` as a required flag, so this is a configuration requirement rather than a pending fix. Layerwise 4× over-allocation: the fix [vllm-ascend#20856](https://github.com/vllm-project/vllm-ascend/pull/20856) merged to `main` on 2026-11-24 (also on `releases/v0.34.0`), but [vllm-ascend#21598](https://github.com/vllm-project/vllm-ascend/issues/21598) is still open.
- **Exact symptom**: Immediate NPU HBM OOM at startup on DeepSeek-V4 ([vllm-ascend#9975](https://github.com/vllm-project/vllm-ascend/issues/9975)) or unexpectedly high pool consumption with layerwise `PP=1` ([vllm-ascend#21598](https://github.com/vllm-project/vllm-ascend/issues/21598)).
- **Resolution**: Always pass `--no-disable-hybrid-kv-cache-manager` for DeepSeek-V4; for layerwise over-allocation, upgrade `vllm-ascend` to a build containing the `#20856` fix.

### 5.3 Interconnect, HIXL & Transfer Failures

Status legend as in 5.1. Status was last verified against the linked issues on 2026-12-02.

#### Q12: A5 standalone 8-card server hits `HixlCSClientConnect failed, timeout:33064 ms` on cross-card PD / TransferEngine

- **Status**: ❌ Unresolved — [cann/hixl#1059](https://gitcode.com/cann/hixl/issues/1059) is still open: maintainers state that the 650 model does not yet support automatic UBC endpoint generation (under development) and recommend a manual `LocalCommRes` ([A5 LocalCommRes configuration guide](https://gitcode.com/cann/hixl/wiki/A5%20LocalCommRes%E9%85%8D%E7%BD%AE%E6%8C%87%E5%8D%97.md)). [cann/hixl#1023](https://gitcode.com/cann/hixl/issues/1023) was closed on 2026-11-25 under the `wait-feedback` process and is explicitly not confirmed fixed.
- **Exact symptom**: `[Channel] Create failed, local=[protocol=ub_ctp, addr=EID[00000000003f0300:...]], remote=[...]` followed by 33 s timeout ([cann/hixl#1059](https://gitcode.com/cann/hixl/issues/1059), [#1023](https://gitcode.com/cann/hixl/issues/1023)).
- **Root cause**: Without an external scale-out switch, HIXL auto-generates a scale-out endpoint (`plane_pg_0`, `003f:0300` EID) that has no remote peer on a standalone machine, causing HCCP `errNo=114 (EALREADY)` connect retry loops.
- **Resolution**: No fix has been released for `#1059`. Supply an explicit `LocalCommRes` excluding non-existent scale-out planes when running standalone single-node cross-card tests. Do **not** blindly force `protocol_desc=["ub_rtp:device"]` on `InterconType=2` boards (which fails immediately with `ErrorNo: 503900`).

#### Q13: `HIXL` returns `ErrorNo: 103900 Failed to validate peer identity` on multi-NIC hosts

- **Status**: ❌ Unresolved — [cann/hixl#1034](https://gitcode.com/cann/hixl/issues/1034) was closed on 2026-11-30 for lack of feedback, not fixed. Maintainer analysis (2026-11-16): HIXL 9.2.0 checks that the self-reported engine IP matches the TCP source IP, the connect socket is not bound to a local source IP, and 9.2.x has no relaxation for asymmetric multi-NIC hosts yet; no fix version has been announced.
- **Exact symptom**: Cross-node HIXL connection fails peer validation when hosts have multiple NICs ([cann/hixl#1034](https://gitcode.com/cann/hixl/issues/1034)).
- **Root cause**: Control-plane `HCCL_IF_IP` / `local_hostname` resolved to a different interface than the peer's advertised NIC.
- **Resolution**: Pin `VLLM_HOST_IP`, `HCCL_IF_IP`, `GLOO_SOCKET_IFNAME`, `TP_SOCKET_IFNAME`, `HCCL_SOCKET_IFNAME`, and `mooncake.json` `local_hostname` to the exact same routable high-speed NIC across all nodes. If the NICs cannot be unified, add a host route so traffic to the peer leaves through the advertised NIC: `ip route add <peer_ip>/32 dev <nic> src <advertised_ip>`.

#### Q14: `NO_AVAILABLE_HANDLE (-200)` on Mooncake `put` or `MMC_ERROR (-1)` / `-3016` on concurrent MemCache `BatchPut`

- **Status**: ✅ Resolved — [Ascend/memcache#413](https://gitcode.com/Ascend/memcache/issues/413) (closed 2026-11-24, label `resolved`): the fix was merged by [PR #719](https://gitcode.com/Ascend/memcache/pull/719) (master, 2026-11-24) and [PR #718](https://gitcode.com/Ascend/memcache/pull/718) (release/1.3, 2026-11-09).
- **Exact symptom**: Mooncake logs `Failed to start put operation for key=... due to insufficient space` (`rc=-200`); MemCache logs `Alloc blob failed ... error code=-1` under multi-threaded `BatchPut` ([Ascend/memcache#413](https://gitcode.com/Ascend/memcache/issues/413)).
- **Root cause**: Available pool space after eviction cannot satisfy an in-flight batch write; in MemCache prior to `#413`, watermark check and allocation were non-atomic across threads.
- **Resolution**: Lower eviction high watermark, increase eviction ratio or total DRAM segments, and upgrade MemCache for atomic retry-on-evict (`#413`).

#### Q15: `LEASE_EXPIRED (-707)` / `MMC_LEASE_EXPIRED (-3106)` during heavy load

- **Status**: ✅ Resolved (documentation) — [Ascend/memfabric_hybrid#703](https://gitcode.com/Ascend/memfabric_hybrid/issues/703) (closed 2026-11-20, label `resolved`) added the FAQ entry that ties MMC lease expiry to URMA batch copy long tail under the default QoS 0 and records the mitigation (`MF_DEVICE_UB_QOS=4`); no code change was made.
- **Exact symptom**: `get` fails with `lease_expired_before_data_transfer_completed` or `-3106` ([Ascend/memfabric_hybrid#703](https://gitcode.com/Ascend/memfabric_hybrid/issues/703)).
- **Root cause**: Data transfer stalled longer than the object lease TTL (commonly due to RoCE incast or URMA QoS 0 long-tail waits, [Ascend/memfabric_hybrid#703](https://gitcode.com/Ascend/memfabric_hybrid/issues/703)).
- **Resolution**: Increase `mooncake_master --default_kv_lease_ttl` (keep `> max(ASCEND_CONNECT_TIMEOUT, ASCEND_TRANSFER_TIMEOUT)`) or `ock.mmc.meta.lease_ttl_ms`, raise `qos_priority`, and inspect fabric congestion.

#### Q16: `BatchCopyWritePath ret:-3102 (MMC_UNMATCHED_KEY)` or `gva 0` in MemCache layerwise + SSD

- **Status**: 🟡 Partially resolved — `gva 0`: ✅ Resolved, [Ascend/memcache#377](https://gitcode.com/Ascend/memcache/issues/377) (closed 2026-10-13, label `resolved`). `-3102 (MMC_UNMATCHED_KEY)`: ❌ Unresolved, [Ascend/memcache#386](https://gitcode.com/Ascend/memcache/issues/386) is still open; maintainers treat a read or write with an expired local GVA lease as an expected failure and recommend a longer lease (2026-11-12). [Ascend/memcache#391](https://gitcode.com/Ascend/memcache/issues/391) (GVA tracker cleanup after `batch_remove_lease`) was closed on 2026-11-12.
- **Exact symptom**: Layerwise save intermittently fails with `-3102` ([Ascend/memcache#386](https://gitcode.com/Ascend/memcache/issues/386)) or `gva 0` after DRAM eviction when data remains only on SSD ([Ascend/memcache#377](https://gitcode.com/Ascend/memcache/issues/377)).
- **Resolution**: Upgrade `memcache_hybrid` past `#377` / `#391`. For `-3102` there is no fix yet: raise the lease TTL (`ock.mmc.meta.lease_ttl_ms`) so local GVAs stay valid.

#### Q17: `is_exist` miss spams `ERROR [MMC mmc_msg_packer.h:169 Deserialize] container size: 0 exceeds limit: 1048576`

- **Status**: ✅ Resolved — [Ascend/memcache#414](https://gitcode.com/Ascend/memcache/issues/414) (closed 2026-11-16, label `resolved`); upgrade `memcache_hybrid` past `#414`.
- **Exact symptom**: Every cache miss prints an `ERROR` line in MemCache 1.3.0 logs ([Ascend/memcache#414](https://gitcode.com/Ascend/memcache/issues/414)).
- **Root cause**: Known logging bug when deserializing an empty response payload on a miss; functionally harmless (`is_exist` still returns `0`).
- **Resolution**: Do not misdiagnose as RPC corruption during incident triage; upgrade `memcache_hybrid` past `#414` to silence the false alarm.

#### Q18: `Can't find remoteBuffer by key` / `TRANSFER_FAIL (-800)` in Mooncake Store

- **Status**: ✅ Resolved — `Can't find remoteBuffer by key`: the fix [Mooncake#4363](https://github.com/kvcache-ai/Mooncake/pull/4363) merged on 2026-10-12; [Mooncake#4872](https://github.com/kvcache-ai/Mooncake/issues/4872) (closed 2026-11-02) records it as a CANN 9.2.0 known issue and recommends a `vllm-ascend` nightly image built on or after 2026-10-22, while [Mooncake#4892](https://github.com/kvcache-ai/Mooncake/issues/4892) (still open) asks for a Mooncake release that includes `#4363`. `TRANSFER_FAIL (-800)` on DCP>1: [vllm-ascend#22653](https://github.com/vllm-project/vllm-ascend/issues/22653) (closed 2026-11-24) — upgrade to `mooncake-transfer-engine-npu=0.3.14`.
- **Exact symptom**: `get` fails with `-800` and remote buffer lookup error ([Mooncake#4363](https://github.com/kvcache-ai/Mooncake/pull/4363), [#4872](https://github.com/kvcache-ai/Mooncake/issues/4872), [vllm-ascend#22653](https://github.com/vllm-project/vllm-ascend/issues/22653)).
- **Root cause**: Peer restarted or evicted/unregistered its segment while stale metadata remained cached, or a worker failed to register all KV cache tensors before serving.
- **Resolution**: Verify `Registered Mooncake KV caches` count matches all layers/groups at startup; restart `mooncake_master` cleanly if segments are orphaned, or upgrade Mooncake for automatic stale-segment invalidation.

#### Q19: `NOTIFY_WAIT` hang (`103901` / `507046` / `107020`) under long-context concurrency

- **Status**: ❌ Unresolved — [cann/hixl#1111](https://gitcode.com/cann/hixl/issues/1111) is still open and, per the reporter, reproduces on both the ADXL and `HIXL_CS` paths (2026-11-28); [Ascend/memfabric_hybrid#741](https://gitcode.com/Ascend/memfabric_hybrid/issues/741) is still open with no analysis yet. [cann/hixl#1037](https://gitcode.com/cann/hixl/issues/1037) (closed 2026-11-22) clarifies that same-card dual-die RoCE reachability is a network configuration matter outside HIXL, with a workaround of Mooncake 0.3.14 plus `ASCEND_USE_SHMEM=1` for intra-node transfer.
- **Exact symptom**: Transfers hang until `ASCEND_TRANSFER_TIMEOUT` then fail with `103901` on A2 PD + MemCache ([cann/hixl#1111](https://gitcode.com/cann/hixl/issues/1111)) or `107020` on A5 `device_urma` host-memory copy ([Ascend/memfabric_hybrid#741](https://gitcode.com/Ascend/memfabric_hybrid/issues/741)).
- **Resolution**: Verify `msnpureport -f` (`device_fw.log`), check RoCE PFC/DSCP and A3 same-card dual-die RoCE reachability ([cann/hixl#1037](https://gitcode.com/cann/hixl/issues/1037)), align `MC_TRANSFER_TIMEOUT > 2 * ASCEND_TRANSFER_TIMEOUT`, and upgrade to the latest CANN / MemFabric patch release.

#### Q20: `RuntimeError: EC Mooncake control channel failed to bind` (EPD + PCP) or `kv_port` collision

- **Status**: ❌ Unresolved — [Ascend/MindIE-Motor#939](https://gitcode.com/Ascend/MindIE-Motor/issues/939) is still open and has only been acknowledged (2026-11-24); there is no analysis or fix yet. Use the port separation below.
- **Exact symptom**: Prefill fails to bind ZMQ / Mooncake control channel when PCP or multiple instances share a host ([Ascend/MindIE-Motor#939](https://gitcode.com/Ascend/MindIE-Motor/issues/939)).
- **Root cause**: Multiple workers or P/D instances mapped to overlapping `kv_port` / `lookup_rpc_port` / ADXL listen port ranges.
- **Resolution**: Verify occupied ports with `ss -tulpn`, separate `kv_port` bases by at least `dp_size × tp_size × pcp_size + 100`, and stay clear of `[20000, 20000 + N * 1000)`.

---

## 6. Unified Error Code and Diagnostic Command Cheat Sheet

### 6.1 Route A Error Codes (`MemCache` & `MemFabric Hybrid`)

| Component | Code / Name | Meaning | Immediate Action |
| :--- | :--- | :--- | :--- |
| **MemCache (`MMC`)** | `-3000` (`MMC_INVALID_PARAM`) | Missing/invalid config (`MMC_LOCAL_CONFIG_PATH`, invalid keys) | Check `MMC_LOCAL_CONFIG_PATH` and `mmc-local.conf` syntax |
| **MemCache (`MMC`)** | `-3004` (`MMC_TIMEOUT`) | Meta RPC or transfer timed out | Check `MetaService` load, lock contention, HA port range (`MF_CONFIG_STORE_PORT_*`) |
| **MemCache (`MMC`)** | `-3007` (`MMC_OBJECT_NOT_EXISTS`) | Key not found in metadata | Normal on miss; if unexpected, check `PYTHONHASHSEED` & eviction |
| **MemCache (`MMC`)** | `-3016` (`MMC_NOT_ENOUGH_MEMORY`) | Pool out of memory after eviction | Increase `dram.size`, lower `evict_threshold_high`, upgrade past `#413` |
| **MemCache (`MMC`)** | `-3017` | Cannot connect to `MetaService` | Check `ock.mmc.meta_service_url`, `MetaService` liveness, firewall |
| **MemCache (`MMC`)** | `-3102` (`MMC_UNMATCHED_KEY`) | Layerwise batch key/GVA mismatch | Upgrade MemCache (`#386`), verify no concurrent key eviction |
| **MemCache (`MMC`)** | `-3106` (`MMC_LEASE_EXPIRED`) | Object lease expired before copy finished | Increase lease TTL & `qos_priority`; check `ptracer` for copy tail |
| **MemCache (`MMC`)** | `-3110` (`MMC_TARGET_DRAINING`) | Target rank is draining/shutting down | Expected during graceful scale-in/migration; retry on healthy rank |
| **MemFabric (`SMEM`/`HYBM`)** | `-2000..-2008` (`SMEM_*`) | ConfigStore / group join / rank errors | Check `world_size`, `MF_GROUP_JOIN_MAX_TIMEOUT`, `local_service.config_store_url` |
| **MemFabric (`HYBM`)** | `BM_TIMEOUT (-7)` / `BM_GVA_NOT_FOUND (-12)` | HYBM operation timeout / stale GVA | Check peer liveness, GVA removal race (`#406`), `max.dram.size` consistency |
| **MemFabric (`HYBM` HAL/HCOM)** | `ReserveMemorySpace ret:3` / `HalMemCreate ret:6` / `HalMemImport ret:17` / `TsdOpen ret:31` / `RaSendWrV2 ret:328100` / `0x1f466` / `HCOM res:101` | Driver/HAL VA reservation, contig alloc, HCCS import, TSD, RoCE SQ backpressure, 4K MR cap, HCOM NIC bind | Check `mfcli mem scan`, driver version, `--nic` non-wildcard IP, MR count, switch PFC |

### 6.2 Route B & CANN Error Codes (`Mooncake`, `HIXL`, `Runtime`)

| Component | Code / Name | Meaning | Immediate Action |
| :--- | :--- | :--- | :--- |
| **Mooncake Store** | `-10` (`BUFFER_OVERFLOW`) | SSD staging buffer too small (`FileStorage::AllocateBatch`) | Raise `MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES` (1 GB aligned on FabricMem) |
| **Mooncake Store** | `-101` (`SEGMENT_NOT_FOUND`) | Client segment unmounted after `client_ttl` expiry | Raise `--client_ttl=120` (with `enable_cpu_binding=true`); upgrade > `v0.3.11` |
| **Mooncake Store** | `-200` (`NO_AVAILABLE_HANDLE`) | Insufficient DRAM space for `put` or temp read buffer | Lower `--eviction_high_watermark_ratio`, increase `--eviction_ratio` or `global_segment_size` |
| **Mooncake Store** | `-600` (`ERR_MEMORY`) | Host/device segment allocation failed (often wraps `207001`) | Check `/proc/buddyinfo` 2 MB blocks and `global_segment_size` |
| **Mooncake Store** | `-704` (`OBJECT_NOT_FOUND`) | Key absent or evicted | Check `PYTHONHASHSEED`, eviction rate, `kv_load_failure_policy` |
| **Mooncake Store** | `-707` (`LEASE_EXPIRED`) | KV lease expired before transfer finished | Raise `--default_kv_lease_ttl > max(ASCEND_CONNECT_TIMEOUT, ASCEND_TRANSFER_TIMEOUT)` |
| **Mooncake Store** | `-800` (`TRANSFER_FAIL`) / `-801` (`CHECKSUM_MISMATCH`) | Transport error / data integrity mismatch (`MOONCAKE_STORE_CHECKSUM=1`) | Inspect TransferEngine + HIXL plog; check timeout budget (`MC_TRANSFER_TIMEOUT > 2 × ASCEND_TRANSFER_TIMEOUT`) |
| **Mooncake Store** | `-900` (`RPC_FAIL`) | Master RPC failure (`Client not available`) | Check `mooncake_master` health, port `50088`, unset `http_proxy` |
| **HIXL / ADXL** | `103900` (`PARAM_INVALID`) | Invalid option, unaligned buffer, or peer identity mismatch | Check 2 MB / 1 GB alignment, `LocalCommRes`, multi-NIC IP pinning (`#1034`) |
| **HIXL / ADXL** | `103901` (`TIMEOUT`) | Connect or transfer exceeded `ASCEND_*_TIMEOUT` | Check peer liveness, `plane_pg_0` (`#1059`), RoCE PFC/DSCP, timeout hierarchy |
| **HIXL / ADXL** | `103902` (`NOT_CONNECTED`) | Transfer attempted without active channel | Inspect prior `HixlCSClientConnect` failure in plog |
| **HIXL / ADXL** | `203900` (`RESOURCE_EXHAUSTED`) | Out of QP/CQ/stream/descriptor resources | Check `ibv_cmd_create_cq ret 12` (device OS mem) and process/stream limits |
| **HIXL / ADXL** | `503900` (`FAILED`) | Internal HIXL failure (`protocol_desc` conflict, connect fail) | Read exact `[FUNC:...]` line right above `503900` in CANN debug plog |
| **CANN Runtime / HCCP** | `507018` / `507046` / `107020` / `207001` (`EL0018`) / `EI0014` | AICPU kernel fail / Stream sync timeout / HYBM `NOTIFY_WAIT` / Host 2 MB OOM / Duplicate IP ranktable | `mfcli kernel info`, `msnpureport -f`, `/proc/buddyinfo`, distinct `listen_port` |

### 6.3 Essential Diagnostic CLI Reference (A2 / A3 / A5)

```bash
# --- Universal OS & NPU ---
npu-smi info                                             # NPU health, HBM usage, PIDs
cat /usr/local/Ascend/driver/version.info                # Driver Innerversion for MemFabric precheck
grep -iE 'MemAvailable|HugePages' /proc/meminfo          # RAM & hugepage state
msnpureport -f                                           # Export device firmware / SDMA / CQE logs

# --- Atlas A2 / A3 Network (hccn_tool legacy argument order) ---
for i in {0..7}; do hccn_tool -i "$i" -link -g; done
for i in {0..7}; do hccn_tool -i "$i" -ip -g; done
for i in {0..7}; do hccn_tool -i "$i" -tls -g | grep switch; done
for i in {0..7}; do hccn_tool -i "$i" -pfc -g; done
hccn_tool -i 0 -ping -g address 192.0.2.20

# --- Ascend 950DT / 950PR (A5) UB & Network (hccn_tool mode-first syntax + urma_admin) ---
urma_admin show                                          # List UB devices, EIDs, ACTIVE link state
hccn_tool -g -version -i 0                               # Driver & network firmware version
hccn_tool -g -link -i 0 -u 0 -p 0                        # Port link status (UP / DOWN)
hccn_tool -t -ping -i 0 -src_address 192.0.2.10 -dst_address 192.0.2.20

# --- MemFabric & MemCache ---
mfcli version                                            # MemFabric version & commit
mfcli kernel info                                        # Verify libcann_hybm_kernel.so installation
mfcli mem scan                                           # Per-NUMA contiguous free memory scan
mfcli logs --output-dir=/home/triage --hours=2           # One-click troubleshooting bundle
curl -sS http://127.0.0.1:29402/metrics                  # MemCache MetaService Prometheus metrics

# --- Mooncake ---
curl -sS http://127.0.0.1:9003/health                    # Master liveness probe
curl -sS http://127.0.0.1:9003/metrics/summary           # Compact master storage/eviction/RPC summary
```

---

## Related Documentation

- [KV Cache Pool (Ascend Store)](kv_cache_pool_ascend_store.md)
- [Mooncake Layerwise Adaptation and Optimization](mooncake_layerwise_adaptation_and_optimization.md)
- [PD Disaggregation (Multi-Node)](../../tutorials/features/pd_disaggregation_mooncake_multi_node.md)
- [PD Disaggregation (Single-Node)](../../tutorials/features/pd_disaggregation_mooncake_single_node.md)
- [KV Trace](kv_trace.md)
- [Service Profiling Guide](../../developer_guide/performance_and_debug/service_profiling_guide.md)
- [Using MindIE Motor](../deployment_guide/using_mindie_motor.md)
- [Public FAQ](../../faqs.md)
