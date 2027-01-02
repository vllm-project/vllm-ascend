# KV Cache Pool Troubleshooting

This guide covers fault isolation and fixes for vLLM-Ascend KV cache pooling and Prefill-Decode (PD) disaggregation. It covers two KV pool stacks, cross-node KV transfer, and optional proxy isolation:

- **Route A (`MemCache` and `MemFabric`)**: `AscendStoreConnector` (`backend="memcache"`), `memcache_hybrid` (`MetaService`, `LocalService`, `UBSIO`), and `memfabric_hybrid` (`SMEM`, `HYBM`, `HCOM`).
- **Route B (`Mooncake` and `HIXL`)**: `AscendStoreConnector` (`backend="mooncake"`), PD connectors (`MooncakeConnectorV1`, `MooncakeConnectorV2`, `MooncakeD2RHConnectorV1`, `MultiConnector`), `Mooncake Store`, `TransferEngine`, and CANN `HIXL` (`HIXL_CS` and `ADXL`).
- **Optional Routing Layer (`L0`)**: Load-balance proxy servers and external orchestrators such as [MindIE Motor](../../user_guide/deployment_guide/using_mindie_motor.md).

Use this guide with [KV Cache Pool (Ascend Store)](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md) for setup and [Public FAQ](../../faqs.md) for general issues.

!!! info "Fault layer definitions (`L0` to `L5`) vs. storage media"

    This guide uses **`L0` to `L5`** strictly for the six system layers below (not for memory tiers):

    - **`L0` (Routing and Orchestration, optional)**: Load-balance proxy or external orchestrator (for example, MindIE Motor).
    - **`L1` (Inference Engine and Connector)**: `vllm serve` and vLLM-Ascend connectors (`AscendStoreConnector`, `MooncakeConnectorV1/V2`, `MultiConnector`).
    - **`L2` (KV Pool Store and Metadata)**: `L2A` = `MemCache` (`MetaService`, `LocalService`, `UBSIO`); `L2B` = `Mooncake Store` (`mooncake_master`, HTTP metadata, `FileStorage`).
    - **`L3` (Transfer and Memory Fabric)**: `L3A` = `MemFabric Hybrid` (`SMEM`, `HYBM`, `HCOM`); `L3B` = `Mooncake TransferEngine`.
    - **`L4` (CANN Runtime and Communication)**: `HIXL` (`HIXL_CS`, `ADXL`), `HCCL`, `HCCP`, and ACL runtime.
    - **`L5` (Hardware, OS, Driver, and Network)**: NPU, host RAM, Linux kernel, Ascend driver, and RoCE, HCCS, or UB switches.

    Storage media appear by name throughout this guide: **HBM** (on-chip NPU cache), **DRAM pool** (host-memory KV pool), and **SSD** (disk offload tier).

!!! note "Hardware scope"

    This guide covers **Atlas A2 (910B RoCE)**, **Atlas A3 (910C HCCS/FabricMem)**, and **950PR/950DT Products (A5 UB, UBoE, Host RoCE)**. Hardware differences appear in each section.

---

## 1. Architecture and Fault Layers

Most KV pool and PD failures occur at one boundary across six layers (`L0` to `L5`). Identify the failing layer before changing settings or restarting services.

### 1.1 Six-Layer Component Map

```mermaid
flowchart TB
    L0["L0: Routing and Orchestration (Optional)\nLoad-Balance Proxy / MindIE Motor"]
    L1["L1: vLLM and vLLM-Ascend Connector\nAscendStoreConnector / MooncakeConnectorV1 and V2 / MultiConnector"]

    subgraph RA["Route A: MemCache and MemFabric"]
        L2A["L2A: MemCache (backend=memcache)\nMetaService / LocalService / UBSIO (SSD)"]
        L3A["L3A: MemFabric Hybrid\nSMEM (ConfigStore / etcd) + HYBM (GVA / BM) + HCOM"]
    end

    subgraph RB["Route B: Mooncake and HIXL"]
        L2B["L2B: Mooncake Store (backend=mooncake)\nmooncake_master / HTTP Metadata / FileStorage (SSD)"]
        L3B["L3B: Mooncake TransferEngine\nAscendDirectTransport / MemFabricTransport (PD P2P)"]
        L4B["L4: CANN Communication and Runtime\nHIXL (HIXL_CS / ADXL) / HCCL / HCCP / ACL Runtime"]
    end

    L5["L5: Hardware, OS, Driver, and Network\nA2 (RoCE) | A3 (HCCS / SDMA / FabricMem) | A5 (UB / UBoE / Host RoCE)\nLinux Buddy / Huge Pages / NUMA / Switch PFC and DSCP"]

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

### 1.2 Find the Failing Layer

```mermaid
flowchart LR
    S["KV Pool or PD\nFailure"] --> Q1{"Startup or\nRuntime?"}

    Q1 -->|"Startup"| S1{"Earliest Error\nin Logs?"}
    S1 -->|"Config / qos_priority /\nMMC_LOCAL_CONFIG_PATH"| F1["L1 Connector and Config\nSection 3.1"]
    S1 -->|"AccLink errno:111 /\nClient not available"| F2["L2 and L3 Control Plane\nSection 3.2"]
    S1 -->|"207001 / EL0018 / ENOMEM /\nHalMemCreate / 0x1f466"| F3["L3 and L5 Memory\nSection 3.3"]
    S1 -->|"503900 / EI0014 / HCOM 101 /\nprotocol_desc / timeout"| F4["L4 and L5 Network\nSection 3.4"]

    Q1 -->|"Runtime"| R1{"Main\nSymptom?"}
    R1 -->|"0% KV pool hit\n(no errors)"| F5["L0 Routing and L1 Hash Seed\nSections 3.5 and 3.6"]
    R1 -->|"Hang or Timeout\n(103901 / 107020 / 507046)"| F6["Earliest Error: L2 to L4 Logs\nSection 3.5"]
    R1 -->|"Wrong Output or\nAccuracy Drop"| F7["CHECKSUM=1 and range_debug\nSection 3.5"]
    R1 -->|"TTFT or TPOT\nIncrease"| F8["Metrics and Profiling\nSection 4"]
```

### 1.3 Error-to-Layer Lookup Table

Match the earliest error string in the first column. Use **Log Source** to open the right log file, then open **Case** for the full check and fix.

| Error String or Symptom | Log Source | Layer and Route | First Check | Case |
| :--- | :--- | :--- | :--- | :--- |
| `MMC_LOCAL_CONFIG_PATH is not set` (`rc=-3000`) or `Invalid key <ock.mmc.log_path>` | `vllm serve` stderr / MemCache `LocalService` log | L1 / L2A (Route A) | Run <code>env &#124; grep MMC_</code> and check `mmc-local.conf` | [Config check](#case-mmc-config) · [Q3](#case-invalid-log-path) |
| `kv_connector_extra_config.qos_priority must be an integer in [0, 7]` | `vllm serve` stderr | L1 (Both) | Check `qos_priority` in `kv_connector_extra_config` | [QoS range](#case-qos-priority) |
| `MemCache (hybm) store initialization failed ... version.info` | `vllm serve` stderr | L1 / L5 (Route A) | Check `/usr/local/Ascend/driver/version.info` in container | [Q1](#case-version-info) |
| `Trying to connect to 127.0.0.1:6000 errno:111` (Meta uses another port) | `vllm serve` stderr / MemCache `LocalService` log | L2A (Route A) | Check `config_store_url` keys in `mmc.conf` / `mmc-local.conf` | [Q2](#case-port-6000) |
| `Client not available` / `Failed to create client ... retry 1/20` | `vllm serve` stderr (Mooncake client glog) | L2B (Route B) | Run `curl -sS http://<master_ip>:<admin_port>/health` | [Master health](#case-client-not-available) |
| `Failed to allocate memory: 207001` / `EL0018` / `Cannot allocate memory` | `vllm serve` stderr + CANN `plog` | L3 / L5 (Both) | Check `/proc/buddyinfo`, `/proc/meminfo`, and `mfcli mem scan` | [Memory table](#case-memory) · [Q5](#case-207001) |
| `[HYBM] AllocDramMem alloc local host mem failed` (`MapSlice ... error:12`) on the first launch | `vllm serve` stderr (HYBM) | L3 / L5 (Route A) | Retry once; check `HugePages_Total` and P/D driver versions | [Q16](#case-allocdram-enomem) |
| `protocol_desc=... conflicts with InterconType=...` (`ErrorNo: 503900`) | CANN host `plog` | L4 (Route B) | Check `ASCEND_GLOBAL_RESOURCE_CONFIG` | [protocol_desc](#case-protocol-desc) |
| `SocketHandShakePlugin: connect() ... Connection refused [111]` | `vllm serve` stderr (Mooncake TransferEngine) | L3B (Route B) | Check peer RPC IP, port, `HCCL_IF_IP`, and firewall | [TCP refused](#case-handshake-refused) |
| `[Channel] Create failed` / `HixlCSClientConnect failed` | CANN host `plog` | L4 / L5 (Route B) | Check EID and plane in `plog`, plus `urma_admin` or `hccn_tool` | [Q8](#case-hixl-timeout) |
| `TransferEngine initialization previously failed` | `vllm serve` stderr | L1 / L3B (Route B) | Find the first init error above this line, then restart | [Init guard](#case-te-init-guard) |
| `insufficient space` (`rc=-200`) / `MMC_NOT_ENOUGH_MEMORY (-3016)` | `vllm serve` stderr / MetaService or Master log | L2 (Both) | Check Master `/metrics/summary` or MetaService `/metrics` | [Q10](#case-insufficient-space) |
| `BUFFER_OVERFLOW (-10)` during `FileStorage::AllocateBatch` | `vllm serve` stderr (Mooncake client glog) | L2B (Route B) | Check `MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES` | [Q7](#case-buffer-overflow) |
| `OffloadObjectHeartbeat failed ... SEGMENT_NOT_FOUND (-101)` | `vllm serve` stderr (Mooncake client glog) | L2B / L1 (Route B) | Check `mooncake_master --client_ttl` and `enable_cpu_binding` | [Client TTL](#case-segment-not-found) |
| `vllm:external_prefix_cache_hits_total` stays `0` while keys exist | `GET /metrics` on `vllm serve` | L0 / L1 (Both) | Check `PYTHONHASHSEED`, `lcm_block_size`, and KV events | [Zero hit check](#case-zero-hit) |
| `507018` (`HybmBatchWrite`) / `107020` (`HYBM NOTIFY_WAIT`) | CANN host `plog` + `device_fw.log` | L3A / L4 (Route A) | Run `mfcli kernel info` and `msnpureport -f` | [Stream hang](#case-stream-hang) |
| `507046` / `103901` (`HIXL` timeout / `NOTIFY_WAIT`) | CANN host `plog` + `device_fw.log` | L4 / L5 (Route B) | Check timeout settings, `msnpureport -f`, and PFC/DSCP | [Q14](#case-notify-wait) |

---

## 2. First Checks and Log Sources

Validate the container environment and run a basic KV pool hit probe before debugging concurrency or performance.

### 2.1 Pre-Deployment Environment Check

Run [kvpool_envcheck](https://github.com/vllm-project/vllm-ascend/tree/main/examples/kvpool_envcheck) inside the vLLM Ascend container before deployment. This tool checks drivers, mounts, memory, huge pages, and links offline without modifying the host.

```bash
python examples/kvpool_envcheck/kvpool_envcheck.py \
  --hardware A3 \
  --backend memcache \
  --managed-memory-mb 32768 \
  --deployment-mode single-node \
  --link-type hccs \
  --output-dir /home/envcheck_results
```

Set `--hardware` to `A2`, `A3`, or `A5` (select `A5` for 950PR/950DT Products). Set `--backend` to `memcache`, `mooncake`, or `yuanrong`. Set `--link-type` to `roce` on A2, `roce` or `hccs` on A3, or `ub` on A5.

Check the exit code and the generated files in `--output-dir`:

- Exit code `0`: All automated checks pass.
- Exit code `10`: Warnings or manual checks exist. Read `kvpool_envcheck_<run_id>.report.txt`.
- Exit code `20`: Blocking issues exist. Fix all blockers in `kvpool_envcheck_<run_id>.report.txt` (or `.result.json`) before starting `vllm serve`.
- Exit code `2`: CLI arguments or output paths are invalid.

Follow two isolation rules when a runtime failure occurs:

1. **Start from the earliest error**: Ignore the final Python traceback (`EngineCore failed to start`). Sort logs from `vllm serve`, `MetaService` or `mooncake_master`, MemFabric or Mooncake `TransferEngine`, and CANN `plog` by timestamp. Read the earliest `ERROR` line first.
2. **Separate immediate failures from timeouts**:
    - Immediate failures (`errno:111`, `rc=-3000`, `ValueError`, `ErrorNo: 503900` during init) indicate bad config, missing mounts, port conflicts, or refused TCP connections (L1 to L3).
    - Timeout failures (`ASCEND_CONNECT_TIMEOUT`, `ASCEND_TRANSFER_TIMEOUT`, `MF_GROUP_JOIN_MAX_TIMEOUT`, lease TTL) indicate data-plane link errors, packet drops, or device stream hangs (L3 to L5).

### 2.2 Verify External KV Pool Hits

Confirm that KV blocks move through the external DRAM pool instead of the local HBM cache.

1. Start `vllm serve` with `--enable-prefix-caching`, `VLLM_SERVER_DEV_MODE=1`, `PYTHONHASHSEED=0`, and the configured `AscendStoreConnector` backend (`memcache` or `mooncake`).
2. Find `lcm_block_size` in the `vllm serve` startup log. Pick a shared prompt prefix with at least `lcm_block_size` tokens.
3. Run Turn 1, clear HBM prefix cache with `/reset_prefix_cache`, run Turn 2, and read `/metrics`:

```bash
# Turn 1: Write the shared prefix to the external KV pool
curl -sS http://127.0.0.1:<port>/v1/completions -H "Content-Type: application/json" \
  -d '{"model":"<model-name>","prompt":[...prefix_tokens_ge_lcm_block_size...,9001],"max_tokens":8,"temperature":0}'

# Clear HBM prefix cache so Turn 2 reads from the external KV pool
curl -sS -X POST http://127.0.0.1:<port>/reset_prefix_cache

# Turn 2: Reuse the same prefix with a different suffix
curl -sS http://127.0.0.1:<port>/v1/completions -H "Content-Type: application/json" \
  -d '{"model":"<model-name>","prompt":[...prefix_tokens_ge_lcm_block_size...,9002],"max_tokens":8,"temperature":0}'

# Read vLLM Prometheus counters
curl -sS http://127.0.0.1:<port>/metrics | grep -E 'external_prefix_cache_hits_total|ascend_store_load_get_duration_seconds_sum|prefix_cache_hits_total'
```

**Pass criteria**: `POST /reset_prefix_cache` returns `{"success":true}`. After Turn 2, `/metrics` shows `vllm:prefix_cache_hits_total == 0` and `vllm:external_prefix_cache_hits_total > 0`.

Verify these healthy startup markers before debugging further:

=== "Route A: MemCache and MemFabric"

    1. **`MetaService` log** (`/var/log/memcache_hybrid/`): shows loaded config keys (`ock.mmc.meta_service_url`, `ock.mmc.meta_service.config_store_url`, `ock.mmc.meta_service.metrics_url`).
    2. **`vllm serve` stdout/stderr**: shows `AscendStoreConnector` creation, `lcm_block_size`, `ock.mmc.local_service.protocol`, `hybm init successfully`, device open success, and DRAM allocation success.
    3. **`GET /metrics` on `vllm serve`**: shows `vllm:external_prefix_cache_hits_total > 0` and `vllm:ascend_store_load_get_keys_total > 0` after Turn 2.

=== "Route B: Mooncake Store and HIXL"

    1. **`mooncake_master` log** (`--log_dir` / stderr): shows `Restore lifecycle -> Serving`, `action=mount_segment`, and `Master Admin Metrics` with `service_ready=true`, `Clients >= 1`, `Keys > 0`, and `AllocFail=0`.
    2. **`vllm serve` stderr** (Mooncake client glog): shows `install AscendDirectTransport`, `Success to initialize adxl engine`, and `aclrtMallocHost suc`.
    3. **CANN host `plog`** (`ASCEND_GLOBAL_LOG_LEVEL=1`): shows `[HixlEngine] initialize success` and `[HixlEngine] register mem success` for both `type:host` and `type:device`.
    4. **`GET /metrics` on `vllm serve`**: shows `vllm:external_prefix_cache_hits_total > 0` and `vllm:ascend_store_load_get_keys_total > 0` after Turn 2.

### 2.3 Logs and Diagnostic Tools

Every error belongs to a specific process and log file. Use the first table to locate logs and the second table to run diagnostic tools.

#### Component Log Sources

| Layer and Component | Producing Process | Default Log Location | Debug Switch | Key Log Prefixes |
| :--- | :--- | :--- | :--- | :--- |
| **L0: Proxy / Orchestrator (Optional)** | Proxy or MindIE Motor | Coordinator / Controller / proxy logs | `MOTOR_LOG_LEVEL=DEBUG` | Routing decisions, KV event stats |
| **L1: vLLM / vLLM-Ascend** | `vllm serve` (API and EngineCore) | stdout / stderr | `VLLM_LOGGING_LEVEL=DEBUG`, `--additional-config '{"kv_pool_range_debug":true}'` | `AscendStoreConnector`, `MooncakeConnector`, `[KVPOOL_RANGE_DEBUG]`, Python tracebacks |
| **L2A: MemCache Meta** | `MetaService` | `/var/log/memcache_hybrid/` (or `ock.mmc.log_path`) and console (`ock.mmc.log_output_target` defaults to `both` in 1.5) | `ock.mmc.log_level = debug` | `[MMC ...]`, `MMC_*` |
| **L2A: MemCache Local** | `vllm serve` worker (in-process) or standalone `LocalService` | `vllm serve` stdout/stderr and `/var/log/memcache_hybrid/` (`ock.mmc.log_output_target` defaults to `both` in 1.5) | `ock.mmc.log_level = debug` | `[MMC mmc.cpp]`, `[AccLink ...]`, `rc=-3000..-3110` |
| **L3A: MemFabric Hybrid** | `vllm serve` worker / `LocalService` | `/var/log/memfabric_hybrid/` (includes `ptracer`) and worker stderr | `export MF_LOG_LEVEL=0` (`0`=DEBUG to `3`=ERROR) | `[HYBM]`, `[SMEM]`, `[HCOM]`, HAL return codes |
| **L2B: Mooncake Master** | `mooncake_master` | `--log_dir` and stderr (`--alsologtostderr=true`) | `--v=1` | `master_service.cpp`, `master_admin_service.cpp`, `Master Admin Metrics` |
| **L2B / L3B: Mooncake Client and TransferEngine** | `vllm serve` worker (embedded C++ library) | **`vllm serve` stderr** (glog) | `MC_LOG_LEVEL=DEBUG`, `MC_TE_METRIC=1`, `MOONCAKE_STORE_CHECKSUM=1` | `master_client.cpp`, `ascend_allocator.cpp`, `transfer_executor_base.cpp`, `SocketHandShakePlugin`, `FileStorage` |
| **L4: CANN Host Runtime and HIXL** | `vllm serve` worker / CANN runtime | `/root/ascend/log/{run,debug}/plog/` (override: `ASCEND_PROCESS_LOG_PATH`) | `ASCEND_GLOBAL_LOG_LEVEL=1` (`0`=DEBUG, `1`=INFO, `3`=ERROR) | `[HIXL]`, `AdxlInnerEngine`, `ErrorNo: 103900..503900`, `EL0018`, `EI0014`, `507018`, `507046`, `107020` |
| **L4 / L5: NPU Device Firmware** | NPU device OS (not in host `plog`) | Exported directory from `msnpureport -f` (`device_fw.log`) | N/A | `sdma move COMPERR ERROR`, `error cqe` |
| **L5: Linux Kernel** | Host OS kernel | `dmesg` | N/A | OOM killer, `alloc_contig_range`, NIC link status |

#### Diagnostic Tools and Endpoints

| Tool or Endpoint | Owner | Purpose | Healthy Output or Pass Criteria |
| :--- | :--- | :--- | :--- |
| `python examples/kvpool_envcheck/kvpool_envcheck.py` | vLLM-Ascend | Offline pre-deployment environment check | Exit code `0`; no blockers in `.report.txt` or `.result.json` |
| `GET http://<vllm>:<port>/metrics` | vLLM-Ascend | Prometheus cache hit and store latency metrics | `vllm:external_prefix_cache_hits_total` increases; `delayed_release_blocks` stays bounded |
| `POST http://<vllm>:<port>/reset_prefix_cache` | vLLM-Ascend | Clear HBM cache to verify external KV pool hits | Returns `{"success":true}` (requires `VLLM_SERVER_DEV_MODE=1`) |
| `GET http://<meta_ip>:<metrics_port>/metrics` | MemCache | Pool capacity, keys, alloc failures, evictions | `memcache_total_capacity_bytes > 0`; `memcache_alloc_failures_total == 0` |
| `mfcli` (`version`, `kernel info`, `mem scan`, `logs`, `benchmark`) | MemFabric | Check version, AI CPU kernel, NUMA memory, logs, raw bandwidth | `state: installed`; per-NUMA free contiguous memory exceeds `dram.size` |
| `GET http://<master_ip>:<admin_port>/health` and `/metrics/summary` | Mooncake | Master liveness, clients, mounted memory, evictions | HTTP `200`; `service_ready=true`; `Clients > 0`; `AllocFail=0` |
| `npu-smi info` | HDK / Driver | Check NPU health, HBM usage, active PIDs | Health `OK`; HBM usage within limit |
| `msnpureport -f` | CANN / HDK | Export device firmware logs (`device_fw.log`) | No `sdma move COMPERR ERROR` or `error cqe` |
| `msprof` | CANN | Profile AI CPU operators and ACL host API calls | Balanced transfer time; low `aclrtMallocWithCfg` overhead |
| `hccn_tool` / `urma_admin show` / `urma_perftest` | HDK / UB | Check RoCE, HCCS, or UB links, TLS, PFC, and EIDs | Links `UP` or `ACTIVE`; matching TLS and PFC across nodes |
| `/proc/buddyinfo`, `/proc/meminfo`, `ss -tulpn`, `ldd` | Linux OS | Check 2 MB buddy blocks, huge pages, ports, `.so` paths | Enough 2 MB blocks; no port conflicts; active `.so` paths match |

#### Initial Evidence Collection

Run these commands right after a failure to capture host and service state:

```bash
# 1. Host 2 MB contiguous blocks and huge pages (Linux OS)
ps=$(getconf PAGESIZE 2>/dev/null || echo 4096)
awk -v ps="$ps" 'BEGIN {o=0; while ((2^o)*ps < 2097152) o++} $4=="Normal" {s+=$(5+o)} END {print "free_2mb_blocks=" (s+0)}' /proc/buddyinfo
grep -iE 'MemAvailable|HugePages|Hugepagesize|Hugetlb' /proc/meminfo

# 2. NPU health, HBM usage, and processes (HDK)
npu-smi info

# 3. Route A log bundle (MemFabric tool: collects OS, HDK, CANN, MemCache, MemFabric, plog, dmesg)
mfcli logs --output-dir=/home/kvpool_diag --hours=2

# 4. Route B master summary (Mooncake endpoint) and CANN host plog error scan
curl -sS http://<master_ip>:<admin_port>/metrics/summary
grep -rnE '\[ERROR\].*\[HIXL\]|ErrorNo: (10390|20390|50390)|507018|507046|107020|207001|EL0018|EI0014' \
  "${ASCEND_PROCESS_LOG_PATH:-/root/ascend/log}" | head -n 50

# 5. Device firmware logs when a hang or timeout occurs (CANN tool)
msnpureport -f
```

!!! warning "Do not write diagnostic archives to `/`"

    CANN `plog` directories and `msnpureport -f` archives can grow to gigabytes. Point `--output-dir`, `ASCEND_PROCESS_LOG_PATH`, and `mooncake_master --log_dir` to a large data volume such as `/home` or `/data`.

---

## 3. Layer-by-Layer Checks

### 3.1 Startup, Mounts, and Configuration (L1 and L5)

Run these checks when `vllm serve` exits before it prints `Application startup complete`.

1. **Driver `version.info` mount (Route A)**:
    - **Log source**: `vllm serve` stderr.
    - **Symptom**: `RuntimeError: MemCache (hybm) store initialization failed with return code -1` with `detected Innerversion: <unknown>`.
    - **Check**: Run `cat /usr/local/Ascend/driver/version.info` inside the container.
    - **Fix and verify**: Mount `-v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro` instead of only `driver/lib64`. Confirm `version.info` prints a valid `Innerversion`, then restart `vllm serve`.

2. **Container mounts by hardware**:
    - **All hardware**: Mount `/usr/local/Ascend/driver`, `/usr/local/sbin/npu-smi`, `/etc/hccn.conf`, and `/usr/local/dcmi`.
    - **950PR/950DT Products (A5)**: Also mount `/dev/ummu`, `/dev/uburma`, `/usr/bin/urma_admin`, `/lib/route.conf`, and `/etc/hccl_rootinfo.json`. Disable custom-op signature checks if the HDK release requires it. See [KV Cache Pool (Ascend Store)](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md) for mount commands.

3. **Shared library paths (`LD_LIBRARY_PATH`)**:
    - **Route A**: Run `python3 -c "import memcache_hybrid, memfabric_hybrid; print(memcache_hybrid.__file__, memfabric_hybrid.__file__)"`. Keep only `memcache_hybrid/lib` and `memfabric_hybrid/lib` from that exact Python environment in `LD_LIBRARY_PATH`.
    - **Route B**: Run `ldd $(python3 -c "import hixl; print(hixl.__file__)")`. Confirm `libcann_hixl.so` resolves inside `ASCEND_HOME_PATH` and no entry shows `not found`.

4. **Configuration validation errors**:
    - <a id="case-mmc-config"></a>**Missing `MMC_LOCAL_CONFIG_PATH` (`vllm serve` stderr / MemCache `LocalService` log)**:
        - **Symptom**: `ERROR [MMC ...] MMC_LOCAL_CONFIG_PATH is not set` (`rc=-3000`).
        - **Check**: Run `env | grep MMC_`. Empty output or a missing `MMC_LOCAL_CONFIG_PATH` means the process has no local config path.
        - **Fix and verify**: Run `export MMC_LOCAL_CONFIG_PATH=/path/to/mmc-local.conf` and restart `vllm serve`. If the variable exists, check the file for invalid keys below.
    - **Meta-only key in `mmc-local.conf` (`vllm serve` stderr / MemCache `LocalService` log)**:
        - **Symptom**: `Invalid key <ock.mmc.log_path>` followed by `LoadAndValidateConfig Failed to setup config`.
        - **Fix and verify**: Remove `ock.mmc.log_path` from `mmc-local.conf` (valid only in `mmc-meta.conf`) and restart. See [Q3](#case-invalid-log-path).
    - <a id="case-qos-priority"></a>**Invalid `qos_priority` (`vllm serve` stderr)**:
        - **Symptom**: `ValueError: kv_connector_extra_config.qos_priority must be an integer in [0, 7]`.
        - **Fix and verify**: Omit `qos_priority` to keep QoS off, or set an integer from `0` to `7`. Values above `4` log a warning; verify the backend and switch support them. See [QoS Configuration](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md#qos-configuration).
    - **HiSparse protocol mismatch (`vllm serve` stderr)**:
        - **Fix**: Set `ock.mmc.local_service.protocol = host_tcp` in `mmc-local.conf` when using HiSparse with `AscendStoreConnector`.

### 3.2 Control Plane and Metadata Service (L2 and L3)

=== "Route A: MemCache MetaService and SMEM"

    1. **Check `MetaService` metrics**:

        ```bash
        curl -sS http://<meta_ip>:<metrics_port>/metrics | grep -E '^memcache_(total_capacity|allocated_bytes|stored_keys|alloc_failures|evict_operations)'
        ```

        Use `curl` to avoid connection-close errors in minimal HTTP clients. Confirm `memcache_total_capacity_bytes > 0` and `memcache_alloc_failures_total == 0`.

    2. **Check `config_store_url` in `mmc.conf` / `mmc-local.conf`**:
        - **Log source**: `vllm serve` stderr / MemCache `LocalService` log (`[AccLink ...]`).
        - **Symptom**: `Trying to connect to 127.0.0.1:6000 errno:111` or connecting to an unexpected ConfigStore port ([Ascend/memcache#381](https://gitcode.com/Ascend/memcache/issues/381)).
        - **Cause**: In MemCache 1.5, `ock.mmc.meta_service.config_store_url` takes precedence over `ock.mmc.local_service.config_store_url` when both keys appear in the same config file (for example, a unified `mmc.conf` with a stale `meta_service.config_store_url`). On MemCache 1.3, `LocalService` instead ignored `meta_service.config_store_url` and fell back to `127.0.0.1:6000`.
        - **Fix and verify**: Keep `ock.mmc.meta_service.config_store_url` and `ock.mmc.local_service.config_store_url` identical (`tcp://<meta_ip>:<port>`) whenever both keys exist, restart `vllm serve`, and confirm the log connects to `<meta_ip>:<port>`.

    3. **Check `SMEM` group join and HA ports**:
        - **Log source**: MemFabric log (`/var/log/memfabric_hybrid/`) and `vllm serve` stderr.
        - `AutoRanking failed`: Raise `ock.mmc.local_service.world_size` to at least the total number of joining ranks across all nodes. In MemCache 1.5, MetaService also enforces a `world_size` limit (default `256`), so clusters exceeding 256 ranks must set `ock.mmc.local_service.world_size` in the MetaService config as well.
        - `SmemNetGroupEngine join timeout`: Slow weight loading or large DRAM registration exceeded the join timeout. Raise `MF_GROUP_JOIN_MAX_TIMEOUT` and `HCCL_EXEC_TIMEOUT`.
        - **etcd HA failover (`-3004`)**: Set `MF_CONFIG_STORE_PORT_START` and `MF_CONFIG_STORE_PORT_END` to reserve a free port range for leader failover.

=== "Route B: Mooncake Master and Metadata Server"

    1. **Check `mooncake_master` health and mounted segments**:

        ```bash
        curl -sS http://<master_ip>:<admin_port>/health
        curl -sS http://<master_ip>:<admin_port>/metrics/summary
        ```

        Confirm HTTP `200`, `service_ready=true`, `Clients > 0`, and that the `Mem Storage` denominator equals the sum of `global_segment_size` across active workers.

    2. <a id="case-client-not-available"></a>**Check `Client not available` retry loops**:
        - **Log source**: **`vllm serve` stderr** (Mooncake client `master_client.cpp` / `real_client.cpp`), not `mooncake_master` logs.
        - **Symptom**: `Client not available` followed by `Failed to create client ... retry 1/20`.
        - **Decision rule**:
            - If `curl http://<master_ip>:<admin_port>/health` fails, start `mooncake_master` or fix `master_server_address` in `mooncake.json`.
            - If `/health` succeeds, run `nc -zv <master_ip> <rpc_port>` and `curl -sS http://<meta_ip>:<meta_port>/metadata`. Unset `http_proxy`, `https_proxy`, `HTTP_PROXY`, and `HTTPS_PROXY` so local requests do not route through a proxy.

    3. <a id="case-segment-not-found"></a>**Check stale segments and `SEGMENT_NOT_FOUND (-101)`**:
        - **Log source**: `vllm serve` stderr (Mooncake client) and `mooncake_master` log (`warn=segment_already_exists`).
        - After restarting `vllm serve`, restart `mooncake_master` or wait for `client_ttl` to expire.
        - If `OffloadObjectHeartbeat failed ... SEGMENT_NOT_FOUND` appears with `enable_cpu_binding=true`, CPU pinning delayed Mooncake heartbeat threads. Raise `mooncake_master --client_ttl=120`.

<a id="case-memory"></a>

### 3.3 Memory Allocation, Huge Pages, and Alignment (L3 and L5)

Host memory errors and NPU HBM errors often share similar messages. Use this table to find the exact exhausted resource.

| Error String | Log Source | Exhausted Resource | Check and Pass Criteria | Fix |
| :--- | :--- | :--- | :--- | :--- |
| `aclrtMallocHostWithCfg ... 207001` / `EL0018` (`rc=-600`) | `vllm serve` stderr + CANN `plog` | Host 2 MB contiguous pinned memory | Run the `/proc/buddyinfo` script in Section 2.3. Pass: `free_2mb_blocks >= (segment_bytes / 2097152) * local_ranks`. | Run `echo 3 > /proc/sys/vm/drop_caches && echo 1 > /proc/sys/vm/compact_memory` before start, or reduce `global_segment_size`. See [FAQ #26](../../faqs.md#faq-host-pinned-memory-207001). |
| `Unable to alloc ... with hugepage via mmap, error: 12` | MemFabric `HYBM` log (`/var/log/memfabric_hybrid/`) | OS huge pages (`HugePages_Total=0`) or per-NUMA contiguous RAM | Run `grep -i huge /proc/meminfo` and `mfcli mem scan`. | `MemCache LocalService` falls back to `halMemAlloc` on 950PR/950DT; `mfcli benchmark` requires huge pages. |
| `DevMemAllocHugePageManaged` / `torch.OutOfMemoryError` | `vllm serve` stderr + CANN `plog` | NPU HBM capacity | Run `npu-smi info` and inspect `HBM-Usage`. | Lower `--gpu-memory-utilization` or `--max-model-len`. |
| `ibv_cmd_create_cq failed, ret 12` | CANN host `plog` | NPU Device OS system memory (not HBM) | Compare `plog` `ENOMEM` (`ret 12`) against free HBM in `npu-smi info`. | Reduce concurrent HIXL connections, registered regions, or `global_segment_size` ([cann/hixl#382](https://gitcode.com/cann/hixl/issues/382)). |
| `adxl MallocMem` / `aclrtMapMem` `Invalid_Argument` | `vllm serve` stderr + CANN `plog` | Memory size alignment | Check `global_segment_size` and `MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES`. | Align sizes to `2 MB` on HCCS, or to an integer multiple of `1 GiB` when `ASCEND_ENABLE_USE_FABRIC_MEM=1`. |
| `AddVaInfo failed: address overlap` | MemFabric `HYBM` log | MemFabric GVA reservation mismatch | Compare `ock.mmc.local_service.max.dram.size` and `max.hbm.size` across all nodes. | Set identical `max.dram.size` and `max.hbm.size` values on every rank in the group. |
| `HalMemCreate ret: 6` | MemFabric `HYBM` log + `dmesg` | Per-NUMA contiguous host memory | Run `mfcli mem scan` and <code>dmesg &#124; tail</code>. Fail if any active NUMA node shows `0.00 GB` free contiguous RAM. | Reclaim page cache, compact memory, or rebalance NUMA binding. |
| `0x1f466` during RDMA MR registration | MemFabric `HYBM` log / CANN `plog` | NIC 4K Memory Region (MR) table limit | Check registered buffer count in `hybm` or `hixl` logs. | Register fewer, larger contiguous segments. |
| `ENOSPC` under `HOST_SHM` or `/dev/shm` | `vllm serve` stderr / MemFabric log | Container `/dev/shm` space (when `MF_HOST_SHM_USE_MEMFD=0`) or anonymous `memfd` memory | Run `df -h /dev/shm` and `ls -la /dev/shm`. | MemFabric 1.5 defaults `MF_HOST_SHM_USE_MEMFD=1` (anonymous `memfd`; set `0` to keep `/dev/shm` files). When using `/dev/shm`, increase Docker `--shm-size` and remove stale files from stopped processes. |

### 3.4 Network and Interconnect Checks (L4 and L5)

#### Hardware Differences

| Item | Atlas A2 (Ascend 910B) | Atlas A3 (Ascend 910C) | 950PR/950DT Products (A5) |
| :--- | :--- | :--- | :--- |
| **Data Fabric** | Intra-node and inter-node RoCE (`HCCL_INTRA_ROCE_ENABLE=1` for intra-node) | Intra-SuperPoD HCCS (`SDMA` / `FabricMem`), inter-SuperPoD RoCE | Unified Bus (`UB_CTP`, `UB_MEM`, `UB_RTP`), UBoE, and Host RoCE |
| **MemCache Protocol (`ock.mmc.local_service.protocol`)** | `device_rdma` (do not use `device_sdma`), `host_rdma`, or `host_tcp` | `device_sdma` (intra-SuperPoD HCCS), `device_rdma`, `device_sdma:device_rdma`, or `host_rdma` | `device_urma` (UB; for UBoE also set `MF_DEVICE_URMA_ENABLE_UBOE=1`), `device_rdma` (requires `MF_HYBM_RDMA_USE_HCOMM=1`), `host_rdma`, or `host_tcp` |
| **Mooncake / HIXL Env** | Set `HCCL_IF_IP`, mount `/etc/hccn.conf`, match TLS across nodes | `ASCEND_ENABLE_USE_FABRIC_MEM=1` (1 GiB alignment) | `ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'`; set `ASCEND_GLOBAL_RESOURCE_CONFIG` only for supported board protocols |
| **Link Check Tool** | `hccn_tool -i <id> -link -g`, `-ip -g`, `-tls -g`, `-pfc -g` | Same `hccn_tool -i <id> -<cmd> -g` syntax as A2 | Run `urma_admin show` for UB EIDs (`ACTIVE` state). For A5 mode-first `hccn_tool` commands, follow the [HIXL Troubleshooting Handbook](https://gitcode.com/cann/hixl/wiki/HIXL%E5%B8%B8%E8%A7%81%E9%97%AE%E9%A2%98%E5%AE%9A%E4%BD%8D%E6%89%8B%E5%86%8C.md) (`A5常见问题` > `常见网络配置排查`). |

#### Identify the Active HIXL Path (HIXL_CS vs. ADXL)

Search CANN debug `plog` (`ASCEND_GLOBAL_LOG_LEVEL=1`) before inspecting HIXL errors or latency:

```bash
grep -rnE 'HixlServer|HixlClient|UbMemEndpoint|AdxlInnerEngine|Connect statistic info|Direct transfer statistic info' \
  "${ASCEND_PROCESS_LOG_PATH:-/root/ascend/log/debug/plog}" | head -n 40
```

- **`HIXL_CS` path** (used with `LocalCommRes version:1.3`, `protocol_desc`, or `FabricMem`): Logs `[HixlServer]`, `[HixlClient]`, `[UbMemEndpoint]`, `[Channel] Create`, and `HixlCSClientConnect`. It does **not** print 80-second `Direct transfer statistic info` records; use `msprof` instead.
- **`ADXL` direct path** (classic A2/A3 RoCE and HCCS): Logs `AdxlInnerEngine`, `HcclCommPrepare`, and 80-second `EVENT` records (`Connect statistic info`, `Direct transfer statistic info`).

#### Link-Establishment Failures

1. **TCP Handshake vs. HIXL Data Channel**:
    - <a id="case-handshake-refused"></a>**L3 TCP handshake refused (`vllm serve` stderr — Mooncake TransferEngine)**:
        - **Symptom**: `SocketHandShakePlugin: connect() <ip>:<port>: Connection refused [111]` and `batchTransferSync: openSegment failed`.
        - **Check**: Verify the peer process listens on `<ip>:<port>` with `ss -tulpn`. Verify `VLLM_HOST_IP` and `HCCL_IF_IP` are non-empty (an empty IP logs `IP is invalid` in CANN `plog`), and check firewall rules.
        - **Fix**: Correct the peer IP/port or network variables, then restart the worker.
    - **L4 HIXL channel timeout (CANN host `plog`)**:
        - **Symptom**: `[Channel] Create failed` followed by `HixlCSClientConnect failed, timeout:... ms`.
        - **Cause**: TCP succeeded, but UB or RoCE data-plane channel setup timed out.
        - **Fix**:
            - On standalone 8-card A5 servers without an external scale-out switch, HIXL generates a `plane_pg_0` scale-out endpoint that has no peer ([cann/hixl#1059](https://gitcode.com/cann/hixl/issues/1059)). Provide a manual `LocalCommRes` that excludes the unused scale-out plane. See [Q8](#case-hixl-timeout).
            - On multi-node A2/A3 RoCE clusters, check `hccn_tool -i <id> -tls -g` (TLS switch must match on all nodes), `hccn_tool -i <id> -link -g` (`UP`), and cross-node `hccn_tool -i <id> -ping -g address <peer_ip>`.

2. <a id="case-protocol-desc"></a>**`protocol_desc` conflicts with `InterconType` on A5 (CANN host `plog`)**:
    - **Symptom**: `protocol_desc=<proto> conflicts with InterconType=<id>` followed by `Failed to initialize AdxlEngine ... status: 503900`.
    - **Cause**: `ASCEND_GLOBAL_RESOURCE_CONFIG` requests a protocol that the board interconnect topology does not support.
    - **Fix and verify**: Unset `ASCEND_GLOBAL_RESOURCE_CONFIG` and use `ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'`, or set only a supported protocol. Restart and confirm `[HixlEngine] initialize success` in `plog`.

3. **Port collisions and same-card `EI0014` (CANN host `plog` / `vllm serve` stderr / MemFabric `HCOM`)**:
    - Two HIXL engines on one card require distinct `comm_resource_config.listen_port` values to avoid `EI0014` (`Ranktable_Check_Failed`).
    - Keep `kv_port` outside HIXL's dynamic listen range `[20000, 20000 + N * 1000)`, where `N` is the NPU count per node. Assign non-overlapping `kv_port`, `lookup_rpc_port`, `HCCL_IF_BASE_PORT`, `HCCL_NPU_SOCKET_PORT_RANGE`, and (for D2RH) `d2rh_zmq_port` and `d2rh_scheduler_ready_port`.
    - When running `mfcli benchmark --protocol host_tcp`, pass a routable interface IP via `--nic tcp://<host_ip>:<port>`. Passing `0.0.0.0` causes `[HCOM] Driver start failed, res:101`.

### 3.5 Runtime Transfer, Hang, and Accuracy Checks (L1 to L4)

#### 1. Timeout Ordering (Mooncake and HIXL)

- **Log source**: `vllm serve` stderr (Mooncake `TransferEngine` warning: `MC_TRANSFER_TIMEOUT ... does not cover the Ascend transfer budget`).
- **Cause**: If the Mooncake timeout expires before HIXL retries end, a batch transfer returns while HIXL still writes the target buffer.
- **Fix**: Enforce these rules across all nodes:
    - `MC_TRANSFER_TIMEOUT (s) > 2 * ASCEND_TRANSFER_TIMEOUT (s) + margin` (for example, `ASCEND_TRANSFER_TIMEOUT=15000` ms with `MC_TRANSFER_TIMEOUT=45` s).
    - `mooncake_master --default_kv_lease_ttl (ms) > max(ASCEND_CONNECT_TIMEOUT, ASCEND_TRANSFER_TIMEOUT)`.
    - On RoCE clusters, keep `HCCL_RDMA_TIMEOUT` shorter than `ASCEND_TRANSFER_TIMEOUT` ([cann/hixl#1090](https://gitcode.com/cann/hixl/issues/1090)).

<a id="case-te-init-guard"></a>

#### 2. TransferEngine initialization previously failed

- **Log source**: `vllm serve` stderr.
- **Cause**: vLLM Ascend blocks repeated `TransferEngine` init calls in the same process to prevent native resource leaks ([Public FAQ #8](../../faqs.md#8-does-vllm-ascend-support-prefill-decode-pd-disaggregation-feature)).
- **Fix**: Find the first init error above this line in `vllm serve` stderr and CANN `plog`. Fix that root cause, then restart the worker.

<a id="case-stream-hang"></a>

#### 3. Device Stream Hang and AI CPU Errors (507018, 507046, 107020, 103901)

- **`507018` (`AclrtSynchronizeStream` / `HybmBatchWrite` in CANN `plog`)**:
    1. Run `mfcli kernel info`. Pass criteria: `state: installed` and `cann-hybm-compat.tar.gz` appears in `ascend_package_load.ini`.
    2. If missing, run `mfcli kernel install` and restart `vllm serve`.
- **`107020` (`HYBM NOTIFY_WAIT`), `507046`, or `103901` (`HIXL` timeout in CANN `plog`)**:
    1. Run `msnpureport -f` and search the exported `device_fw.log` for `sdma move COMPERR ERROR` or `error cqe`.
    2. Verify all peer worker processes are still alive (`npu-smi info` and `ps -ef`).
    3. Verify switch and NPU PFC/DSCP consistency (Section 4.3) and timeout ordering above.

<a id="case-zero-hit"></a>

#### 4. Zero (0%) External Prefix Cache Hit Rate

When the store is healthy (`Clients > 0` and stored keys `> 0`) but `vllm:external_prefix_cache_hits_total` stays `0`, check these five items in order:

1. **`PYTHONHASHSEED` mismatch**: Export the same `PYTHONHASHSEED=0` on every worker process and across restarts.
2. **Prompt shorter than `lcm_block_size`**: Read `lcm_block_size` from the `vllm serve` startup log. Hybrid attention and linear/Mamba models can compute an `lcm_block_size` larger than the base attention block size. Prompts shorter than one aligned block produce zero KV pool lookups. See [Prefix Cache Retention](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md#prefix-cache-retention).
3. **Key format mismatch**: Pool keys encode model name, cache group, PP rank, block hash, and TP rank. Changing `--served-model-name`, TP, PP, or strided-MLA settings invalidates existing keys.
4. **Role and load flags**: Verify `--enable-prefix-caching` is active. In PD + Pool (`MultiConnector`) setups where only Prefill uses the external KV pool, verify Prefill sets `kv_role="kv_producer"` and Decode sets `enable_lookup=false` intentionally.
5. **Eviction before reuse**: Check `memcache_evict_operations_total` (MetaService `/metrics`) or `Eviction` (Mooncake `/metrics/summary`). If capacity is smaller than the working set, keys evict before Turn 2 arrives.

#### 5. Wrong Output, Integrity Checks, and PD Isolation

- **Enable transport checksums (Route B)**: Set `export MOONCAKE_STORE_CHECKSUM=1` on Mooncake clients. Any corrupted transfer logs `CHECKSUM_MISMATCH (-801)` in `vllm serve` stderr instead of returning wrong tokens.
- **Trace KV pool address ranges (L1)**: Start `vllm serve` with `--additional-config '{"kv_pool_range_debug":true}'` to emit `[KVPOOL_RANGE_DEBUG]` range traces in `vllm serve` stderr.
- **Isolate Decode without Prefill (`MooncakeConnectorV2`)**: Send a direct request to Decode with `kv_transfer_params.do_virtual=true` and `do_remote_prefill=true` (see [Decode health probes without a prefill service](../../tutorials/features/pd_disaggregation_mooncake_single_node.md#91-decode-health-probes-without-a-prefill-service)). If this request succeeds, Decode inference is healthy and the fault is in Prefill or P-to-D KV transfer.
- **Surface load failures during testing**: Set `kv_load_failure_policy` to `"fail"` in tests. Errors `-704`, `-800`, and `-3102` then fail immediately instead of triggering recomputation.

### 3.6 Routing and Proxy Isolation (L0)

When `vllm serve` runs behind a proxy or [MindIE Motor](../../user_guide/deployment_guide/using_mindie_motor.md), isolate L0 before inspecting NPU logs:

1. **Bypass L0**: Run the Section 2.2 `/reset_prefix_cache` probe directly against one `vllm serve` endpoint. If direct KV pool hits succeed while routed requests miss, the fault is in L0 routing or event ingestion.
2. **Inspect the live `vllm serve` command line**: Run `ps -ef | grep vllm`. Confirm the orchestrator did not inject duplicate `--kv-events-config` flags or mismatched `--kv-transfer-config` values.
3. **Match proxy mode to connector mode**: `MooncakeLayerwiseConnector` and `MooncakeConnectorV2` (`use_layerwise=true`) require the layerwise proxy (`load_balance_proxy_layerwise_server_example.py`, routes Decode first, then Prefill). Non-layerwise connectors use `load_balance_proxy_server_example.py` (Prefill first, then Decode).
4. **Match block size and hash seed**: Confirm the router block size matches `hash_block_size` in the `vllm serve` startup log, and confirm every replica sets `PYTHONHASHSEED=0`.

---

## 4. Performance Analysis

### 4.1 Performance Decision Tree

```mermaid
flowchart LR
    P["Performance\nIssue"] --> M1{"Which KPI\nDegraded?"}

    M1 -->|"TTFT high\n(pool hit OK)"| P1["Check Pool Load and Lookup"]
    P1 --> P1a["1. [Metric] vllm:ascend_store_load_get_duration_seconds\n2. [Metric] Master or Meta lookup latency\n3. [Tool] mfcli benchmark or msprof"]

    M1 -->|"TTFT high\n(pool hit low)"| P2["Check Eviction and Hashing"]
    P2 --> P2a["1. [Metric] memcache_evict_operations_total / Mooncake Eviction\n2. [Config] PYTHONHASHSEED=0 and block size\n3. [Metric] SSD hit ratio vs DRAM hit ratio"]

    M1 -->|"TPOT high\n(under load)"| P3["Check HBM Preemption and Saves"]
    P3 --> P3a["1. [Log] vllm serve KV cache usage near 100%\n2. [Metric] vllm:ascend_store_delayed_release_blocks rising\n3. [Log] MemFabric ptracer copy wait latency"]

    M1 -->|"Low transfer\nbandwidth"| P4["Isolate Link, IO Size, and OS"]
    P4 --> P4a["1. [Tool] urma_perftest or mfcli benchmark\n2. [Tool] msprof api_statistic and plog avg size\n3. [Tool] hccn_tool PFC/DSCP and kvpool_envcheck"]
```

### 4.2 Metrics and Profiling Tools

1. **vLLM-Ascend Metrics (`GET /metrics` on `vllm serve`)**:
    - `vllm:external_prefix_cache_hits_total` divided by `vllm:external_prefix_cache_queries_total`: Actual external KV pool hit rate.
    - `vllm:ascend_store_load_get_duration_seconds`: Per-worker non-layerwise `Backend.get` latency histogram. High P95 here with normal master/meta latency points to H2D or network transfer.
    - `vllm:ascend_store_delayed_release_requests` and `vllm:ascend_store_delayed_release_blocks`: Rising values mean slow async KV saves (`put`) hold HBM blocks. Held blocks trigger preemption and high TPOT.
2. **Storage Control-Plane Metrics**:
    - **MemCache (`GET http://<meta_ip>:<metrics_port>/metrics`)**: Compare `memcache_allocated_bytes{medium="dram"}` to `memcache_total_capacity_bytes`. Monitor `memcache_segment_fragmentation_bytes`, `memcache_alloc_failures_total`, `memcache_evict_operations_total`, and `memcache_get_hits_dram_total` vs. `memcache_get_hits_ssd_total`.
    - **Mooncake (`GET http://<master_ip>:<admin_port>/metrics/summary`)**: Monitor `Mem Storage`, `Eviction: Success/Attempts`, `AllocFail`, `PartialAlloc`, and `Batch Requests` (`PutStart`, `Get`, `ExistKey`).
3. **Kernel and Link Profiling Tools**:
    - **CANN `msprof`** (required on `HIXL_CS` and A5 UB where 80-second ADXL summaries do not exist):

        ```bash
        msprof --output=/home/kvpool_prof --application="python3 <probe_script>"
        ```

        Inspect `op_statistic_*.csv` and `api_statistic_*.csv` in `mindstudio_profiler_output/`. High `aclrtMallocWithCfg` call counts per I/O indicate descriptor allocator contention ([cann/hixl#1089](https://gitcode.com/cann/hixl/issues/1089)). Dominant `aclrtSynchronizeStreamWithTimeout` time indicates link congestion or a slow remote peer.

    - **MemFabric `mfcli benchmark` and `ptracer`**: Measure raw fabric throughput outside vLLM:

        ```bash
        # Ensure OS huge pages are configured for mfcli benchmark,
        # and clean residual huge pages on A5 before launching production vllm serve.
        mfcli benchmark write --protocol device_urma --ip tcp://<host_ip>:<port> \
          --copysize 2097152 --batchsize 4 --copy-count 200 --world-size 2 --local-rank-size 2
        ```

        Inspect `ptracer` files in `/var/log/memfabric_hybrid/` to compare submit time against wait-completion time.

    - **HIXL `ADXL` 80-second `EVENT` logs (A2 and A3 classic path)**: Search CANN `plog` for `Direct transfer statistic info`. An `avg size` below `64 KB` indicates small uncoalesced transfers. A large gap between `transfer` time and `real copy` time on `FabricMem` indicates queuing or host CPU scheduling delay.

### 4.3 Common Performance Bottlenecks

| Bottleneck | Evidence Source | Root Cause | Fix |
| :--- | :--- | :--- | :--- |
| **RoCE incast and PFC/DSCP mismatch** | `hccn_tool -i <id> -pfc -g`, `-dscp_to_tc -g`, and CANN `plog` / `msprof` | Missing or asymmetric PFC or DSCP-to-TC config drops packets under many-to-one traffic. | Align PFC and DSCP-to-TC values across all NPU ports and TOR switch queues. |
| **Low URMA / UBoE QoS priority** | MemFabric `ptracer` (`/var/log/memfabric_hybrid/`) showing long copy waits | Default QoS `0` gets low fabric priority under concurrent traffic ([Ascend/memfabric_hybrid#703](https://gitcode.com/Ascend/memfabric_hybrid/issues/703)). | Set `qos_priority` in `kv_connector_extra_config`. See [QoS Configuration](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md#qos-configuration). |
| **Small-IO allocator contention** | `msprof` (`aclrtMallocWithCfg`) and `plog` (`avg size`) | Per-IO device descriptor allocation contends on the ACL allocator lock ([cann/hixl#1089](https://gitcode.com/cann/hixl/issues/1089)). | Coalesce contiguous blocks into larger batch transfers and avoid too many HIXL instances per process. |
| **Metadata lookup stalls** | `vllm:ascend_store_load_get_duration_seconds` and MetaService / Master metrics | Lock contention during eviction or unbatched `ExistKey` lookups delays scheduling ([Ascend/memcache#424](https://gitcode.com/Ascend/memcache/issues/424)). | Upgrade MemCache/Mooncake and increase free eviction headroom (`evict_threshold_high` / `low`). |
| **Eviction before SSD flush** | Mooncake `/metrics/summary` (`Eviction: Attempts` and `AllocFail`) | High eviction watermark leaves less free space than one `BatchPut` burst. | Lower `--eviction_high_watermark_ratio` (for example `0.75` to `0.85`) and raise `--eviction_ratio`. |
| **Residual huge pages (A5) or NUMA imbalance** | `kvpool_envcheck.py`, `/proc/meminfo`, and `mfcli mem scan` | Residual 1 GB or 2 MB huge pages on 950PR/950DT or unbalanced per-NUMA free RAM slow allocations. | Check per-NUMA free memory with `mfcli mem scan`. |
| **Layerwise prefetch imbalance** | `msprof` stream gaps and `vllm` TTFT/TPOT | `layerwise_prefetch_layers` is too low to hide load latency, or `layerwise_max_transfer_blocks` saturates the link. | Tune `layerwise_prefetch_layers` and `layerwise_max_transfer_blocks`. See [Mooncake Layerwise Adaptation and Optimization](../../user_guide/feature_guide/mooncake_layerwise_adaptation_and_optimization.md). |

---

## 5. Common Issues

This section lists recurring mechanism-level issues across `vllm-ascend`, `MemCache`, `MemFabric`, `Mooncake`, and `HIXL`.

### 5.1 Startup and Configuration

<a id="case-version-info"></a>

#### Q1: MemCache (hybm) store initialization failed with return code -1

- **Log source**: `vllm serve` stderr.
- **Symptom**: Startup fails with `detected Innerversion: <unknown>` inside `MemcacheBackend._setup_store()`.
- **Cause**: The container mounted `/usr/local/Ascend/driver/lib64` without `/usr/local/Ascend/driver/version.info`.
- **Fix and verify**: Mount `-v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro`. Run `cat /usr/local/Ascend/driver/version.info` inside the container, then restart `vllm serve`.

<a id="case-port-6000"></a>

#### Q2: MemCache worker connects to 127.0.0.1:6000 instead of the configured port

- **Log source**: `vllm serve` stderr or MemCache `LocalService` log (`/var/log/memcache_hybrid/`).
- **Symptom**: `Trying to connect to 127.0.0.1:6000 errno:111` while `MetaService` listens on another port ([Ascend/memcache#381](https://gitcode.com/Ascend/memcache/issues/381)).
- **Cause**: In MemCache 1.5, `ock.mmc.meta_service.config_store_url` takes precedence over `ock.mmc.local_service.config_store_url`, so a stale `meta_service.config_store_url` in a unified `mmc.conf` overrides the local key. On MemCache 1.3, setting only `meta_service.config_store_url` in `mmc-local.conf` caused `LocalService` to fall back to `127.0.0.1:6000`.
- **Fix and verify**: Ensure `ock.mmc.meta_service.config_store_url` and `ock.mmc.local_service.config_store_url` both point to `tcp://<meta_ip>:<port>` when both keys are present. Restart and confirm `AccLink` connects to `<meta_ip>:<port>`.

<a id="case-invalid-log-path"></a>

#### Q3: `Invalid key <ock.mmc.log_path>` in `mmc-local.conf`

- **Log source**: `vllm serve` stderr or MemCache `LocalService` log.
- **Symptom**: `Invalid key <ock.mmc.log_path>` followed by `LoadAndValidateConfig Failed to setup config`.
- **Cause**: `ock.mmc.log_path` is a MetaService-only key on older separated configs, not valid in a 1.3 `mmc-local.conf`.
- **Fix and verify**: Remove `ock.mmc.log_path` from `mmc-local.conf`, or compare remaining keys against the unified `mmc.conf` template shipped with MemCache 1.5 (`memcache_hybrid/config/mmc.conf`), then restart.

#### Q4: Standalone MemCache LocalService hangs the device stream on Atlas A3

- **Log source**: `vllm serve` stderr and CANN host `plog`.
- **Symptom**: `vllm serve` hangs during startup when a standalone `LocalService` runs on the same A3 host ([Ascend/memcache#412](https://gitcode.com/Ascend/memcache/issues/412)).
- **Cause**: Startup race between standalone `LocalService` and vLLM workers on NPU and HCCS resources.
- **Fix and verify**: Wait until standalone `LocalService` finishes initialization and registers pool capacity before starting `vllm serve` on A3.

### 5.2 Memory, Huge Pages, and Alignment

<a id="case-207001"></a>

#### Q5: 207001 or EL0018 host OOM when free -h shows free RAM

- **Log source**: `vllm serve` stderr (`ascend_allocator.cpp`) and CANN host `plog`.
- **Symptom**: `aclrtMallocHostWithCfg, error code is 207001` or `EL0018` (`rc=-600`) ([Public FAQ #26](../../faqs.md#faq-host-pinned-memory-207001)).
- **Cause**: Pinned host memory requires contiguous 2 MB Linux buddy blocks, or total `global_segment_size` exceeds available contiguous RAM.
- **Fix and verify**: Run the `/proc/buddyinfo` script in Section 2.3. Run `echo 3 > /proc/sys/vm/drop_caches && echo 1 > /proc/sys/vm/compact_memory` before starting `vllm serve`, and confirm `free_2mb_blocks` exceeds `(segment_bytes / 2097152) * local_ranks`.

#### Q6: adxl MallocMem or aclrtMapMem returns Invalid_Argument on FabricMem

- **Log source**: `vllm serve` stderr and CANN host `plog`.
- **Symptom**: Startup fails with `Invalid_Argument` when `ASCEND_ENABLE_USE_FABRIC_MEM=1` is active.
- **Cause**: FabricMem requires every memory allocation to be an integer multiple of `1 GiB`. Default `MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES` is not `1 GiB`-aligned.
- **Fix and verify**: Set `global_segment_size` and `MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES` to integer multiples of `1073741824` (for example `2147483648` for `2 GiB`). Also check [KV Cache Pool FAQ Issue 8](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md#issue-8-lazy-init-for-kv-pool-with-fabric-memory-and-specific-models).

<a id="case-buffer-overflow"></a>

#### Q7: BUFFER_OVERFLOW (-10) during Mooncake SSD offload reads

- **Log source**: `vllm serve` stderr (Mooncake client glog).
- **Symptom**: `FileStorage::AllocateBatch` fails with `error_code=-10` ([Mooncake#4758](https://github.com/kvcache-ai/Mooncake/issues/4758)).
- **Cause**: `MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES` is independent of `global_segment_size` and is too small for concurrent SSD reads.
- **Fix and verify**: Increase `MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES` (keep `1 GiB` alignment when FabricMem is active), restart, and repeat the concurrent read test.

### 5.3 Interconnect and Transfer Failures

<a id="case-hixl-timeout"></a>

#### Q8: Standalone 8-card A5 server hits HixlCSClientConnect failed timeout

- **Log source**: CANN host `plog`.
- **Symptom**: `[Channel] Create failed` with a `plane_pg_0` scale-out EID, followed by `HixlCSClientConnect failed, timeout:... ms` ([cann/hixl#1059](https://gitcode.com/cann/hixl/issues/1059)).
- **Cause**: Without an external scale-out switch, HIXL auto-generates a scale-out endpoint that has no peer.
- **Fix and verify**: Provide a manual `LocalCommRes` that excludes the unused scale-out plane. Follow the [A5 LocalCommRes Configuration Guide](https://gitcode.com/cann/hixl/wiki/A5%20LocalCommRes%E9%85%8D%E7%BD%AE%E6%8C%87%E5%8D%97.md). Do not force an unsupported `protocol_desc` in `ASCEND_GLOBAL_RESOURCE_CONFIG` (this triggers `ErrorNo: 503900`).

#### Q9: HIXL returns ErrorNo: 103900 peer identity failure on multi-NIC hosts

- **Log source**: CANN host `plog`.
- **Symptom**: `ErrorNo: 103900 Failed to validate peer identity` during cross-node HIXL connect ([cann/hixl#1034](https://gitcode.com/cann/hixl/issues/1034)).
- **Cause**: The TCP source IP does not match the engine IP advertised by the peer across multiple NICs.
- **Fix and verify**: Pin `VLLM_HOST_IP`, `HCCL_IF_IP`, `GLOO_SOCKET_IFNAME`, `TP_SOCKET_IFNAME`, `HCCL_SOCKET_IFNAME`, and `mooncake.json` `local_hostname` to the same NIC on all nodes. If NICs differ, add a host route: `ip route add <peer_ip>/32 dev <nic> src <advertised_ip>`.

<a id="case-insufficient-space"></a>

#### Q10: NO_AVAILABLE_HANDLE (-200) or MMC_NOT_ENOUGH_MEMORY (-3016) on concurrent writes

- **Log source**: `vllm serve` stderr, `mooncake_master` log, or MemCache `MetaService` log.
- **Symptom**: Mooncake logs `insufficient space` (`rc=-200`), or MemCache logs `MMC_NOT_ENOUGH_MEMORY (-3016)` under concurrent `BatchPut`.
- **Cause**: Free pool capacity after eviction is smaller than the in-flight batch write size.
- **Fix and verify**: Lower the eviction high watermark, or increase the eviction ratio and DRAM size. Confirm `AllocFail=0` in `/metrics/summary` or `memcache_alloc_failures_total == 0` in MetaService `/metrics`.

#### Q11: LEASE_EXPIRED (-707) or MMC_LEASE_EXPIRED (-3106) under load

- **Log source**: `vllm serve` stderr (Mooncake client or MemCache `LocalService` log).
- **Symptom**: `get` fails with `LEASE_EXPIRED (-707)` or `MMC_LEASE_EXPIRED (-3106)`.
- **Cause**: Data transfer took longer than the object lease TTL due to fabric congestion or low QoS priority ([Ascend/memfabric_hybrid#703](https://gitcode.com/Ascend/memfabric_hybrid/issues/703)).
- **Fix and verify**: Raise `mooncake_master --default_kv_lease_ttl` (keep it above `max(ASCEND_CONNECT_TIMEOUT, ASCEND_TRANSFER_TIMEOUT)`) or `ock.mmc.meta.lease_ttl_ms`, raise `qos_priority`, and inspect link congestion.

#### Q12: MMC_UNMATCHED_KEY (-3102) in MemCache layerwise writes

- **Log source**: `vllm serve` stderr or MemCache `LocalService` log.
- **Symptom**: Layerwise transfer fails with `ret:-3102 (MMC_UNMATCHED_KEY)` ([Ascend/memcache#386](https://gitcode.com/Ascend/memcache/issues/386)).
- **Cause**: A local GVA lease expired before the read or write completed.
- **Fix and verify**: Increase `ock.mmc.meta.lease_ttl_ms` so local GVAs stay valid across the transfer window, then rerun the workload.

#### Q13: Can't find remoteBuffer by key or TRANSFER_FAIL (-800) in Mooncake Store

- **Log source**: `vllm serve` stderr (Mooncake client) and CANN host `plog`.
- **Symptom**: `get` fails with `TRANSFER_FAIL (-800)` or `Can't find remoteBuffer by key`.
- **Cause**: A peer restarted and left stale segment metadata in `mooncake_master`, or a worker did not register all KV cache tensors at startup.
- **Fix and verify**: Check startup logs for the registered KV cache count. Restart `mooncake_master` to clear stale segments, then confirm `Clients` matches active workers in `/metrics/summary`.

<a id="case-notify-wait"></a>

#### Q14: NOTIFY_WAIT hang (103901, 507046, or 107020) under concurrency

- **Log source**: CANN host `plog` and device firmware `device_fw.log` (`msnpureport -f`).
- **Symptom**: Transfers hang until timeout and fail with `103901` / `507046` (HIXL, [cann/hixl#1111](https://gitcode.com/cann/hixl/issues/1111)) or `107020` (HYBM, [Ascend/memfabric_hybrid#741](https://gitcode.com/Ascend/memfabric_hybrid/issues/741)).
- **Cause**: Network packet drop, dead peer rank, or device-side SDMA/CQE error stalled transfer completion.
- **Fix and verify**: Run `msnpureport -f` and search `device_fw.log` for `sdma move COMPERR ERROR` or `error cqe`. Verify RoCE PFC/DSCP, confirm `MC_TRANSFER_TIMEOUT > 2 * ASCEND_TRANSFER_TIMEOUT`, and check peer liveness.

#### Q15: Port bind failure (kv_port or control channel collision)

- **Log source**: `vllm serve` stderr.
- **Symptom**: Worker fails to bind a ZMQ or Mooncake control port when multiple instances share a host.
- **Cause**: Two workers or P/D instances use overlapping `kv_port`, `lookup_rpc_port`, or HIXL listen ports.
- **Fix and verify**: Run `ss -tulpn` to list active ports. Separate `kv_port` bases by at least `dp_size * pp_size * tp_size * pcp_size + dp_size + 100`. Keep `kv_port` outside `[20000, 20000 + N * 1000)`, where `N` is the NPU count per node.

### 5.4 Intermittent First-Launch Failures

<a id="case-allocdram-enomem"></a>

#### Q16: Intermittent `AllocDramMem` `ENOMEM` on the first decode launch kills all DP ranks

- **Log source**: `vllm serve` stderr (HYBM `hybm_conn_based_segment.cpp` `MapSlice` / `AllocMemory`) and `/var/log/memfabric_hybrid/`.
- **Symptom**: On a PD cluster with embedded LocalServices (for example the DeepSeek-V4.1-Flash A2 Memcache preset, `dram` point), the first decode launch fails while the workers allocate their DRAM pools: most workers log `Successfully allocated DRAM memory via halMemAlloc`, one worker logs `MapSlice Failed to alloc ... error:12 Cannot allocate memory` followed by `[HYBM] AllocDramMem alloc local host mem failed`, and the DP supervisor then force-kills all ranks ([#27988](https://github.com/vllm-project/vllm-ascend/issues/27988)). Re-running the identical command succeeds and the full PD chain passes verification, so the failure is intermittent rather than deterministic.
- **Cause**: With no 2 MB hugepages reserved, the per-worker DRAM pool allocation skips the primary hugepage `mmap` path (a `WARN` is logged) and falls back to the driver-level `halMemAlloc`. When all workers on a host allocate their pools within seconds of each other, a transient race on that fallback path can fail a single worker with `ENOMEM` even though host RAM is plentiful. Mixed Ascend driver versions across the P and D hosts (observed: C10 with HYBM GVA V5 on the prefill host and C23 with GVA V4 on the decode host) are a plausible trigger.
- **Fix and verify**: Retry the launch once; identical re-runs succeed. To keep the allocation on the primary path, reserve 2 MB hugepages on every PD host (check `HugePages_Total` in `/proc/meminfo`) so the hugepage `mmap` path is used instead of the `halMemAlloc` fallback, and use the same Ascend driver version on the P and D hosts (compare `cat /usr/local/Ascend/driver/version.info` on each host). A first-launch allocation failure in one worker is not evidence of a host RAM shortage while `free -h` and `mfcli mem scan` show ample free memory.

---

## 6. Error Codes and CLI Reference

### 6.1 Route A Error Codes (MemCache and MemFabric)

| Component | Error Code or Name | Log Source | Meaning | Action |
| :--- | :--- | :--- | :--- | :--- |
| **MemCache (`MMC`)** | `-3000` (`MMC_INVALID_PARAM`) | `vllm serve` stderr / `LocalService` log | Missing or invalid config key | Check `MMC_LOCAL_CONFIG_PATH` and `mmc-local.conf` |
| **MemCache (`MMC`)** | `-3004` (`MMC_TIMEOUT`) | `LocalService` / `MetaService` log | Meta RPC or transfer timed out | Check `MetaService` load and `MF_CONFIG_STORE_PORT_*` range |
| **MemCache (`MMC`)** | `-3007` (`MMC_OBJECT_NOT_EXISTS`) | `LocalService` log | Key absent in metadata | Normal on miss; if unexpected, check `PYTHONHASHSEED` and eviction |
| **MemCache (`MMC`)** | `-3016` (`MMC_NOT_ENOUGH_MEMORY`) | `LocalService` / `MetaService` log | Pool out of memory after eviction | On A3, raise `dram.size` in the provider's `mmc-local-standalone.conf`; keep worker DRAM at `0GB`. In co-located deployments, raise the contributing LocalService's `dram.size` or lower `evict_threshold_high`. |
| **MemCache (`MMC`)** | `-3017` | `LocalService` log | Cannot connect to `MetaService` | Check `ock.mmc.meta_service_url`, `MetaService` process, and firewall |
| **MemCache (`MMC`)** | `-3102` (`MMC_UNMATCHED_KEY`) | `LocalService` log | Expired local GVA lease on batch transfer | Raise `ock.mmc.meta.lease_ttl_ms` |
| **MemCache (`MMC`)** | `-3106` (`MMC_LEASE_EXPIRED`) | `LocalService` log | Object lease expired during copy | Raise lease TTL and `qos_priority`; check `ptracer` |
| **MemCache (`MMC`)** | `-3110` (`MMC_TARGET_DRAINING`) | `LocalService` log | Target rank is draining | Expected during scale-in; retry on a healthy rank |
| **MemFabric (`SMEM`)** | `-2000` to `-2008` (`SMEM_*`) | `/var/log/memfabric_hybrid/` | ConfigStore or group join failure | Check `world_size`, `MF_GROUP_JOIN_MAX_TIMEOUT`, `local_service.config_store_url` |
| **MemFabric (`HYBM`)** | `BM_TIMEOUT (-7)` / `BM_GVA_NOT_FOUND (-12)` | `/var/log/memfabric_hybrid/` | HYBM operation timeout or stale GVA | Check peer liveness and `max.dram.size` consistency |
| **MemFabric (`HYBM`)** | `AllocDramMem ... error:12` (`ENOMEM`) on the first launch | `vllm serve` stderr (HYBM) | Transient `halMemAlloc` fallback race during concurrent pool allocation (no 2 MB hugepages) | Retry the launch; reserve 2 MB hugepages and align P/D driver versions ([Q16](#case-allocdram-enomem)) |
| **MemFabric (`HAL` / `HCOM`)** | `HalMemCreate ret:6` / `0x1f466` / `HCOM res:101` | `/var/log/memfabric_hybrid/` + `dmesg` | Contiguous RAM fail / 4K MR limit / wildcard NIC bind | Run `mfcli mem scan`, reduce MR count, pass non-wildcard `--nic` IP |

### 6.2 Route B and CANN Error Codes (Mooncake, HIXL, and Runtime)

| Component | Error Code or Name | Log Source | Meaning | Action |
| :--- | :--- | :--- | :--- | :--- |
| **Mooncake Store** | `-10` (`BUFFER_OVERFLOW`) | `vllm serve` stderr (Mooncake glog) | SSD staging buffer too small | Raise `MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES` (`1 GiB` aligned on FabricMem) |
| **Mooncake Store** | `-101` (`SEGMENT_NOT_FOUND`) | `vllm serve` stderr (Mooncake glog) | Segment unmounted after `client_ttl` | Raise `mooncake_master --client_ttl=120` when `enable_cpu_binding=true` |
| **Mooncake Store** | `-200` (`NO_AVAILABLE_HANDLE`) | `vllm serve` stderr / Master log | Not enough DRAM for write or temp read buffer | Lower `--eviction_high_watermark_ratio`, raise `--eviction_ratio` or `global_segment_size` |
| **Mooncake Store** | `-600` (`ERR_MEMORY`) | `vllm serve` stderr (Mooncake glog) | Host or device allocation failed (often wraps `207001`) | Check `/proc/buddyinfo` 2 MB blocks and `global_segment_size` |
| **Mooncake Store** | `-704` (`OBJECT_NOT_FOUND`) | `vllm serve` stderr (Mooncake glog) | Key missing or evicted | Check `PYTHONHASHSEED`, eviction rate, and `kv_load_failure_policy` |
| **Mooncake Store** | `-707` (`LEASE_EXPIRED`) | `vllm serve` stderr (Mooncake glog) | Lease expired before transfer finished | Raise `--default_kv_lease_ttl > max(ASCEND_CONNECT_TIMEOUT, ASCEND_TRANSFER_TIMEOUT)` |
| **Mooncake Store** | `-800` (`TRANSFER_FAIL`) / `-801` (`CHECKSUM_MISMATCH`) | `vllm serve` stderr + CANN `plog` | Transport failure or data mismatch (`MOONCAKE_STORE_CHECKSUM=1`) | Inspect `TransferEngine` stderr and CANN `plog`; verify timeout ordering |
| **Mooncake Store** | `-900` (`RPC_FAIL`) | `vllm serve` stderr (Mooncake glog) | Master RPC failed (`Client not available`) | Check `mooncake_master` `/health`, RPC port, and unset HTTP proxy vars |
| **HIXL / ADXL** | `103900` (`PARAM_INVALID`) | CANN host `plog` | Invalid option, alignment error, or peer IP mismatch | Check 2 MB / 1 GiB alignment, `LocalCommRes`, and multi-NIC pinning |
| **HIXL / ADXL** | `103901` (`TIMEOUT`) | CANN host `plog` | Connect or transfer hit `ASCEND_*_TIMEOUT` | Check peer liveness, `plane_pg_0`, RoCE PFC/DSCP, and timeout ordering |
| **HIXL / ADXL** | `103902` (`NOT_CONNECTED`) | CANN host `plog` | Transfer attempted without active channel | Check the earlier `HixlCSClientConnect` error in `plog` |
| **HIXL / ADXL** | `203900` (`RESOURCE_EXHAUSTED`) | CANN host `plog` | Out of QP, CQ, stream, or descriptor resources | Check `ibv_cmd_create_cq ret 12` (device OS RAM) and connection limits |
| **HIXL / ADXL** | `503900` (`FAILED`) | CANN host `plog` | Internal HIXL error (`protocol_desc` conflict or connect fail) | Read the exact `[FUNC:...]` line above `503900` in debug `plog` |
| **CANN Runtime / HCCP** | `507018` / `507046` / `107020` / `207001` (`EL0018`) / `EI0014` | CANN host `plog` + `device_fw.log` | AI CPU fail / stream timeout / `NOTIFY_WAIT` / 2 MB host OOM / duplicate ranktable IP | Check `mfcli kernel info`, `msnpureport -f`, `/proc/buddyinfo`, and distinct `listen_port` |

### 6.3 Diagnostic CLI Reference

```bash
# --- vLLM-Ascend Pre-Deployment Checker ---
python examples/kvpool_envcheck/kvpool_envcheck.py \
  --hardware A3 --backend memcache --managed-memory-mb 32768 \
  --deployment-mode single-node --link-type hccs --output-dir /home/envcheck_results

# --- Universal OS and NPU Tools ---
npu-smi info                                             # NPU health, HBM usage, PIDs
cat /usr/local/Ascend/driver/version.info                # Host driver Innerversion
grep -iE 'MemAvailable|HugePages' /proc/meminfo          # RAM and huge-page counts
msnpureport -f                                           # Export device_fw.log
ss -tulpn                                                # Check occupied TCP/UDP ports

# --- Atlas A2 / A3 Network (hccn_tool) ---
for i in {0..7}; do hccn_tool -i "$i" -link -g; done
for i in {0..7}; do hccn_tool -i "$i" -ip -g; done
for i in {0..7}; do hccn_tool -i "$i" -tls -g | grep switch; done
for i in {0..7}; do hccn_tool -i "$i" -pfc -g; done
hccn_tool -i 0 -ping -g address <peer_ip>

# --- 950PR/950DT Products (A5) UB Check ---
# For A5 mode-first hccn_tool syntax, see the HIXL Troubleshooting Handbook linked in Section 3.4.
urma_admin show                                          # List UB devices, EIDs, and ACTIVE link state

# --- MemFabric and MemCache ---
mfcli version                                            # MemFabric version and commit
mfcli kernel info                                        # Verify AICPU HYBM kernel installation
mfcli mem scan                                           # Per-NUMA free contiguous host memory
mfcli logs --output-dir=/home/kvpool_diag --hours=2      # Collect Route A logs
curl -sS http://<meta_ip>:<metrics_port>/metrics         # MemCache MetaService metrics

# --- Mooncake ---
curl -sS http://<master_ip>:<admin_port>/health          # Master liveness check
curl -sS http://<master_ip>:<admin_port>/metrics/summary # Master storage, eviction, and RPC summary
```

---

## Related Documentation

- [KV Cache Pool (Ascend Store)](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md)
- [KV Pool Environment Checker](https://github.com/vllm-project/vllm-ascend/tree/main/examples/kvpool_envcheck)
- [Mooncake Layerwise Adaptation and Optimization](../../user_guide/feature_guide/mooncake_layerwise_adaptation_and_optimization.md)
- [PD Disaggregation (Multi-Node)](../../tutorials/features/pd_disaggregation_mooncake_multi_node.md)
- [PD Disaggregation (Single-Node)](../../tutorials/features/pd_disaggregation_mooncake_single_node.md)
- [Service Profiling Guide](service_profiling_guide.md)
- [Using MindIE Motor](../../user_guide/deployment_guide/using_mindie_motor.md)
- [Public FAQ](../../faqs.md)
