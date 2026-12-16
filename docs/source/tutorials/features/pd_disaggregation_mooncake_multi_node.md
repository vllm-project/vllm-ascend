# Prefill-Decode Disaggregation (DeepSeek)

## 1. Introduction

This guide deploys [DeepSeek-V4-Pro-0813-w4a8](../models/DeepSeek-V4-Pro.md#dsv4pro-5-2-a3)
on four Atlas 800I A3 servers with 16 logical devices each. Two servers run
one Prefill instance using pipeline parallelism (PP). The other two form
one Decode group with 16 data parallel (DP) ranks.

| Node | Example IP | Role | HTTP ports |
| --- | --- | --- | --- |
| P0 | `192.0.0.1` | Prefill master, PP stage 0 | `8000` and proxy `1999` |
| P1 | `192.0.0.2` | Prefill worker, PP stage 1 | None (headless) |
| D0 | `192.0.0.3` | Decode DP ranks 0–7 | `8000–8007` |
| D1 | `192.0.0.4` | Decode DP ranks 8–15 | `8000–8007` |

Replace the example IPs with the service IPs of your nodes throughout this guide.

## 2. Network Preparation and Verification

### 2.1 Physical Layer Requirements

- The physical machines must be located on the same LAN, with network connectivity.
- All NPUs must be interconnected. On A2/A3, intra-node connectivity is via HCCS, and inter-node connectivity is via RDMA. For 950PR&950DT Products, see [950PR&950DT Products Communication Configuration](#950pr950dt-products-communication-configuration).

### 2.2 Communication Verification on A2/A3

Execute the following commands on each node in sequence. The results must all be `success` and the status must be `UP`:

=== "A3"

    1. Single Node Verification:

        ```bash
        # Check the remote switch ports
        for i in {0..15}; do hccn_tool -i $i -lldp -g | grep Ifname; done
        # Get the link status of the Ethernet ports (UP or DOWN)
        for i in {0..15}; do hccn_tool -i $i -link -g ; done
        # Check the network health status
        for i in {0..15}; do hccn_tool -i $i -net_health -g ; done
        # View the network detected IP configuration
        for i in {0..15}; do hccn_tool -i $i -netdetect -g ; done
        # View gateway configuration
        for i in {0..15}; do hccn_tool -i $i -gateway -g ; done
        ```

    2. Check NPU HCCN Configuration:

        Ensure that the hccn.conf file exists in the environment. If using Docker, mount it into the container.

        ```bash
        cat /etc/hccn.conf
        ```

    3. Get NPU IP Addresses

        ```bash
        # Get virtual NPU IP.
        for i in {0..15}; do hccn_tool -i $i -vnic -g;done
        ```

    4. Get superpodid and SDID

        ```bash
        for i in {0..15}; do npu-smi info -t spod-info -i $i -c 0;npu-smi info -t spod-info -i $i -c 1;done
        ```

    5. Cross-Node PING Test

        ```bash
        # Execute on the target node (replace 'x.x.x.x' with virtual NPU IP address).
        for i in {0..15}; do hccn_tool -i $i -hccs_ping -g address x.x.x.x;done
        ```

    6. Check NPU TLS Configuration

        ```bash
        # The TLS settings should be consistent across all nodes
        for i in {0..15}; do hccn_tool -i $i -tls -g ; done | grep switch
        ```

=== "A2"

    1. Single Node Verification:

        ```bash
        # Check the remote switch ports
        for i in {0..7}; do hccn_tool -i $i -lldp -g | grep Ifname; done
        # Get the link status of the Ethernet ports (UP or DOWN)
        for i in {0..7}; do hccn_tool -i $i -link -g ; done
        # Check the network health status
        for i in {0..7}; do hccn_tool -i $i -net_health -g ; done
        # View the network detected IP configuration
        for i in {0..7}; do hccn_tool -i $i -netdetect -g ; done
        # View gateway configuration
        for i in {0..7}; do hccn_tool -i $i -gateway -g ; done
        ```

    2. Check NPU HCCN Configuration:

        Ensure that the hccn.conf file exists in the environment. If using Docker, mount it into the container.

        ```bash
        cat /etc/hccn.conf
        ```

    3. Get NPU IP Addresses

        ```bash
        for i in {0..7}; do hccn_tool -i $i -ip -g;done
        ```

    4. Cross-Node PING Test

        ```bash
        # Execute on the target node (replace 'x.x.x.x' with actual npu ip address)
        for i in {0..7}; do hccn_tool -i $i -ping -g address x.x.x.x;done
        ```

    5. Check NPU TLS Configuration

        ```bash
        # The TLS settings should be consistent across all nodes
        for i in {0..7}; do hccn_tool -i $i -tls -g ; done | grep switch
        ```

### 2.3 950PR&950DT Products Communication Configuration {: #950pr950dt-products-communication-configuration}

On 950PR&950DT Products, PD disaggregation uses the UB super plane by default. The parameter plane supports UBG, UBoE, and Host RoCE on appropriately configured hardware.

UBG and UBoE support both automatic and manual endpoint configuration. Host RoCE requires manual configuration. Also use it when HIXL cannot discover the topology of your A5 system, as can happen with custom hardware.

#### Automatic configuration

Automatic discovery requires HIXL 9.1.0 or later. Check the prerequisites for your CANN version in the [HIXL A5 LocalCommRes guide][hixl-localcommres]. Enable discovery in both serving environments before starting the prefiller and decoder.

```bash
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
```

For the default UB super plane, this setting is sufficient. On supported 950PR&950DT Products, such as Atlas 850E/850, HIXL also selects the scale-out protocol (UBG or UBoE) from the hardware interconnect type. For automatic selection, leave `HCCL_INTRA_ROCE_ENABLE` unset and omit `comm_resource_config.protocol_desc` from `ASCEND_GLOBAL_RESOURCE_CONFIG`.

To restrict P/D traffic to a specific protocol, set the matching value on both sides.

=== "UBG"

    ```bash
    export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["ub_rtp:device"]}'
    ```

=== "UBoE"

    ```bash
    export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["uboe:device"]}'
    ```

#### Manual configuration

On each prefiller and decoder host, prepare one `ub_endpoint_npu_<physical_npu_id>.json` file per participating NPU. Use the host's physical NPU ID in the filename. For UB, UBG, and UBoE endpoint contents, follow the [HIXL A5 LocalCommRes guide][hixl-localcommres]. For Host RoCE, use the example below.

Mount the endpoint directory (here `/etc/hixlep`) inside each container. Merge the corresponding prefiller example into your launch configuration, keeping your deployment's parallelism settings and KV port. On the decoder, change every `kv_role` to `kv_consumer`.

=== "MooncakeConnectorV2"

    ```bash
    --kv-transfer-config '{
      "kv_connector": "MooncakeConnectorV2",
      "kv_role": "kv_producer",
      "kv_port": 36000,
      "kv_connector_extra_config": {
        "ascend_local_comm_res_path": "/etc/hixlep"
      }
    }'
    ```

=== "MultiConnector"

    For P/D with a [Mooncake KV pool](../../user_guide/feature_guide/kv_cache_pool_ascend_store.md#scenario-1-mooncake-backend), set the endpoint directory alongside `connectors`.

    ```bash
    --kv-transfer-config '{
      "kv_connector": "MultiConnector",
      "kv_role": "kv_producer",
      "kv_port": 36000,
      "kv_connector_extra_config": {
        "ascend_local_comm_res_path": "/etc/hixlep",
        "connectors": [
          {
            "kv_connector": "MooncakeConnectorV2",
            "kv_role": "kv_producer",
            "kv_port": 36000
          },
          {
            "kv_connector": "AscendStoreConnector",
            "kv_role": "kv_producer",
            "kv_connector_extra_config": {"backend": "mooncake"}
          }
        ]
      }
    }'
    ```

##### Host RoCE endpoint example

!!! warning "Host RoCE requires manual endpoint files"

    Selecting Host RoCE with the environment variable alone is not yet supported. Use the per-NPU endpoint files and `ascend_local_comm_res_path` on both sides.

    ```bash
    # NOT YET SUPPORTED: do not use this in current deployments.
    # export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":"roce:host"}'
    ```

Set `net_instance_id` according to the SuperPoD that the host belongs to. Use the same value within a SuperPoD and different values across SuperPoDs. The example below uses `superpod_0` for SuperPoD 0. See the [HIXL A5 LocalCommRes guide][hixl-localcommres].

To find the host RoCE IP for each physical NPU:

1. Use the host's network topology to identify the RoCE NIC and port connected to that physical NPU.
2. Run `hiroce5 show_gids` on the host. Find the row for that NIC and port and read its RoCE IP.
3. Set `comm_id` in `ub_endpoint_npu_<physical_npu_id>.json` to that IP. For example, if physical NPU 2 maps to `192.0.2.17`, set `"comm_id": "192.0.2.17"` in `ub_endpoint_npu_2.json`.

**Use ascending numerical IP order only if you have verified that it matches physical NPU ID order on this host.** Do not use the DP rank or visible-device order to select the address.

```json
{
    "version": "1.3",
    "net_instance_id": "superpod_0",
    "endpoint_list": [
        {
            "protocol": "roce",
            "comm_id": "<host_roce_ip>",
            "placement": "host"
        }
    ]
}
```

[hixl-localcommres]: https://gitcode.com/cann/hixl/wiki/A5%20LocalCommRes%E9%85%8D%E7%BD%AE%E6%8C%87%E5%8D%97.md

## 3. Container Environment Preparation

### 3.1 Base Container

Start a container on each A3 node with [Ascend Docker Runtime](../../getting_started/installation.md#installation-ascend-docker-runtime).
The example exposes all 16 logical devices and mounts `/mnt/sfs_turbo/.cache`
at `/root/.cache`. Adjust the host path to point to the directory containing
`DeepSeek-V4-Pro-0813-w4a8`.

```bash
# Update the vllm-ascend image
export IMAGE=quay.io/ascend/vllm-ascend:{{ vllm_ascend_version }}-a3
export NAME=vllm-ascend

# Run the container using the defined variables
# Note: If you are running bridge network with Docker, please expose available ports for multiple nodes communication in advance.
docker run --rm \
--name $NAME \
--net=host \
--shm-size=512g \
-e ASCEND_VISIBLE_DEVICES=0-15 \
-v /usr/local/Ascend/driver/tools/hccn_tool:/usr/local/Ascend/driver/tools/hccn_tool \
-v /etc/hccn.conf:/etc/hccn.conf \
-v /mnt/sfs_turbo/.cache:/root/.cache \
-it $IMAGE bash
```

### 3.2 950PR&950DT Products Container Requirements {: #950pr950dt-products-container-requirements}

For an eight-device 950PR/950DT host, use the following command with `ASCEND_VISIBLE_DEVICES=0-7`; the runtime also mounts the UB devices that earlier commands listed as `--device`. Choose an image compatible with the host driver; for openEuler, use the `{{ vllm_ascend_version }}-a5-openeuler` tag.

```bash
export IMAGE=quay.io/ascend/vllm-ascend:{{ vllm_ascend_version }}-a5
export NAME=vllm-ascend-950

docker run --rm \
    --name "$NAME" \
    --net=host \
    --shm-size=1g \
    -e ASCEND_VISIBLE_DEVICES=0-7 \
    --ulimit memlock=-1:-1 \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -v /usr/bin/urma_admin:/usr/bin/urma_admin:ro \
    -it "$IMAGE" bash
```

The complete driver mount includes `driver/topo/950`. All host mount sources must exist and have the expected file/directory type; `-v` creates a directory for a missing source path.

For automatic UB configuration, set `ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'` in both serving environments. The `/lib/route.conf` mount depends on the CANN version:

- **CANN 9.2.0 and later:** This file is no longer a dependency; omit the mount.
- **CANN 9.1.0 and 9.1.1:** The default UB P/D configuration above uses device-only endpoints and does not require this mount. If you explicitly enable Host UB (`ub_ctp:host`), mount the file unless the driver can provide the routing information through procfs.

If needed, generate the file on the host first (see the [LocalCommRes Configuration Guide][hixl-localcommres]) and add `-v /lib/route.conf:/lib/route.conf:ro`.

For Host RoCE, insert the following options before `-it "$IMAGE" bash` to expose the RDMA devices, provide the HRN5 shared library, and mount the endpoint directory configured by `ascend_local_comm_res_path`:

```bash
--device /dev/infiniband \
--cap-add=NET_ADMIN \
-v /usr/lib64/libhrn5-rdmav34.so:/usr/lib64/libhrn5-rdmav34.so:ro \
-v /etc/hixlep:/etc/hixlep:ro \
```

Both paths in the endpoint-directory mount are configurable: the left side is the host directory containing the endpoint JSON files, and the right side is their directory inside the container. Set `ascend_local_comm_res_path` to the **container-side** directory. For example, `-v /srv/mooncake/endpoints:/opt/mooncake/endpoints:ro` requires `"ascend_local_comm_res_path": "/opt/mooncake/endpoints"`. Keep the `ub_endpoint_npu_<physical_npu_id>.json` filenames unchanged.

- Use the provider library path/version matching the host driver and container RDMA userspace. Mount `/etc/libibverbs.d/hrn5.driver` with `-v /etc/libibverbs.d/hrn5.driver:/etc/libibverbs.d/hrn5.driver:ro` if required by that userspace; this configuration file does not replace the shared library.
- The Host RoCE options above explicitly map `/dev/infiniband` and add `NET_ADMIN` without granting privileged mode. Validate the device and permission requirements for your driver and workload.
- Mounting the `hiroce5` diagnostic tool is **optional**, for example `-v /usr/local/bin/hiroce5:/usr/local/bin/hiroce5:ro` if that is its host path.

## 4. Mooncake Component Preparation

The vLLM-Ascend container images already include a matching Mooncake version. You can use the bundled version directly; **downloading and compiling Mooncake is optional and is only needed for specific workload requirements**. Follow the source-build steps below only if your workload requires a custom Mooncake build, and ensure that it is compatible with the image's vLLM-Ascend and CANN versions.

Mooncake is the serving platform for Kimi, a leading LLM service provided by Moonshot AI. Installation and Compilation Guide: <https://github.com/kvcache-ai/Mooncake?tab=readme-ov-file#build-and-use-binaries>
For an optional source build, first obtain the Mooncake project:

```shell
git clone -b v0.3.9 --depth 1 https://github.com/kvcache-ai/Mooncake.git
```

(Optional) Replace go install URL if the network is poor:

```shell
cd Mooncake
sed -i 's|https://go.dev/dl/|https://golang.google.cn/dl/|g' dependencies.sh
```

Install MPI:

```shell
apt-get install mpich libmpich-dev -y
```

Install the relevant dependencies. The installation of Go is not required.

```shell
bash dependencies.sh -y
```

Compile and install:

```shell
mkdir build
cd build
cmake .. -DUSE_ASCEND_DIRECT=ON
make -j
make install
```

Set environment variables:

**Note:**

- Adjust the Python path according to your specific Python installation
- Ensure `/usr/local/lib` and `/usr/local/lib64` are in your `LD_LIBRARY_PATH`

```shell
export LD_LIBRARY_PATH=/usr/local/lib64/python3.12/site-packages/mooncake:$LD_LIBRARY_PATH
```

## 5. Deployment Configuration Reference

### 5.1 Port Planning

The A3 scripts use `MooncakeConnectorV2` on both sides. In `--kv-transfer-config`,
set `kv_role` to `kv_producer` on P and `kv_consumer` on D. V2 discovers the peer
topology automatically. The model scripts retain the optional `prefill` and `decode` entries.

Starting at `kv_port`, reserve one port per worker and one control port per
DP rank. For Prefill (PP2, PCP8, TP2), reserve `30000–30032` across P0 and
P1. For Decode (DP16, TP2), reserve `30100–30147` across D0 and D1.
Keep port `12321` free on P0 for the Prefill master and on D0 for DP RPC.

#### Choosing kv_port

On Ascend NPU, Mooncake uses AscendDirectTransport for RDMA data transfer, which randomly allocates ports within range `[20000, 20000 + npu_per_node × 1000)`. If `kv_port` overlaps with this range, intermittent port conflicts may occur. To avoid this, configure `kv_port` according to the table below:

| NPUs per Node | Reserved Port Range | Recommended kv_port |
|---------------|---------------------|---------------------|
| 8             | 20000 - 27999       | >= 28000            |
| 16            | 20000 - 35999       | >= 36000            |

!!! warning

    If you occasionally see `zmq.error.ZMQError: Address already in use` during startup, it may be caused by kv_port conflicting with randomly allocated AscendDirectTransport ports. Increase your kv_port value to avoid the reserved range.

### 5.2 Timeouts and KV Leases

#### 5.2.1 Pull (default) {: #mooncakeconnectorv2-kv-leases}

In Pull mode, `MooncakeConnectorV2` retains producer KV
blocks with an initial 120-second lease. While a request is waiting on D or its
KV transfer is in progress, a dedicated connector thread on D
sends batched heartbeats every 20 seconds. Each
heartbeat extends the deadline to the later of the existing deadline and
80 seconds after receipt on P. Heartbeats do not depend on scheduler steps or
model forward completion. P releases the blocks after aggregated transfer
completion, or when the lease expires without renewal.

Registration starts when the scheduler calls `on_new_request()`, before KV
allocation. Once registered, requests keep renewing while waiting for scheduling
or model execution. Requests still waiting in EngineCore's input queue before
scheduler admission are not tracked and remain subject to the initial P lease.

Set `kv_lease_duration` to the same integer value on P and D (at least 6 seconds).
P includes its configured duration as `remote_kv_lease_duration` in the returned
`kv_transfer_params`. On the first request with remote KV from each P, D
validates this value before registering heartbeats or starting a KV read and
caches the successful result for **600 seconds (10 minutes)** using a monotonic
clock, with a limit of **1024 P endpoints** per D scheduler. Cache hits do not
extend this lifetime. Expired results are not reused; entries are reclaimed
lazily on cache writes or shutdown, without a background cleanup thread. At
capacity, the least recently used entry is evicted. An expired or evicted
endpoint is validated again on its next request. These are internal cache
constants, independent of the KV lease duration and heartbeat interval.
Within this lifetime, subsequent requests reuse the result while P's
endpoint, engine ID, and advertised duration remain unchanged. A new P instance
or a changed duration triggers validation again, including when a restarted P
reuses an explicitly configured engine ID. A missing, invalid, or different
duration raises a configuration error and is not cached. Validation happens on
request admission, not at service startup. The error propagates to
EngineCore and can terminate D; correct the configuration and restart D before
retrying. Proxies must preserve this field when forwarding `kv_transfer_params`;
upgrade P before D.
The heartbeat interval is `duration // 6` and the renewal window is
`duration * 2 // 3`. For example, add this configuration
to each side's existing `--kv-transfer-config`:

```json
{
  "kv_connector_extra_config": {
    "kv_lease_duration": 120
  }
}
```

Pull always uses heartbeats. `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT` has no
effect on Pull leases.

An aborted request with an in-flight read keeps its lease until worker
completion is reported. If the entire D process stops running or the control
network is disconnected, heartbeats stop and the lease expires. Heartbeats
do not replace transport completion or cancellation synchronization.

#### 5.2.2 Layerwise Push

`VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT` (default 480 seconds) limits how long
P waits for sends and D waits for completion notifications. Push does not
use `kv_lease_duration`.

!!! note "Existing V1 deployments"

    `MooncakeConnectorV1` uses `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT` on P
    to release KV blocks if D does not report completion.

#### 5.2.3 Mooncake V2 Transfer Configuration

Set these options in `kv_connector_extra_config`. Pull uses the decoder's
transfer pool; Push uses the prefiller's sending pool.

| Option | Default | Behavior |
| --- | --- | --- |
| `pull_transfer_mode` | `"request"` | Pull only: submit and complete each request independently. Use `"batch"` to aggregate READs and wait for the whole producer-engine batch. |
| `transfer_max_workers` | Pull: `32`, Push: `64` | Positive integer controlling the transfer pool size per worker: D-side READs for Pull, P-side sends for Push. Booleans and strings are rejected. |
| `qos_priority` | Unset | Set the transfer initiator's QoS to an integer from 0 to 7. See [QoS Configuration](#qos-configuration). |

```json
{"kv_connector_extra_config": {"pull_transfer_mode": "request", "transfer_max_workers": 32}}
```

For Push, set `transfer_max_workers` on the producer. The peer requires no
matching setting. Both Pull modes prepare addresses and
execute READs in the transfer pool, and wait for submitted READs to finish before
reporting a failed receive. Request mode avoids the batch completion barrier but
can increase READ call overhead; compare both modes under the same workload.

### 5.3 QoS Configuration {: #qos-configuration}

Set `qos_priority` in the transfer initiator's `kv_connector_extra_config`.
Accepted values are integers in **[0, 7]**
(booleans are excluded). Values **5-7** emit a warning to verify that the
transfer backend and switch are configured for that priority.

With the HIXL Client/Server transport, the endpoint initiating the connection
supplies the channel QoS. The peer creates its corresponding channel using
that received value:

| Transfer mode | Initiator | Operation | QoS configuration used |
| :--- | :--- | :--- | :--- |
| Pull | Decoder (D) | READ KV from the prefiller | D-side `qos_priority` |
| Push | Prefiller (P) | WRITE KV to the decoder | P-side `qos_priority` |

Although KV data flows from P to D in both modes, pull uses D's QoS and push
uses P's QoS. Configuring only the passive endpoint does not override the
initiator's channel QoS. Both endpoints support the option, but the effective
value for a connection comes from its initiator.

For example, set QoS on D for the A3 Pull deployment.

```json
{
  "kv_connector": "MooncakeConnectorV2",
  "kv_role": "kv_consumer",
  "kv_port": 30100,
  "kv_connector_extra_config": {"qos_priority": 1}
}
```

No manual QoS environment export is required. Before initializing the transfer
engine, the connector merges an explicitly configured QoS into the literal top-level JSON key
`"comm_resource_config.qos"` in `ASCEND_GLOBAL_RESOURCE_CONFIG`, creating the
environment variable if absent. Other resource settings and the `store`
configuration are preserved. If `qos_priority` is omitted, the connector
leaves the environment as configured. When `qos_priority` is set, invalid QoS
values or malformed resource JSON fail before the environment is modified.

The `Injected comm_resource_config.qos=...` log confirms that the local
environment configuration was written successfully. It does not by itself
prove that this value was used for a transfer channel. In pull mode, a passive
P-side HIXL server may not print a local QoS parsing log; in push mode, the
same applies to the passive D side. Check the initiator's configuration and
HIXL channel logs to verify the channel QoS.

With `MultiConnector`, set `qos_priority` in the Mooncake P/D child connector's
`kv_connector_extra_config`. P/D injection only updates the top-level QoS key;
it does not configure or validate pooling backends or modify their `store`
settings. Restart the serving processes after changing P/D QoS.

### 5.4 Launcher Options

Only D0 and D1 use the external DP launcher. On each Decode node, put
[launch_online_dp.py](https://github.com/vllm-project/vllm-ascend/blob/main/examples/external_online_dp/launch_online_dp.py)
and [run_dp_template.sh](https://github.com/vllm-project/vllm-ascend/blob/main/examples/external_online_dp/run_dp_template.sh)
in the same directory. Replace the generic template with the [Decode script](#a3-decode)
before starting the launcher. P0 and P1 run `run_p_node0.sh` and `run_p_node1.sh`, respectively.

The launcher starts one Bash process per local DP rank. It passes nine
positional arguments to `./run_dp_template.sh` by default. Use `--template PATH` to select
a different script.

| Launcher option | Template argument | A3 Decode value |
| --- | --- | --- |
| Computed device IDs | `$1` | `0,1` through `14,15` on each node |
| `--vllm-start-port` | `$2` | `8000` plus the local rank |
| `--dp-size` | `$3` | `16` across both nodes |
| `--dp-rank-start` | `$4` | Start at `0` on D0 and `8` on D1, then add the local rank |
| `--dp-address` | `$5` | D0's IP on both nodes |
| `--dp-rpc-port` | `$6` | `12321` on both nodes |
| `--tp-size` | `$7` | `2` devices per rank |
| `--pcp-size` | `$8` | `1` |
| `--pp-size` | `$9` | `1` (default, unused by this template) |
| `--dp-size-local` | Number of template invocations | `8` on each node |

The launcher checks parallel sizes, the local rank range and the template path.
Check that devices and ports are available and that the two nodes cover all
16 ranks without overlap.

#### Manual launch of external DP ranks

!!! note

    If you skip the launcher and template above, run one `vllm serve` command
    per external DP rank. For ranks on the same node, follow the
    [upstream vLLM guidance](https://docs.vllm.ai/en/stable/serving/data_parallel_deployment/#external-load-balancing).

    > assign each process a disjoint device set with `CUDA_VISIBLE_DEVICES` or
    > `--device-ids`; devices are not partitioned automatically between processes.

    On Ascend, the visibility variable is `ASCEND_RT_VISIBLE_DEVICES`.

    For example, with two TP2 ranks on one node, both `vllm serve`
    processes can inherit `ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15`.
    Give each process only its own device IDs.

    - Rank 0: `--device-ids 8,9`
    - Rank 1: `--device-ids 0,1`

## 6. Start Prefiller and Decoder

### 6.1 A3 (DeepSeek-V4-Pro, 1P1D)

Use the same `DeepSeek-V4-Pro-0813-w4a8` checkpoint on all four nodes.
It includes the DSpark draft weights. Both scripts use Model Runner V2 and
five DSpark speculative tokens. Replace the model path, IP addresses, and network interface names below with your environment's values.

- **Non-layerwise (Pull, default)**. Use the scripts below as written. D reads KV after P finishes prefill.
- **Layerwise (Push, experimental)**. For long prompts, Push can overlap KV transfer with prefill. On supported configurations, set `"use_layerwise": true` in the existing `kv_connector_extra_config` on both sides and use the Layerwise [proxy](#7-example-proxy-for-deployment).

#### 6.1.1 Prefill on P0 and P1

1. `run_p_node0.sh` on the master node:

    ```bash
    #!/usr/bin/env bash
    # nic_name is the network interface that owns local_ip on the current node.
    nic_name="xxx"
    local_ip="xxx"

    # node0_ip must be the local_ip of the master node of this instance.
    node0_ip="xxxx"

    export HCCL_IF_IP="$local_ip"
    export GLOO_SOCKET_IFNAME="$nic_name"
    export TP_SOCKET_IFNAME="$nic_name"
    export HCCL_SOCKET_IFNAME="$nic_name"
    export VLLM_USE_V2_MODEL_RUNNER=1
    export HCCL_OP_EXPANSION_MODE="AIV"
    export HCCL_BUFFSIZE=1024
    export HCCL_CONNECT_TIMEOUT=1200
    export HCCL_EXEC_TIMEOUT=3600
    export VLLM_RPC_TIMEOUT=3600000
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export VLLM_PP_LAYER_PARTITION="32,29"

    vllm serve /path/to/DeepSeek-V4-Pro-0813-w4a8 \
        --tensor-parallel-size 2 \
        --prefill-context-parallel-size 8 \
        --host 0.0.0.0 \
        --port $1 \
        --nnodes 2 \
        --node-rank 0 \
        --master-addr $node0_ip \
        --master-port 12321 \
        --data-parallel-size 1 \
        --pipeline-parallel-size 2 \
        --decode-context-parallel-size 1 \
        --served-model-name dsv4 \
        --enable-expert-parallel \
        --max-model-len 150000 \
        --max-num-batched-tokens 4096 \
        --max-num-seqs 16 \
        --block-size 32 \
        --gpu-memory-utilization 0.92 \
        --enable-chunked-prefill \
        --no-disable-hybrid-kv-cache-manager \
        --enable-prefix-caching \
        --enforce-eager \
        --quantization ascend \
        --tokenizer-mode deepseek_v4 \
        --attention_config.indexer_kv_dtype int8 \
        --tool-call-parser deepseek_v4 \
        --enable-auto-tool-choice \
        --reasoning-parser deepseek_v4 \
        --trust-remote-code \
        --seed 1024 \
        --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
        --speculative-config '{"method":"dspark","num_speculative_tokens":5,"enforce_eager":true}' \
        --additional-config '{"enable_cpu_binding":true,"enable_flashcomm1":true,"enable_fused_mc2":1}' \
        --kv-transfer-config \
        '{
          "kv_connector": "MooncakeConnectorV2",
          "kv_role": "kv_producer",
          "kv_port": 30000,
          "kv_connector_extra_config": {
            "prefill": {"dp_size": 1, "tp_size": 2, "pp_size": 2, "pcp_size": 8},
            "decode": {"dp_size": 16, "tp_size": 2, "pp_size": 1, "pcp_size": 1}
          }
        }'
    ```

2. `run_p_node1.sh` on the worker node: use the same content as `run_p_node0.sh` with these changes: set `local_ip` to the IP of this node, keep `node0_ip` as the master node's service IP, change `--node-rank` to `1`, and append `--headless` to `vllm serve` so that this node runs only its PP stage without starting an API server.

#### 6.1.2 Decode on D0 and D1 {: #a3-decode}

Prepare `run_dp_template.sh` on both Decode nodes, in the same directory as [launch_online_dp.py](#54-launcher-options).

Set `local_ip` and `nic_name` separately on each node. The launcher supplies the visible devices, service port, and parallel parameters.

```shell
local_ip="xx.xx.xx.x"
nic_name="xxxx" # NIC that owns local_ip

export HCCL_IF_IP="$local_ip"
export GLOO_SOCKET_IFNAME="$nic_name"
export TP_SOCKET_IFNAME="$nic_name"
export HCCL_SOCKET_IFNAME="$nic_name"
export ASCEND_RT_VISIBLE_DEVICES="$1"
export SERVICE_PORT="$2"
export DP_SIZE="$3"
export DP_RANK="$4"
export DP_MASTER_IP="$5"
export DP_RPC_PORT="$6"
export TP_SIZE="$7"
export PCP_SIZE="$8"
export VLLM_USE_V2_MODEL_RUNNER=1
export HCCL_OP_EXPANSION_MODE="AIV"
export HCCL_BUFFSIZE=1800
export HCCL_CONNECT_TIMEOUT=1200
export HCCL_EXEC_TIMEOUT=3600
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

vllm serve /path/to/DeepSeek-V4-Pro-0813-w4a8 \
    --host 0.0.0.0 \
    --port "$SERVICE_PORT" \
    --data-parallel-address "$DP_MASTER_IP" \
    --data-parallel-rpc-port "$DP_RPC_PORT" \
    --data-parallel-size "$DP_SIZE" \
    --data-parallel-rank "$DP_RANK" \
    --tensor-parallel-size "$TP_SIZE" \
    --prefill-context-parallel-size "$PCP_SIZE" \
    --decode-context-parallel-size 1 \
    --served-model-name dsv4 \
    --enable-expert-parallel \
    --max-model-len 150000 \
    --max-num-batched-tokens 180 \
    --max-num-seqs 30 \
    --block-size 32 \
    --gpu-memory-utilization 0.95 \
    --enable-chunked-prefill \
    --no-disable-hybrid-kv-cache-manager \
    --no-enable-prefix-caching \
    --async-scheduling \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --quantization ascend \
    --tokenizer-mode deepseek_v4 \
    --attention_config.indexer_kv_dtype int8 \
    --tool-call-parser deepseek_v4 \
    --enable-auto-tool-choice \
    --reasoning-parser deepseek_v4 \
    --trust-remote-code \
    --seed 1024 \
    --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
    --speculative-config '{"method":"dspark","num_speculative_tokens":5}' \
    --additional-config '{"enable_cpu_binding":true,"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false},"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}' \
    --kv-transfer-config \
    '{
      "kv_connector": "MooncakeConnectorV2",
      "kv_role": "kv_consumer",
      "kv_port": 30100,
      "kv_connector_extra_config": {
        "prefill": {"dp_size": 1, "tp_size": 2, "pp_size": 2, "pcp_size": 8},
        "decode": {"dp_size": 16, "tp_size": 2, "pp_size": 1, "pcp_size": 1}
      }
    }'
```

#### 6.1.3 Start the service {: #start-the-service}

Start the service in separate terminals on the corresponding machines. Start the Prefill master node before its worker node. Replace `xx.xx.xx.3` with D0's service IP in both Decode commands.

1. Prefill master node

    ```shell
    bash run_p_node0.sh 8000
    ```

2. Prefill worker node: headless

    ```shell
    bash run_p_node1.sh 8000
    ```

3. Decode node 0

    ```shell
    python launch_online_dp.py --dp-size 16 --tp-size 2 --pcp-size 1 --dp-size-local 8 --dp-rank-start 0 --dp-address xx.xx.xx.3 --dp-rpc-port 12321 --vllm-start-port 8000
    ```

4. Decode node 1

    ```shell
    python launch_online_dp.py --dp-size 16 --tp-size 2 --pcp-size 1 --dp-size-local 8 --dp-rank-start 8 --dp-address xx.xx.xx.3 --dp-rpc-port 12321 --vllm-start-port 8000
    ```

Wait for `GET /v1/models` to return `dsv4` on P0 port `8000` and on ports
`8000–8007` of both D0 and D1. Then [start the proxy](#7-example-proxy-for-deployment).

### 6.2 D2RH Deployment on Atlas 850E SuperPoD (Air-Cooled) (UBoE) {: #d2rh-deployment-on-atlas-850e-superpod-air-cooled-uboe}

**Validation scope:** D2RH has only been validated with the Atlas 850E SuperPoD (Air-Cooled)
UBoE configuration shown below, using DeepSeek-V4-Flash. Other hardware,
network types, and deployment configurations have not been validated.

D2RH stages KV cache in the Decode node's host memory before loading it into
HBM. See the [D2RH workflow](../../developer_guide/Design_Documents/disaggregated_prefill.md#mooncake-d2rh-connector)
for the transfer sequence and cache-hit behavior.

**Memory limitation:** D2RH currently registers a pinned host KV cache on each
Decode worker with the same capacity as its device KV cache, plus alignment
overhead. This mirrors the KV cache, not the device's total HBM capacity.
Ensure that available host RAM and container memory limits cover the combined
allocation of all local Decode ranks, with headroom for model loading and other
process memory.

**1. Start P and D in separate terminals on their respective nodes.**

Replace the example IPs, interface names, and model paths with your deployment
values. Run each script on its corresponding node.

On P:

```shell
unset ftp_proxy
unset https_proxy
unset http_proxy
unset FTP_PROXY HTTPS_PROXY HTTP_PROXY
unset HCCL_INTRA_ROCE_ENABLE

nic_name="eth0" # change to your own NIC name
local_ip=192.0.2.10 # change to your own IP

export HCCL_IF_IP="$local_ip"
export GLOO_SOCKET_IFNAME="$nic_name"
export TP_SOCKET_IFNAME="$nic_name"
export HCCL_ALGO=level0:fullmesh
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=204
export HCCL_CONNECT_TIMEOUT=120
export HCCL_BUFFSIZE=512
export LD_LIBRARY_PATH="/usr/local/lib:${LD_LIBRARY_PATH:-}"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["uboe:device"]}'

# Ensure the model path matches the directory recorded during download
vllm serve /path/to/DeepSeek-V4-Flash-0731-w4a4c8 \
    --host "$local_ip" \
    --port 8100 \
    --served-model-name dsv4 \
    --data-parallel-size 4 \
    --data-parallel-address "$local_ip" \
    --data-parallel-rpc-port 12321 \
    --tensor-parallel-size 1 \
    --pipeline-parallel-size 1 \
    --enable-expert-parallel \
    --gpu-memory-utilization 0.9 \
    --max-model-len 133120 \
    --max-num-batched-tokens 8192 \
    --max-num-seqs 32 \
    --block-size 32 \
    --enable-prefix-caching \
    --no-disable-hybrid-kv-cache-manager \
    --api-server-count 1 \
    --async-scheduling \
    --tokenizer-mode deepseek_v4 \
    --tool-call-parser deepseek_v4 \
    --enable-auto-tool-choice \
    --reasoning-parser deepseek_v4 \
    --trust-remote-code \
    --quantization ascend \
    --attention_config.indexer_kv_dtype fp8 \
    --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
    --speculative-config '{"method":"dspark","num_speculative_tokens":5,"enforce_eager":true}' \
    --enforce-eager \
    --kv-transfer-config \
    '{
        "kv_connector": "MooncakeD2RHConnectorV1",
        "kv_role": "kv_producer",
        "kv_port": "36010",
        "kv_connector_extra_config": {
            "prefill": {
                "dp_size": 4,
                "tp_size": 1
            },
            "decode": {
                "dp_size": 4,
                "tp_size": 1
            }
        }
    }' \
    --additional-config '{
        "enable_cpu_binding": true,
        "enable_shared_expert_dp": true,
        "multistream_overlap_shared_expert": true,
        "enable_flashcomm1": false
    }'
```

On D:

```shell
unset ftp_proxy
unset https_proxy
unset http_proxy
unset FTP_PROXY HTTPS_PROXY HTTP_PROXY
unset HCCL_INTRA_ROCE_ENABLE

nic_name="eth0" # change to your own NIC name
local_ip=192.0.2.20 # change to your own IP

export HCCL_IF_IP="$local_ip"
export GLOO_SOCKET_IFNAME="$nic_name"
export TP_SOCKET_IFNAME="$nic_name"
export HCCL_ALGO=level0:fullmesh
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=204
export HCCL_CONNECT_TIMEOUT=120
export HCCL_BUFFSIZE=512
export LD_LIBRARY_PATH="/usr/local/lib:${LD_LIBRARY_PATH:-}"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["uboe:device"]}'

# Ensure the model path matches the directory recorded during download
vllm serve /path/to/DeepSeek-V4-Flash-0731-w4a4c8 \
    --host "$local_ip" \
    --port 8200 \
    --served-model-name dsv4 \
    --data-parallel-size 4 \
    --data-parallel-address "$local_ip" \
    --data-parallel-rpc-port 12322 \
    --tensor-parallel-size 1 \
    --pipeline-parallel-size 1 \
    --enable-expert-parallel \
    --gpu-memory-utilization 0.9 \
    --max-model-len 133120 \
    --max-num-batched-tokens 1024 \
    --max-num-seqs 32 \
    --block-size 32 \
    --enable-prefix-caching \
    --no-disable-hybrid-kv-cache-manager \
    --api-server-count 1 \
    --async-scheduling \
    --tokenizer-mode deepseek_v4 \
    --tool-call-parser deepseek_v4 \
    --enable-auto-tool-choice \
    --reasoning-parser deepseek_v4 \
    --trust-remote-code \
    --quantization ascend \
    --attention_config.indexer_kv_dtype fp8 \
    --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
    --speculative-config '{"method":"dspark","num_speculative_tokens":5,"enforce_eager":true}' \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --kv-transfer-config \
    '{
        "kv_connector": "MooncakeD2RHConnectorV1",
        "kv_role": "kv_consumer",
        "kv_port": "36020",
        "kv_connector_extra_config": {
            "d2rh_zmq_port": 38100,
            "d2rh_scheduler_ready_port": 38200,
            "prefill": {
                "dp_size": 4,
                "tp_size": 1
            },
            "decode": {
                "dp_size": 4,
                "tp_size": 1
            }
        }
    }' \
    --additional-config '{
        "enable_cpu_binding": true,
        "enable_shared_expert_dp": true,
        "multistream_overlap_shared_expert": true,
        "enable_flashcomm1": false
    }'
```

The scripts enable prefix caching on both sides, keep the hybrid KV cache
manager enabled, and set
`ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["uboe:device"]}'`.
They use FP8 indexer cache on Atlas 850E SuperPoD (Air-Cooled), not the INT8 indexer setting from the
A2/A3 examples; see the [W4A4C8 FAQ](../models/DeepSeek-V4-Flash.md#q-how-do-the-w4a4c8-ultra-low-bit-quantized-weights-preserve-accuracy).
P uses eager execution and D uses `FULL_DECODE_ONLY` graphs.

The context limit is 133120 tokens, enough for 128k input plus 1k output, including
any prompt-template tokens within that limit.
Adjust `--gpu-memory-utilization` directly if needed.
Reducing it reduces available KV capacity and can reduce D's staging allocation;
recheck both host memory and maximum request capacity after changing it.

HTTP ports are 8100 (P) and 8200 (D); DP RPC ports are 12321 and 12322, and
`kv_port` bases are 36010 and 36020. The Decode script explicitly sets two
additional TCP/ZMQ control-port bases in `kv_connector_extra_config`:

- `d2rh_zmq_port` (default: `38100`): Each D worker listens for `START_PULL`
  requests from its local scheduler. These requests trigger staging of the
  required KV cache into D host memory, reusing valid host-cache entries when
  available. This port carries control messages, not the KV data itself.
- `d2rh_scheduler_ready_port` (default: `38200`): Each D scheduler listens for
  worker notifications that host staging is ready. Once the required workers
  report readiness, the request can proceed to device-block allocation and
  H2D loading. This notification does not mean that H2D or decoding has finished.

These are base ports, not single ports shared by all ranks. For this
DP4/TP1/PP1 deployment, D uses `38100-38103` for pull requests and
`38200-38203` for scheduler-ready notifications, with one port per DP rank in
each range. Other parallelism layouts introduce additional rank offsets;
reserve the full ranges for the deployment. Both settings are D-side controls
and do not need to be duplicated in the P script.

These ports are independent of `kv_port`, which is still used for Mooncake
handshake metadata and transfer-completion signaling. Changing `kv_port` does
not change either D2RH control-port base. Mooncake TransferEngine RPC and
UBoE/HCCL communication also have separate network requirements.

For multiple D instances sharing a host network, assign non-overlapping ranges
to both settings and avoid conflicts with HTTP, DP RPC, `kv_port`, and other
services. For example, a second DP4/TP1/PP1 instance can use bases `39100` and
`39200` if `39100-39103` and `39200-39203` are free. Configure the bases once in
that instance's D launch command; rank offsets are added automatically. Ensure
that D schedulers and workers can reach the bound D-node IP and these TCP ports.

**2. Check both services, then start the proxy.**

On a host that can reach both nodes, from the repository root:

```shell
unset http_proxy https_proxy ftp_proxy HTTP_PROXY HTTPS_PROXY FTP_PROXY
export P_IP=192.0.2.10
export D_IP=192.0.2.20
curl --fail "http://${P_IP}:8100/health"
curl --fail "http://${D_IP}:8200/health"
python examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
    --host 0.0.0.0 --port 9000 \
    --prefiller-hosts "$P_IP" --prefiller-ports 8100 \
    --decoder-hosts "$D_IP" --decoder-ports 8200
```

The proxy points at each node's single API endpoint; the server distributes
requests across its local DP ranks. Do not also run `launch_online_dp.py` for
this example. Keep these unauthenticated example endpoints on a trusted network.

## 7. Example Proxy for Deployment {: #7-example-proxy-for-deployment}

For the four-node A3 deployment, run the proxy on P0 in a separate terminal.
Register P0 once and all 16 Decode endpoints. P1 runs headless.
Copy the script for your transfer mode to P0 and install `fastapi`, `httpx`,
`regex` and `uvicorn`.

- **Non-layerwise (Pull)**. [load_balance_proxy_server_example.py](https://github.com/vllm-project/vllm-ascend/blob/main/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py) sends the request to P first, then forwards the KV transfer metadata to D.
- **Layerwise (Push)**. [load_balance_proxy_layerwise_server_example.py](https://github.com/vllm-project/vllm-ascend/blob/main/examples/disaggregated_prefill_v1/load_balance_proxy_layerwise_server_example.py) contacts D first so it can reserve blocks before P sends KV.

In layerwise multi-worker mode, clients use `--port`, while D nodes send callbacks
directly to the owning worker on ports `--port + 1` through `--port + --workers`.
For example, `--port 1999 --workers 4` requires port `1999` for clients and ports
`2000`–`2003` reachable from D nodes. All five ports must be free on the proxy
host, including when P/D services run on the same host. The highest callback port
must not exceed `65535`. With `--workers 1`, callbacks use `--port` and no additional
ports are needed. The proxy supplies the callback URL to D automatically.

!!! warning "Proxy API compatibility"

    Both example proxies expose generation routes for `POST /v1/completions` and
    `POST /v1/chat/completions` only. Neither supports the OpenAI Responses API
    (`POST /v1/responses`) nor the Anthropic Messages API (`POST /v1/messages`).
    These unsupported routes return HTTP 404; the proxies do not forward them
    to the backend or translate their request and response formats.

    Backend vLLM support for these APIs does not make them available through the
    proxies. Configure clients to use Completions or Chat Completions; changing
    only the base URL of a Responses or Messages client is insufficient.
    The `messages` field in a Chat Completions request is distinct from the
    unsupported `/v1/messages` endpoint.

=== "Non-layerwise"

    ```shell
    P0_IP=192.0.0.1
    D0_IP=192.0.0.3
    D1_IP=192.0.0.4

    python3 load_balance_proxy_server_example.py \
        --host "$P0_IP" --port 1999 --workers 4 \
        --prefiller-hosts "$P0_IP" --prefiller-ports 8000 \
        --decoder-hosts \
            "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" \
            "$D1_IP" "$D1_IP" "$D1_IP" "$D1_IP" "$D1_IP" "$D1_IP" "$D1_IP" "$D1_IP" \
        --decoder-ports {8000..8007} {8000..8007}
    ```

=== "Layerwise"

    ```shell
    P0_IP=192.0.0.1
    D0_IP=192.0.0.3
    D1_IP=192.0.0.4

    python3 load_balance_proxy_layerwise_server_example.py \
        --host "$P0_IP" --port 1999 --workers 4 \
        --prefiller-hosts "$P0_IP" --prefiller-ports 8000 \
        --decoder-hosts \
            "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" \
            "$D1_IP" "$D1_IP" "$D1_IP" "$D1_IP" "$D1_IP" "$D1_IP" "$D1_IP" "$D1_IP" \
        --decoder-ports {8000..8007} {8000..8007}
    ```

Both proxies share the following backend options.

| Parameter | Applies to | Default | Example value | Meaning and constraints |
| --- | --- | --- | --- | --- |
| `--port` | Both | `9000` | `1999` | Proxy listen port. Must be free, reachable, and between `1` and `65535`. Layerwise defaults reserve `9000`–`9004`. |
| `--host` | Both | `localhost` | `192.0.0.1` | Proxy listen address. Layerwise mode requires a non-wildcard address reachable by D nodes. |
| `--workers` | Both | `4` | `4` | Number of request-handling worker processes. Set to `1` for single-worker mode. |
| `--prefiller-hosts` | Both | `localhost` | `192.0.0.1` | P-instance hosts. Count must equal the number of `--prefiller-ports`. |
| `--prefiller-ports` | Both | `8001` | `8000` | P-instance ports. Each host-port pair must be unique and reachable. |
| `--decoder-hosts` | Both | `localhost` | Eight `192.0.0.3`, then eight `192.0.0.4` | D-instance hosts. Count must equal the number of `--decoder-ports`. |
| `--decoder-ports` | Both | `8002` | `8000`-`8007` for each D host | D-instance ports. Each host-port pair must be unique and reachable. |

!!! note

    The proxy scripts validate that each host list has the same length as its corresponding port list.

## 8. Performance Testing

We recommend using the [aisbench](https://github.com/AISBench/benchmark) tool to assess performance. Execute the following commands to install aisbench.

```shell
git clone https://github.com/AISBench/benchmark.git
cd benchmark/
pip3 install -e ./
```

You need to cancel the HTTP proxy before assessing performance, as following:

```shell
# unset proxy
unset http_proxy
unset https_proxy
```

- You can place your datasets in the dir: `benchmark/ais_bench/datasets`.
- You can change the configuration in the dir: `benchmark/ais_bench/benchmark/configs/models/vllm_api`. Take the `vllm_api_stream_chat.py` for example

```python
models = [
    dict(
        attr="service",
        type=VLLMCustomAPIChatStream,
        abbr='vllm-api-stream-chat',
        path="/root/.cache/DeepSeek-V4-Pro-0813-w4a8",
        model="dsv4",
        request_rate = 14,
        retry = 2,
        host_ip = "192.0.0.1", # Proxy service host IP
        host_port = 1999,  # A3 example proxy port
        max_out_len = 10,
        batch_size=768,
        trust_remote_code=True,
        generation_kwargs = dict(
            temperature = 0,
            seed = 1024,
            ignore_eos=False,
        )
    )
]
```

- Take gsm8k dataset for example, execute the following commands to assess performance.

```shell
ais_bench --models vllm_api_stream_chat --datasets gsm8k_gen_0_shot_cot_str_perf  --debug  --mode perf
```

- For more details for commands and parameters for AISBench, refer to [aisbench](https://github.com/AISBench/benchmark).

## 9. Verify the Deployment

Send a request to the A3 proxy on P0. For the D2RH example, use the proxy host and port `9000`.

```shell
curl -i http://192.0.0.1:1999/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "dsv4",
        "prompt": "Who are you?",
        "max_tokens": 100,
        "temperature": 0
    }'
```

Expect HTTP `200` and a JSON response with nonempty `choices[0].text`.
For A3 Pull, check the D log for `KV cache transfer for requests` with the
request ID, byte count and `remote_session_id`.

## 10. FAQ

For fault isolation, timeout ordering, error codes, and profiling across KV Cache Pool and PD connectors, see [KV Cache Pool Troubleshooting](../../developer_guide/performance_and_debug/kv_cache_pool_troubleshooting.md).

### 10.1. Prefiller nodes need to warmup

Since the computation of some NPU operators requires several rounds of warm-up to achieve best performance, we recommend preheating the service with some requests before conducting performance tests to achieve the best end-to-end throughput.

### 10.2. Network interface selection for multi-node deployments {: #2-gloo}

Depending on the hardware and cluster network configuration, a node may have both a management interface for administration (for example, 1 Gbit/s) and a high-speed interface for traffic between nodes (for example, 100 Gbit/s). In the launch examples, some components use `nic_name` to select an interface for cross-node TCP connections. If bandwidth limits these connections, try setting `nic_name` to a higher-bandwidth interface and compare performance under the same workload.

Run the following command inside the service container to list the interfaces it can see and their IP addresses.

```bash
ip -br addr
```

Set `nic_name` to the name of a listed interface that can reach the other nodes in the deployment.

To check the link speed, run the following command on the host. Replace `<physical-interface>` with the name of the physical interface.

```bash
ethtool <physical-interface>
```

Check `Speed` in the output. For example, `100000Mb/s` means 100 Gbit/s.
