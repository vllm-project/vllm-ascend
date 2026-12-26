# Prefill-Decode Disaggregation (DeepSeek)

## 1. Introduction

vLLM-Ascend now supports prefill-decode (PD) disaggregation with EP (Expert Parallelism) options. This guide takes one-by-one steps to verify these features with constrained resources.

Take the DeepSeek-r1-w8a8 model as an example, use 4 Atlas 800T A3 servers to deploy the "2P1D" architecture. Assume the IP of the prefiller server is 192.0.0.1 (prefill 1) and 192.0.0.2 (prefill 2), and the decoder servers are 192.0.0.3 (decoder 1) and 192.0.0.4 (decoder 2). On each server, use 8 NPUs and 16 chips to deploy one service instance.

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

Start a Docker container on each node. The commands need [Ascend Docker Runtime](../../getting_started/installation.md#installation-ascend-docker-runtime) on the host: it selects the NPUs, so the A3 example below asks for the 16 devices of the deployment above with `ASCEND_VISIBLE_DEVICES=0-15`.

```bash
# Update the vllm-ascend image
export IMAGE=m.daocloud.io/quay.io/ascend/vllm-ascend:{{ vllm_ascend_version }}
export NAME=vllm-ascend

# Run the container using the defined variables
# Note: If you are running bridge network with Docker, please expose available ports for multiple nodes communication in advance.
docker run --rm \
--name $NAME \
--net=host \
--shm-size=1g \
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

Read this section before starting any service. It collects the topology, port, connector and timeout decisions that the launch commands in Section 6 depend on.

### 5.1 Port Planning

Please note that each P/D node will occupy ports ranging from `kv_port` to `kv_port + num_chips` to initialize socket listeners. To avoid any issues, port conflicts should be prevented.

#### Choosing kv_port

On Ascend NPU, Mooncake uses AscendDirectTransport for RDMA data transfer. Its host listener allocator reserves 100 ports per physical NPU ID starting at base port 20000 (configurable with `MC_ASCEND_BASE_PORT`/`ASCEND_BASE_PORT`), so the ports used on a node fall within range `[20000, 20000 + npu_per_node × 100)`. If `kv_port` overlaps with this range, intermittent port conflicts may occur. To avoid this, configure `kv_port` according to the table below:

| NPUs per Node | Reserved Port Range | Recommended kv_port |
|---------------|---------------------|---------------------|
| 8             | 20000 - 20799       | >= 20800            |
| 16            | 20000 - 21599       | >= 21600            |

!!! warning

    If you occasionally see `zmq.error.ZMQError: Address already in use` during startup, it may be caused by kv_port conflicting with randomly allocated AscendDirectTransport ports. Increase your kv_port value to avoid the reserved range.

### 5.2 Timeouts and KV Leases

#### 5.2.1 MooncakeConnectorV1 timeout

!!! note "Timeout for long sequences or high concurrency"

    The fixed timeout below applies to `MooncakeConnectorV1`. For
    `MooncakeConnectorV2`, use the renewable KV leases described below.

    For long sequences or high concurrency, the default KV-cache release timeout of 480 seconds may be insufficient. Increase it as needed by setting `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT` in the prefiller startup script:

    ```shell
    export VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=1800
    ```

    The value is in seconds: `1800` allows 30 minutes before timeout.

    Increasing this timeout generally does not affect inference accuracy or performance during normal operation. If a decoder (D) node fails while requests still have KV caches on the prefiller (P) node that the decoder has not received, a longer timeout delays releasing those caches. They continue to occupy HBM, reducing the memory available for other requests on the P node until they are released.

#### 5.2.2 MooncakeConnectorV2 KV Leases {: #mooncakeconnectorv2-kv-leases}

`MooncakeConnectorV2` retains producer KV
blocks with an initial 120-second lease. While a request is waiting on D or its
KV transfer is in progress, a
dedicated connector thread sends batched heartbeats every 20 seconds. Each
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

Heartbeats are always enabled for `MooncakeConnectorV2`. `kv_lease_duration`
(default 120 seconds) replaces `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT` for V2;
there is no heartbeat switch or fallback to the former 480-second timeout.
Configure the same duration on P and D, and upgrade P before D.
MooncakeConnectorV1 keeps its existing timeout behavior.

An aborted request with an in-flight read keeps its lease until worker
completion is reported. If the entire D process stops running or the control
network is disconnected, heartbeats stop and the lease expires. Heartbeats
do not replace transport completion or cancellation synchronization.

#### 5.2.3 Mooncake V2 Transfer Configuration

Set these options in `kv_connector_extra_config`. Pull uses the decoder's
transfer pool; Push uses the prefiller's sending pool.

| Option | Default | Behavior |
| --- | --- | --- |
| `pull_transfer_mode` | `"request"` | Pull only: submit and complete each request independently. Use `"batch"` to aggregate READs and wait for the whole producer-engine batch. |
| `transfer_max_workers` | `32` | Positive integer controlling the transfer pool size per worker: D-side READs for Pull, P-side sends for Push. Booleans and strings are rejected. |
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
This option is supported by `MooncakeConnectorV1`, `MooncakeConnectorV2`, `MooncakeHybridConnector`,
and `MooncakeLayerwiseConnector`. Accepted values are integers in **[0, 7]**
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

For example, add `"qos_priority": 1` alongside your existing parallelism settings:

```json
{
  "kv_connector": "MooncakeConnectorV1",
  "kv_role": "kv_consumer",
  "kv_connector_extra_config": {
    "qos_priority": 1,
    "prefill": {"dp_size": 1, "tp_size": 2},
    "decode": {"dp_size": 1, "tp_size": 2}
  }
}
```

Use `kv_producer` for the prefiller and retain the other deployment-specific
fields in your `--kv-transfer-config`.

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

#### launch_online_dp.py

Use `launch_online_dp.py` to launch external DP vLLM servers.
[launch_online_dp.py](https://github.com/vllm-project/vllm-ascend/blob/main/examples/external_online_dp/launch_online_dp.py)

#### run_dp_template.sh

Modify `run_dp_template.sh` on each node.
[run_dp_template.sh](https://github.com/vllm-project/vllm-ascend/blob/main/examples/external_online_dp/run_dp_template.sh)

`launch_online_dp.py` starts `dp-size-local` vLLM instances and passes nine positional arguments to `run_dp_template.sh`. The examples below correspond to [Start the service](#start-the-service).

| Launcher option | Template value | Meaning | Example value | Constraints |
| --- | --- | --- | --- | --- |
| `--dp-size` | `$3` / `--data-parallel-size` | Total DP ranks in the group. | P: `2`; D: `32` | Positive integer; identical within the same group. Total ranks must cover `[0, dp-size)` without overlap. |
| `--tp-size` | `$7` / `--tensor-parallel-size` | NPUs used by each instance. | P: `8`; D: `1` | Positive integer; `dp-size-local * tp-size` must not exceed available NPUs on the node.|
| `--dp-size-local` | Number of template invocations | DP instances on this node. | P: `2`; D: `16` | If set to `-1`, it defaults to `dp-size`. Otherwise, `1 <= dp-size-local <= dp-size`.|
| `--dp-rank-start` | `$4` / `--data-parallel-rank` = `dp-rank-start + i` | First DP rank on this node. | P: `0`; D: `0` or `16` | Non-negative integer; the assigned rank range must be within `dp-size` and not overlap. |
| `--dp-address` | `$5` / `--data-parallel-address` | DP master address. | P: `192.0.0.1` or `192.0.0.2`; D: `192.0.0.3` | The IP address must be reachable and identical within the same DP group. |
| `--dp-rpc-port` | `$6` / `--data-parallel-rpc-port` | DP master RPC port. | `12321` | Free, reachable port; identical within a DP group. |
| `--vllm-start-port` | `$2` / `--port` = `vllm-start-port + i` | First local API port. | `7100`, then `7101`, ... | Consecutive free ports; must match the proxy configuration. |
| Computed by the launcher | `$1` / `ASCEND_RT_VISIBLE_DEVICES` | NPU IDs assigned to each instance. | P: `0,...,7`, `8,...,15`; D: `0` through `15` | IDs must exist and not overlap; non-contiguous IDs require adapting the launcher. |

!!! note

    - The launcher validates only argument types and required options. Check the remaining constraints before deployment.
    - If speculative decoding is enabled, `num_speculative_tokens` should be subject to one of the following conditions:
        1. Hybrid Mamba models (e.g., Qwen-Next and Qwen3.5 series): `num_speculative_tokens` should be equal on P nodes and D nodes.
        2. Other models: `num_speculative_tokens` on P nodes should be 1, and `num_speculative_tokens` on D nodes should be greater or equal to 1.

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

We can run the following scripts to launch a server on the prefiller/decoder node, respectively.

### 6.1 A3 (2P1D)

#### 6.1.1 Layerwise

=== "Prefiller node 1"

    ```shell
    nic_name="eth0"  # network card name
    local_ip="192.0.0.1"
    export HCCL_IF_IP=$local_ip
    export GLOO_SOCKET_IFNAME=$nic_name
    export TP_SOCKET_IFNAME=$nic_name
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export HCCL_BUFFSIZE=256
    export TASK_QUEUE_ENABLE=1
    export HCCL_OP_EXPANSION_MODE="AIV"
    export VLLM_USE_V1=1
    export ASCEND_RT_VISIBLE_DEVICES=$1
    vllm serve /path_to_weight/DeepSeek-r1_w8a8_mtp \
      --host 0.0.0.0 \
      --port $2 \
      --data-parallel-size $3 \
      --data-parallel-rank $4 \
      --data-parallel-address $5 \
      --data-parallel-rpc-port $6 \
      --tensor-parallel-size $7 \
      --enable-expert-parallel \
      --seed 1024 \
      --served-model-name ds_r1 \
      --max-model-len 40000 \
      --max-num-batched-tokens 16384 \
      --max-num-seqs 8 \
      --enforce-eager \
      --trust-remote-code \
      --gpu-memory-utilization 0.9  \
      --quantization ascend \
      --no-enable-prefix-caching \
      --speculative-config '{"num_speculative_tokens": 1, "method":"deepseek_mtp"}' \
      --additional-config '{"enable_shared_expert_dp": true}' \
      --kv-transfer-config \
      '{"kv_connector": "MooncakeLayerwiseConnector",
      "kv_role": "kv_producer",
      "kv_port": "36000",
      "kv_connector_extra_config": {
                "prefill": {
                        "dp_size": 2,
                        "tp_size": 8
                 },
                 "decode": {
                        "dp_size": 32,
                        "tp_size": 1
                 }
          }
      }'
    ```

=== "Prefiller node 2"

    ```shell
    nic_name="eth0"  # network card name
    local_ip="192.0.0.2"
    export HCCL_IF_IP=$local_ip
    export GLOO_SOCKET_IFNAME=$nic_name
    export TP_SOCKET_IFNAME=$nic_name
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export HCCL_BUFFSIZE=256
    export TASK_QUEUE_ENABLE=1
    export HCCL_OP_EXPANSION_MODE="AIV"
    export VLLM_USE_V1=1
    export ASCEND_RT_VISIBLE_DEVICES=$1
    vllm serve /path_to_weight/DeepSeek-r1_w8a8_mtp \
      --host 0.0.0.0 \
      --port $2 \
      --data-parallel-size $3 \
      --data-parallel-rank $4 \
      --data-parallel-address $5 \
      --data-parallel-rpc-port $6 \
      --tensor-parallel-size $7 \
      --enable-expert-parallel \
      --seed 1024 \
      --served-model-name ds_r1 \
      --max-model-len 40000 \
      --max-num-batched-tokens 16384 \
      --max-num-seqs 8 \
      --enforce-eager \
      --trust-remote-code \
      --gpu-memory-utilization 0.9  \
      --quantization ascend \
      --no-enable-prefix-caching \
      --speculative-config '{"num_speculative_tokens": 1, "method":"deepseek_mtp"}' \
      --additional-config '{"enable_shared_expert_dp": true}' \
      --kv-transfer-config \
      '{"kv_connector": "MooncakeLayerwiseConnector",
      "kv_role": "kv_producer",
      "kv_port": "36100",
      "kv_connector_extra_config": {
                "prefill": {
                        "dp_size": 2,
                        "tp_size": 8
                 },
                 "decode": {
                        "dp_size": 32,
                        "tp_size": 1
                 }
          }
      }'
    ```

=== "Decoder node 1"

    ```shell
    nic_name="eth0"  # network card name
    local_ip="192.0.0.3"
    export HCCL_IF_IP=$local_ip
    export GLOO_SOCKET_IFNAME=$nic_name
    export TP_SOCKET_IFNAME=$nic_name
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export HCCL_BUFFSIZE=600
    export TASK_QUEUE_ENABLE=1
    export HCCL_OP_EXPANSION_MODE="AIV"
    export VLLM_USE_V1=1
    export ASCEND_RT_VISIBLE_DEVICES=$1
    vllm serve /path_to_weight/DeepSeek-r1_w8a8_mtp \
      --host 0.0.0.0 \
      --port $2 \
      --data-parallel-size $3 \
      --data-parallel-rank $4 \
      --data-parallel-address $5 \
      --data-parallel-rpc-port $6 \
      --tensor-parallel-size $7 \
      --enable-expert-parallel \
      --seed 1024 \
      --served-model-name ds_r1 \
      --max-model-len 40000 \
      --max-num-batched-tokens 256 \
      --max-num-seqs 40 \
      --trust-remote-code \
      --gpu-memory-utilization 0.94  \
      --quantization ascend \
      --no-enable-prefix-caching \
      --speculative-config '{"num_speculative_tokens": 1, "method":"deepseek_mtp"}' \
      --additional-config '{"recompute_scheduler_enable":true,"multistream_overlap_shared_expert": true,"finegrained_tp_config": {"lmhead_tensor_parallel_size":16}}' \
      --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
      --kv-transfer-config \
      '{"kv_connector": "MooncakeLayerwiseConnector",
      "kv_role": "kv_consumer",
      "kv_port": "36200",
      "kv_connector_extra_config": {
                "prefill": {
                        "dp_size": 2,
                        "tp_size": 8
                 },
                 "decode": {
                        "dp_size": 32,
                        "tp_size": 1
                 }
          }
      }'
    ```

=== "Decoder node 2"

    ```shell
    nic_name="eth0"  # network card name
    local_ip="192.0.0.4"
    export HCCL_IF_IP=$local_ip
    export GLOO_SOCKET_IFNAME=$nic_name
    export TP_SOCKET_IFNAME=$nic_name
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export HCCL_BUFFSIZE=600
    export TASK_QUEUE_ENABLE=1
    export HCCL_OP_EXPANSION_MODE="AIV"
    export VLLM_USE_V1=1
    export ASCEND_RT_VISIBLE_DEVICES=$1
    vllm serve /path_to_weight/DeepSeek-r1_w8a8_mtp \
      --host 0.0.0.0 \
      --port $2 \
      --data-parallel-size $3 \
      --data-parallel-rank $4 \
      --data-parallel-address $5 \
      --data-parallel-rpc-port $6 \
      --tensor-parallel-size $7 \
      --enable-expert-parallel \
      --seed 1024 \
      --served-model-name ds_r1 \
      --max-model-len 40000 \
      --max-num-batched-tokens 256 \
      --max-num-seqs 40 \
      --trust-remote-code \
      --gpu-memory-utilization 0.94  \
      --quantization ascend \
      --no-enable-prefix-caching \
      --speculative-config '{"num_speculative_tokens": 1, "method":"deepseek_mtp"}' \
      --additional-config '{"recompute_scheduler_enable":true,"multistream_overlap_shared_expert": true,"finegrained_tp_config": {"lmhead_tensor_parallel_size":16}}' \
      --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
      --kv-transfer-config \
      '{"kv_connector": "MooncakeLayerwiseConnector",
      "kv_role": "kv_consumer",
      "kv_port": "36200",
      "kv_connector_extra_config": {

                "prefill": {
                        "dp_size": 2,
                        "tp_size": 8
                 },
                 "decode": {
                        "dp_size": 32,
                        "tp_size": 1
                 }
          }
      }'
    ```

#### 6.1.2 Non-layerwise

=== "Prefiller node 1"

    ```shell
    nic_name="eth0"  # network card name
    local_ip="192.0.0.1"
    export HCCL_IF_IP=$local_ip
    export GLOO_SOCKET_IFNAME=$nic_name
    export TP_SOCKET_IFNAME=$nic_name
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export HCCL_BUFFSIZE=256
    export TASK_QUEUE_ENABLE=1
    export HCCL_OP_EXPANSION_MODE="AIV"
    export VLLM_USE_V1=1
    export ASCEND_RT_VISIBLE_DEVICES=$1
    vllm serve /path_to_weight/DeepSeek-r1_w8a8_mtp \
      --host 0.0.0.0 \
      --port $2 \
      --data-parallel-size $3 \
      --data-parallel-rank $4 \
      --data-parallel-address $5 \
      --data-parallel-rpc-port $6 \
      --tensor-parallel-size $7 \
      --enable-expert-parallel \
      --seed 1024 \
      --served-model-name ds_r1 \
      --max-model-len 40000 \
      --max-num-batched-tokens 16384 \
      --max-num-seqs 8 \
      --enforce-eager \
      --trust-remote-code \
      --gpu-memory-utilization 0.9  \
      --quantization ascend \
      --no-enable-prefix-caching \
      --speculative-config '{"num_speculative_tokens": 1, "method":"deepseek_mtp"}' \
      --additional-config '{"enable_shared_expert_dp": true}' \
      --kv-transfer-config \
      '{"kv_connector": "MooncakeConnectorV1",
      "kv_role": "kv_producer",
      "kv_port": "36000",
      "kv_connector_extra_config": {
                "prefill": {
                        "dp_size": 2,
                        "tp_size": 8
                 },
                 "decode": {
                        "dp_size": 32,
                        "tp_size": 1
                 }
          }
      }'
    ```

=== "Prefiller node 2"

    ```shell
    nic_name="eth0"  # network card name
    local_ip="192.0.0.2"
    export HCCL_IF_IP=$local_ip
    export GLOO_SOCKET_IFNAME=$nic_name
    export TP_SOCKET_IFNAME=$nic_name
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export HCCL_BUFFSIZE=256
    export TASK_QUEUE_ENABLE=1
    export HCCL_OP_EXPANSION_MODE="AIV"
    export VLLM_USE_V1=1
    export ASCEND_RT_VISIBLE_DEVICES=$1
    vllm serve /path_to_weight/DeepSeek-r1_w8a8_mtp \
      --host 0.0.0.0 \
      --port $2 \
      --data-parallel-size $3 \
      --data-parallel-rank $4 \
      --data-parallel-address $5 \
      --data-parallel-rpc-port $6 \
      --tensor-parallel-size $7 \
      --enable-expert-parallel \
      --seed 1024 \
      --served-model-name ds_r1 \
      --max-model-len 40000 \
      --max-num-batched-tokens 16384 \
      --max-num-seqs 8 \
      --enforce-eager \
      --trust-remote-code \
      --gpu-memory-utilization 0.9  \
      --quantization ascend \
      --no-enable-prefix-caching \
      --speculative-config '{"num_speculative_tokens": 1, "method":"deepseek_mtp"}' \
      --additional-config '{"enable_shared_expert_dp": true}' \
      --kv-transfer-config \
      '{"kv_connector": "MooncakeConnectorV1",
      "kv_role": "kv_producer",
      "kv_port": "36100",
      "kv_connector_extra_config": {
                "prefill": {
                        "dp_size": 2,
                        "tp_size": 8
                 },
                 "decode": {
                        "dp_size": 32,
                        "tp_size": 1
                 }
          }
      }'
    ```

=== "Decoder node 1"

    ```shell
    nic_name="eth0"  # network card name
    local_ip="192.0.0.3"
    export HCCL_IF_IP=$local_ip
    export GLOO_SOCKET_IFNAME=$nic_name
    export TP_SOCKET_IFNAME=$nic_name
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export HCCL_BUFFSIZE=600
    export TASK_QUEUE_ENABLE=1
    export HCCL_OP_EXPANSION_MODE="AIV"
    export VLLM_USE_V1=1
    export ASCEND_RT_VISIBLE_DEVICES=$1
    vllm serve /path_to_weight/DeepSeek-r1_w8a8_mtp \
      --host 0.0.0.0 \
      --port $2 \
      --data-parallel-size $3 \
      --data-parallel-rank $4 \
      --data-parallel-address $5 \
      --data-parallel-rpc-port $6 \
      --tensor-parallel-size $7 \
      --enable-expert-parallel \
      --seed 1024 \
      --served-model-name ds_r1 \
      --max-model-len 40000 \
      --max-num-batched-tokens 256 \
      --max-num-seqs 40 \
      --trust-remote-code \
      --gpu-memory-utilization 0.94  \
      --quantization ascend \
      --no-enable-prefix-caching \
      --speculative-config '{"num_speculative_tokens": 1, "method":"deepseek_mtp"}' \
      --additional-config '{"recompute_scheduler_enable":true,"multistream_overlap_shared_expert": true,"finegrained_tp_config": {"lmhead_tensor_parallel_size":16}}' \
      --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
      --kv-transfer-config \
      '{"kv_connector": "MooncakeConnectorV1",
      "kv_role": "kv_consumer",
      "kv_port": "36200",
      "kv_connector_extra_config": {
                "prefill": {
                        "dp_size": 2,
                        "tp_size": 8
                 },
                 "decode": {
                        "dp_size": 32,
                        "tp_size": 1
                 }
          }
      }'
    ```

=== "Decoder node 2"

    ```shell
    nic_name="eth0"  # network card name
    local_ip="192.0.0.4"
    export HCCL_IF_IP=$local_ip
    export GLOO_SOCKET_IFNAME=$nic_name
    export TP_SOCKET_IFNAME=$nic_name
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export HCCL_BUFFSIZE=600
    export TASK_QUEUE_ENABLE=1
    export HCCL_OP_EXPANSION_MODE="AIV"
    export VLLM_USE_V1=1
    export ASCEND_RT_VISIBLE_DEVICES=$1
    vllm serve /path_to_weight/DeepSeek-r1_w8a8_mtp \
      --host 0.0.0.0 \
      --port $2 \
      --data-parallel-size $3 \
      --data-parallel-rank $4 \
      --data-parallel-address $5 \
      --data-parallel-rpc-port $6 \
      --tensor-parallel-size $7 \
      --enable-expert-parallel \
      --seed 1024 \
      --served-model-name ds_r1 \
      --max-model-len 40000 \
      --max-num-batched-tokens 256 \
      --max-num-seqs 40 \
      --trust-remote-code \
      --gpu-memory-utilization 0.94  \
      --quantization ascend \
      --no-enable-prefix-caching \
      --speculative-config '{"num_speculative_tokens": 1, "method":"deepseek_mtp"}' \
      --additional-config '{"recompute_scheduler_enable":true,"multistream_overlap_shared_expert": true,"finegrained_tp_config": {"lmhead_tensor_parallel_size":16}}' \
      --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
      --kv-transfer-config \
      '{"kv_connector": "MooncakeConnectorV1",
      "kv_role": "kv_consumer",
      "kv_port": "36200",
      "kv_connector_extra_config": {
                "prefill": {
                        "dp_size": 2,
                        "tp_size": 8
                 },
                 "decode": {
                        "dp_size": 32,
                        "tp_size": 1
                 }
          }
      }'
    ```

#### 6.1.3 Start the service {: #start-the-service}

```bash
# on 192.0.0.1
python launch_online_dp.py --dp-size 2 --tp-size 8 --dp-size-local 2 --dp-rank-start 0 --dp-address 192.0.0.1 --dp-rpc-port 12321 --vllm-start-port 7100
# on 192.0.0.2
python launch_online_dp.py --dp-size 2 --tp-size 8 --dp-size-local 2 --dp-rank-start 0 --dp-address 192.0.0.2 --dp-rpc-port 12321 --vllm-start-port 7100
# on 192.0.0.3
python launch_online_dp.py --dp-size 32 --tp-size 1 --dp-size-local 16 --dp-rank-start 0 --dp-address 192.0.0.3 --dp-rpc-port 12321 --vllm-start-port 7100
# on 192.0.0.4
python launch_online_dp.py --dp-size 32 --tp-size 1 --dp-size-local 16 --dp-rank-start 16 --dp-address 192.0.0.3 --dp-rpc-port 12321 --vllm-start-port 7100
```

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
export HCCL_EXEC_TIMEOUT=3600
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
export HCCL_EXEC_TIMEOUT=3600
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

For `MooncakeConnectorV2` with `use_layerwise=true` on both P and D, use
`load_balance_proxy_layerwise_server_example.py`. With pull mode, use
`load_balance_proxy_server_example.py`.

The layerwise proxy runs independently of vLLM. Copy
`load_balance_proxy_layerwise_server_example.py` and install `fastapi`, `httpx`,
`regex`, and `uvicorn` on the proxy host.

In layerwise multi-worker mode, clients use `--port`, while D nodes send callbacks
directly to the owning worker on ports `--port + 1` through `--port + --workers`.
For example, `--port 1999 --workers 4` requires port `1999` for clients and ports
`2000`–`2003` reachable from D nodes. All five ports must be free on the proxy
host, including when P/D services run on the same host. The highest callback port
must not exceed `65535`. With `--workers 1`, callbacks use `--port` and no additional
ports are needed. The proxy supplies the callback URL to D automatically.

Run a proxy server on the same node where your prefiller service instance is deployed. You can find the proxy implementation in the repository's examples directory.

We provide two different proxy implementations with distinct request routing behaviors:

- **`load_balance_proxy_layerwise_server_example.py`**: Requests are first routed to the D nodes, which then forward to the P nodes as needed. This proxy is designed for use with the MooncakeLayerwiseConnector. [load\_balance\_proxy\_layerwise\_server\_example.py](https://github.com/vllm-project/vllm-ascend/blob/main/examples/disaggregated_prefill_v1/load_balance_proxy_layerwise_server_example.py)

- **`load_balance_proxy_server_example.py`**: Requests are first routed to the P nodes, which then forward to the D nodes for subsequent processing. This proxy is designed for use with the MooncakeConnector. [load\_balance\_proxy\_server\_example.py](https://github.com/vllm-project/vllm-ascend/blob/main/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py)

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

=== "Layerwise"

    ```shell
    python load_balance_proxy_layerwise_server_example.py \
      --port 1999 \
      --host 192.0.0.1 \
      --prefiller-hosts \
        192.0.0.1 \
        192.0.0.1 \
        192.0.0.2 \
        192.0.0.2 \
      --prefiller-ports  \
        7100 7101 7100 7101 \
      --decoder-hosts \
        192.0.0.3  \
        192.0.0.3  \
        192.0.0.3  \
        192.0.0.3  \
        192.0.0.3  \
        192.0.0.3  \
        192.0.0.3  \
        192.0.0.3  \
        192.0.0.3  \
        192.0.0.3  \
        192.0.0.3  \
        192.0.0.3  \
        192.0.0.3  \
        192.0.0.3  \
        192.0.0.3  \
        192.0.0.3  \
        192.0.0.4  \
        192.0.0.4  \
        192.0.0.4  \
        192.0.0.4  \
        192.0.0.4  \
        192.0.0.4  \
        192.0.0.4  \
        192.0.0.4  \
        192.0.0.4  \
        192.0.0.4  \
        192.0.0.4  \
        192.0.0.4  \
        192.0.0.4  \
        192.0.0.4  \
        192.0.0.4  \
        192.0.0.4  \
      --decoder-ports  \
        7100 7101 7102 7103 7104 7105 7106 7107 7108 7109 7110 7111 7112 7113 7114 7115\
        7100 7101 7102 7103 7104 7105 7106 7107 7108 7109 7110 7111 7112 7113 7114 7115
    ```

=== "Non-layerwise"

    ```shell
    python load_balance_proxy_server_example.py \
      --port 1999 \
      --host 192.0.0.1 \
      --prefiller-hosts \
        192.0.0.1 \
        192.0.0.1 \
        192.0.0.2 \
        192.0.0.2 \
      --prefiller-ports  \
        7100 7101 7100 7101 \
      --decoder-hosts \
        192.0.0.3  \
        192.0.0.3  \
        192.0.0.3  \
        192.0.0.3  \
        192.0.0.3  \
        192.0.0.3  \
        192.0.0.3  \
        192.0.0.3  \
        192.0.0.3  \
        192.0.0.3  \
        192.0.0.3  \
        192.0.0.3  \
        192.0.0.3  \
        192.0.0.3  \
        192.0.0.3  \
        192.0.0.3  \
        192.0.0.4  \
        192.0.0.4  \
        192.0.0.4  \
        192.0.0.4  \
        192.0.0.4  \
        192.0.0.4  \
        192.0.0.4  \
        192.0.0.4  \
        192.0.0.4  \
        192.0.0.4  \
        192.0.0.4  \
        192.0.0.4  \
        192.0.0.4  \
        192.0.0.4  \
        192.0.0.4  \
        192.0.0.4  \
      --decoder-ports  \
        7100 7101 7102 7103 7104 7105 7106 7107 7108 7109 7110 7111 7112 7113 7114 7115\
        7100 7101 7102 7103 7104 7105 7106 7107 7108 7109 7110 7111 7112 7113 7114 7115
    ```

Both proxies share the following backend options.

| Parameter | Applies to | Default | Example value | Meaning and constraints |
| --- | --- | --- | --- | --- |
| `--port` | Both | `9000` | `1999` | Proxy listen port. Must be free, reachable, and between `1` and `65535`. Layerwise defaults reserve `9000`–`9004`. |
| `--host` | Both | `localhost` | `192.0.0.1` | Proxy listen address. Layerwise mode requires a non-wildcard address reachable by D nodes. |
| `--workers` | Both | `4` | `4` | Number of request-handling worker processes. Set to `1` for single-worker mode. |
| `--prefiller-hosts` | Both | `localhost` | `192.0.0.1 192.0.0.1 192.0.0.2 192.0.0.2` | P-instance hosts. Count must equal the number of `--prefiller-ports`. |
| `--prefiller-ports` | Both | `8001` | `7100 7101 7100 7101` | P-instance ports. Each host-port pair must be unique and reachable. |
| `--decoder-hosts` | Both | `localhost` | Sixteen `192.0.0.3`, then sixteen `192.0.0.4` | D-instance hosts. Count must equal the number of `--decoder-ports`. |
| `--decoder-ports` | Both | `8002` | `7100`-`7115` for each D host | D-instance ports. Each host-port pair must be unique and reachable. |

!!! note

    The proxy scripts validate that each host list has the same length as its corresponding port list.

You can get the proxy program in the repository's examples, [load\_balance\_proxy\_server\_example.py](https://github.com/vllm-project/vllm-ascend/blob/main/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py).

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
        path="/root/.cache/ds_r1",
        model="ds_r1",
        request_rate = 14,
        retry = 2,
        host_ip = "192.0.0.1", # Proxy service host IP
        host_port = 9000,  # Proxy service Port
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

!!! warning "Do not use ordinary generation requests to probe D directly"

    Sending an ordinary request to D's `/v1/completions` or `/v1/chat/completions`
    without KV transfer parameters can trigger local prefill. In multi-DP/EP
    deployments that skip cross-DP coordination under decode-only assumptions,
    this can lead to inconsistent MoE communication choices across ranks and
    cause collective timeouts or an apparently hung curl request. Local prefill
    can also require temporary memory that a decode-oriented configuration did
    not reserve, causing OOM.

    Send ordinary generation requests through the PD proxy. For D-only inference
    health checks, use the virtual probes below. This restriction does not apply
    to lightweight endpoints such as `/health`.

### Lightweight service health check

Check D's HTTP and engine health without submitting a generation request:

```shell
curl --fail --max-time 30 http://192.0.0.3:7100/health
```

This does not exercise model inference or verify P/D KV transfer. The D examples
below use `192.0.0.3:7100`, matching the deployment above. Replace it with the
actual D HTTP endpoint. In this guide, `192.0.0.1:1999` is the **proxy** endpoint;
do not send virtual probes through that proxy.

### D-only virtual inference health probe

Use `MooncakeConnectorV2` with the `do_virtual` support added in
[PR #22557](https://github.com/vllm-project/vllm-ascend/pull/22557). Both default
Pull and Layerwise Push (`kv_connector_extra_config.use_layerwise=true`) are
supported. See also the [single-node probe guide](pd_disaggregation_mooncake_single_node.md#decode-health-probes-without-a-prefill-service).

Set both `do_remote_prefill: true` and `do_virtual: true` inside the request's
`kv_transfer_params`. The scheduler allocates local KV blocks through the
remote-prefill path, and the connector reports receive completion locally
without transferring historical KV from P. D then executes the remaining
inference work and returns a response. P does not need to be running for this
probe; model execution is still required.

**Do not set only `do_virtual: true`.** The scheduler first checks
`do_remote_prefill`; without it, the request does not enter the virtual receive
path and can still trigger local prefill.

Use short nonempty inputs, small output limits, bounded concurrency, and a
request timeout. Keep prefix caching disabled with `--no-enable-prefix-caching`
for this check: virtual historical KV must not become a cache hit for normal
requests. The 950PR/950DT deployment above enables prefix caching; use `/health`
and normal requests through the proxy there unless virtual-probe cache isolation
has been validated or prefix caching has been disabled.

#### Default Pull mode

Replace `ds_r1` with D's served model name. This example sends four token IDs, so
`remote_num_prompt_tokens` is exactly `4`, and assumes one KV cache group:

```shell
curl --fail --max-time 30 http://192.0.0.3:7100/v1/completions \
    -H 'Content-Type: application/json' \
    -d '{
        "model": "ds_r1",
        "prompt": [1,1,1,1],
        "max_tokens": 1,
        "kv_transfer_params": {
            "do_remote_prefill": true,
            "do_virtual": true,
            "remote_block_ids": [[0]],
            "remote_host": "127.0.0.1",
            "remote_port": 1,
            "remote_engine_id": "health-probe",
            "remote_request_id": "probe-001",
            "remote_num_prompt_tokens": 4
        }
    }'
```

The Pull metadata interface still requires the remote fields, even for a virtual
request. Their meanings are:

- `model`: the model name served by D.
- `prompt`: input token IDs; this example avoids uncertainty about text tokenization.
- `max_tokens`: the maximum number of output tokens, kept at `1` for this probe.
- `kv_transfer_params`: per-request KV transfer controls, nested in the JSON body.
- `do_remote_prefill`: enables the remote-prefill scheduling path.
- `do_virtual`: completes the receive locally without a real KV transfer.
- `remote_block_ids`: placeholder remote block IDs, grouped by KV cache group. Adjust the outer list to match the deployment's group layout; the virtual worker does not read these remote blocks.
- `remote_host`: placeholder P host; the virtual receive path does not contact it.
- `remote_port`: placeholder P connector port, not D's HTTP port.
- `remote_engine_id`: placeholder producer engine identifier.
- `remote_request_id`: placeholder producer request identifier; use a distinct value for each probe.
- `remote_num_prompt_tokens`: actual input token count. If using text or chat messages, count tokens after tokenization and any chat template application.

`-H` declares a JSON body, and `-d` sends it as an HTTP POST. `--fail` makes HTTP
errors fail the command. `--max-time 30` bounds the client's wait to 30 seconds;
it does not fix a server-side hang.

#### Layerwise Push mode

With `kv_connector_extra_config.use_layerwise=true`, only the two flags are
required inside `kv_transfer_params`. D skips dispatch to P through the
metaserver and completes the receive locally:

```shell
curl --fail --max-time 30 http://192.0.0.3:7100/v1/completions \
    -H 'Content-Type: application/json' \
    -d '{
        "model": "ds_r1",
        "prompt": [1,1,1,1],
        "max_tokens": 1,
        "kv_transfer_params": {
            "do_remote_prefill": true,
            "do_virtual": true
        }
    }'
```

Do not use this shortened request in default Pull mode; it lacks the required
remote metadata.

#### Interpreting probe results

A successful probe returns HTTP 200 and a completion response within the
timeout. It checks scheduling, local receive completion, and inference for that
request. Historical KV was not transferred, so generated text is **not an
accuracy result**. It also does not validate P availability or the real KV
transfer path.

For deployments exposing a separate HTTP endpoint per DP rank, check each D
endpoint. A single successful request through an internally balanced D endpoint
does not establish coverage of every DP rank or collective path.

Virtual mode does not force MC2, change cross-DP synchronization, guarantee a
one-token forward, or repair recompute OOM. Validate the deployed combination of
DP/EP, graph execution, speculative decoding, and recompute scheduling before
using these probes operationally. If a virtual probe still times out, inspect
D's scheduler, connector, and collective logs; do not fall back to ordinary
generation requests sent directly to D. See [RFC #23632](https://github.com/vllm-project/vllm-ascend/issues/23632)
for the probe contract and remaining validation considerations.

### End-to-end PD inference through the proxy

Use the proxy endpoint for normal generation and to verify the complete P/D
inference path. Do not include `do_virtual` in these requests.

```shell
curl http://192.0.0.1:1999/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "ds_r1",
        "prompt": "Who are you?",
        "max_completion_tokens": 100,
        "temperature": 0
    }'
```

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
