# Installation Guide

This document describes how to install vLLM Ascend manually.

## Requirements {: #installation-requirements }

### Environment requirements {: #installation-environment-requirements }

- Operating system: Linux
- Python: {{ release_python_version }}
- Hardware equipped with Ascend NPUs. This guide supports the following devices:

{% include "getting_started/installation/supported_hardware.inc.md" %}

### Hardware and software stack {: #installation-hardware-software-stack }

vLLM Ascend runs on a layered hardware and software stack. The following overview shows how the main runtime components fit together.

??? note "Hardware and software stack overview"

    <p align="center">
      <img src="../assets/hardware-software-stack-overview.png" alt="vLLM Ascend hardware and software stack" width="70%">
    </p>

The following hardware and software stack is validated together for this release:

???+ important "Validated hardware and software stack"

    | Layer | Component | Validated version / requirement | Role |
    | --- | --- | --- | --- |
    | Runtime environment | Python | `{{ release_image_python_version }}` | Python version used by the validated release image |
    | Host enablement | Ascend HDK | `{{ release_hdk_version_a2_a3_300i_200i }}` | Driver and firmware for A2, A3, Atlas 300I Duo, and Atlas 200I Pro |
    | ^^ | ^^ | `{{ release_hdk_version_a5 }}` | Driver and firmware for Atlas 850E and Atlas 650E |
    | Host enablement | Ascend Docker Runtime | `{{ release_adr_version }}` | Mounts the host NPU devices and driver paths into containers; used by the two container-based paths |
    | Ascend runtime | CANN Toolkit + Ops | `{{ release_cann_version }}` | Ascend user-space runtime, including the CANN Toolkit and hardware-specific Ops packages |
    | Ascend runtime | NNAL | `{{ release_nnal_version }}` | Provides `libatb.so` and ATB runtime capabilities |
    | Framework | PyTorch | `{{ release_pytorch_version }}` | Tensor framework used by vLLM |
    | Framework | TorchNPU | `{{ release_torch_npu_version }}` | Connects PyTorch to the Ascend runtime |
    | Kernel acceleration | Triton Ascend | `{{ release_triton_ascend_version }}` | Used on A2, A3, and 950DT Products; not used on Atlas 300I Duo or Atlas 200I Pro |
    | Kernel acceleration | FLA NPU | `{{ release_fla_npu_version }}` | Provides convolution and gated delta-rule operators on A2, A3, and 950DT Products; not required on Atlas 300I Duo or Atlas 200I Pro |
    | KV transfer | mooncake-transfer-engine-npu | `{{ release_mooncake_version }}` | Transfers KV cache between Prefill and Decode nodes |
    | KV Cache Pool | memfabric-hybrid | `{{ release_memfabric_hybrid_version }}` | Provides the hybrid memory communication layer |
    | KV Cache Pool | memcache-hybrid | `{{ release_memcache_hybrid_version }}` | Provides the Memcache KV Cache Pool backend |
    | Inference engine | vLLM | `{{ release_vllm_version }}` | Model inference engine |
    | Hardware plugin | vLLM Ascend | `{{ release_vllm_ascend_version }}` | Connects vLLM to the Ascend software stack |

    The versions and requirements in the table above are validated as one compatibility set. Do not arbitrarily mix versions from different releases.

    For another release, select a complete row from [Versioning Policy > Release compatibility matrix](../community/versioning_policy.md#release-compatibility-matrix).

## Installation {: #installation }

### Set up the hardware environment {: #installation-hardware-environment }

First, run the following command to confirm that the Ascend NPU firmware and driver are installed correctly:

```bash
npu-smi info
```

The output should list the expected NPU devices, with `Health` shown as `OK` and no driver initialization errors. Device names, chip counts, and table columns vary by hardware and driver version. A missing device or a health status other than `OK` needs investigation before continuing.

```output
+------------------------------------------------------------------------------------------------+
| npu-smi xx.x.x                   Version: xx.x.x                                               |
+---------------------------+---------------+----------------------------------------------------+
| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|
| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |
+===========================+===============+====================================================+
| 0     xxxxx               | OK            | 95.6        50                0    / 0             |
| 0                         | 0000:C1:00.0  | 0           0    / 0          xxxx / xxxxx         |
+===========================+===============+====================================================+
+---------------------------+---------------+----------------------------------------------------+
| NPU     Chip              | Process id    | Process name             | Process memory(MB)      |
+===========================+===============+====================================================+
| No running processes found in NPU 0                                                            |
+===========================+===============+====================================================+
```

The host Linux distribution and kernel must be supported by the selected Ascend hardware and driver/firmware release. For more information, see the [Ascend compatibility query](https://info.support.huawei.com/computing/tools/compatibility-query/enterprise/ascend-computing/system-compatibility) and [CANN installation resources](https://www.hiascend.com/cann/download?versionId=735&ids=d806%2Ch0501%2Ch0601%2Ch0702).

### Set up the software environment {: #installation-software-environment }

Choose one complete path based on your requirements. Container-based paths require Docker; see the [Docker installation guide](https://docs.docker.com/get-started/get-docker/) if needed. Those paths also need Ascend Docker Runtime on the host. [Use Ascend Docker Runtime](#installation-ascend-docker-runtime) introduces the runtime and gives the installation steps. If the host cannot install it, the other steps stay the same and only the Docker device mapping changes: use the flags in [Manual device mapping without Ascend Docker Runtime](#installation-container-without-runtime).

!!! note "Docker version"

    Docker Engine 20.10 or later is recommended when the host uses cgroup v2. Earlier Docker versions do not support cgroup v2; devices passed with `--device` may therefore be inaccessible inside the container, causing NPU initialization to fail. Check the Docker Engine and cgroup versions on the host if this occurs.

| Requirement | Recommended method | Intended users |
| --- | --- | --- |
| Get a working vLLM Ascend environment as quickly as possible | **Use a prebuilt image** | First-time users or users who want a quick deployment |
| Install vLLM Ascend on an existing CANN environment | **Install in a CANN environment** | Users of a CANN image or a host/container where CANN is already installed |
| Install and manage the complete software stack manually | **Install from a base environment** | Advanced users who need custom CANN or Python dependencies, development, or debugging |

??? tip "Components by installation method"

    **Status:** **✓ Already available** · **○ Installed during this path**

    | Component | Prebuilt image | CANN environment | Base environment |
    | --- | :---: | :---: | :---: |
    | CANN Toolkit + Ops | ✓ | ✓ | ○ |
    | NNAL | ✓ | ✓ | ○ |
    | PyTorch + TorchNPU | ✓ | ○ | ○ |
    | vLLM + vLLM Ascend | ✓ | ○ | ○ |
    | Triton Ascend | ✓ | ○ | ○ |
    | FLA NPU (A2 / A3 / 950DT Products) | ✓ | ○ | ○ |

    **PyTorch and TorchNPU:** Installed as dependencies during the **Install vLLM and vLLM Ascend** step; no separate installation step is required.

    **FLA NPU:** Installed explicitly in the common follow-up step for pip, uv, and source installations on A2, A3, and 950DT Products.

#### Use Ascend Docker Runtime {: #installation-ascend-docker-runtime }

Both container-based paths — the prebuilt image and the CANN environment — need Ascend Docker Runtime on the **host**. The runtime mounts the NPU devices and driver paths of the host into the container.

Download the run package from the [MindCluster releases](https://gitcode.com/Ascend/mind-cluster/releases): in `Ascend-docker-runtime_<version>_linux-<arch>.run`, `<version>` is the release you select and `<arch>` is `x86_64` or `aarch64`. Choose a release that supports the Ascend HDK version of the node, then install it as `root` on every node that runs containers:

```bash
chmod u+x Ascend-docker-runtime_<version>_linux-<arch>.run
./Ascend-docker-runtime_<version>_linux-<arch>.run --install
systemctl daemon-reload && systemctl restart docker
```

Confirm that the runtime is the default:

{% raw %}

```bash
docker info --format 'default={{.DefaultRuntime}}'
```

{% endraw %}

The output must be `default=ascend`. If it prints `runc`, check the `Runtimes:` line of `docker info`:

1. If `ascend` is listed, either add `--runtime ascend` to `docker run`, or set `"default-runtime": "ascend"` in `/etc/docker/daemon.json` and restart Docker.
2. If `ascend` is missing, rerun the installation and restart Docker.

The container commands in this guide assume Ascend Docker Runtime **26.3.0 or later**, whose default mount lists include `/usr/local/Ascend/driver/version.info` and `/etc/ascend_install.info`. The installed version is the `version=` field in `/usr/local/Ascend/Ascend-Docker-Runtime/ascend_docker_runtime_install.info` (for example `version=v26.3.0`). With an earlier release, mount those two paths explicitly with `-v <path>:<path>` or upgrade.

To mount an extra host path, create a lowercase `.list` file in `/etc/ascend-docker-runtime.d/`, one path per line, and name it in `ASCEND_RUNTIME_MOUNTS` for the containers that need it, for example `-e ASCEND_RUNTIME_MOUNTS=mylist,base`: that variable replaces the default list, so include `base`; otherwise the container loses the driver libraries and `npu-smi`. The default lists mount `/usr/local/bin/npu-smi`; on a product that installs `npu-smi` under `/usr/local/sbin`, such as Atlas 200I Pro, mount that path explicitly as the tutorial commands do.

If the container exits during startup with a Glibc version error, the host Glibc is newer than the one in the image. See [Why does the container fail to start with a Glibc version error?](../faqs.md#faq-glibc-version-error) for the two workarounds.

{% include "getting_started/installation/prebuilt_image.inc.md" %}

{% include "getting_started/installation/existing_cann_environment.inc.md" %}

{% include "getting_started/installation/base_environment.inc.md" %}

### Verify the installation {: #installation-verification }

Go to [Quick Start > Inference](quick_start.md#quick-start-inference) and run a simple inference test to verify the installation.

## Additional guides {: #installation-more }

### CPU-only build verification {: #installation-cpu-build }

Use this workflow on the **main branch** to check Python package construction and editable installation without an NPU. It skips native extensions and custom kernels, so it does not require CANN, an Ascend driver, PyTorch, TorchNPU, or vLLM. It does not provide CPU inference or an environment for running the unit tests.

Use Linux (`x86_64` or `aarch64`), Git, and Python {{ main_python_version }} with `venv` support. For an isolated check, you can start a disposable Python container without device mappings or driver mounts:

```bash
docker run --rm -it --name vllm-ascend-build-check \
    python:3.12-slim bash -c \
    'apt-get update && apt-get install -y --no-install-recommends git && exec bash'
```

Run the remaining commands inside the container. Get the source and create a dedicated virtual environment. If you already have a main-branch checkout in your chosen environment, start from that repository's root instead of cloning again:

```bash
git clone --depth 1 --branch main https://github.com/vllm-project/vllm-ascend.git
cd vllm-ascend
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip "setuptools>=64" "setuptools-scm>=8" wheel
```

Build and install the Python package:

```bash
# Skip custom-kernel compilation and record A2 as the package target.
COMPILE_CUSTOM_KERNELS=0 SOC_VERSION=ascend910b1 \
    python -m pip install --no-build-isolation --no-deps -e .
```

- `COMPILE_CUSTOM_KERNELS=0` skips building the native extensions and custom operators. These components are enabled by default for a normal NPU installation.
- `SOC_VERSION` supplies the package's target hardware without querying `npu-smi`. Use `ascend910b1` for A2, `ascend910_9391` for A3, `ascend310p1` for Atlas 300I Duo / Atlas 200I Pro, or `ascend950dt_9582` for 950DT Products. This selects build metadata; it does not emulate an NPU.
- `--no-build-isolation` uses the packaging tools installed in this virtual environment instead of installing the full `pyproject.toml` build requirements.
- `--no-deps` skips runtime dependencies from `requirements.txt`. Do not install those dependencies for this packaging-only check.

The variable assignments apply only to the installation command, so they do not disable custom-kernel compilation in a later shell command.

Verify the installed package metadata without importing the NPU runtime:

```bash
python - <<'PY'
from importlib.metadata import distribution

package = distribution("vllm-ascend")
print(f"{package.metadata['Name']} {package.version}")
print("CPU-only package build: OK")
PY
```

The installation command must finish successfully and the metadata check must print `CPU-only package build: OK`. This verifies packaging only. Runtime dependencies are intentionally absent, so `python -m pip check` will report missing dependencies in this environment; importing runtime modules or running inference is not a success criterion here.

For CPU unit tests, prepare a separate environment using [Test containers](../developer_guide/contribution/setup.md#test-containers). When developing against main, install the exact vLLM commit recorded in `.github/vllm-main-verified.commit`; [Run CI locally](../developer_guide/contribution/setup.md#run-ci-locally) provides the checkout and installation commands.

Exit the disposable container when finished; `--rm` removes it and the files created inside it.

### Multi-node deployment {: #installation-multi-node }

Check host connectivity first, then verify the device links used between each pair of nodes.

The commands below use `hccn_tool` (Huawei Collective Communication Network Tool), the Ascend NPU cluster network management tool installed with the driver; if the command is missing, check the driver installation and executable path.

#### Physical link requirements {: #installation-multi-node-physical }

- The physical machines must be on the same LAN and able to communicate with each other.
- Check the physical links used by the deployment. For RoCE, verify that each participating NPU port is connected to the expected switch port.

???+ important "950DT Products server precheck"

    This precheck applies only to 950DT Products servers. Other server series can skip it.

    **Prepare the HiXLEP configuration paths**:

    - When deploying a 950DT Products inference service, confirm on each server that `/lib/route.conf`, `/etc/hccl_rootinfo.json`, and the `/etc/hixlep` directory that describes the UB link topology exist and are configured correctly. If any item is missing or misconfigured, follow the [HiXLEP configuration file generation guide](https://gitcode.com/cann/hixl/wiki/A5%20LocalCommRes%E9%85%8D%E7%BD%AE%E6%8C%87%E5%8D%97.md) to generate the required content. Select the "D2D scenario" when generating `/etc/hixlep`.

#### Check each node {: #installation-multi-node-node-check }

On each node, run the checks for the hardware and transports used by your deployment.

On A2 and A3 nodes, also confirm that the NPU TLS switch reported by `hccn_tool -i <id> -tls -g` is identical on every node. A mismatch makes HCCL reject the collective during worker startup with `Config Error(EI0016): Value Disable for config "tls" is invalid. Expected value: "All ranks are consistent."`. Align the divergent node with `hccn_tool -i <id> -tls -s enable <0|1>` before starting the service.

=== "A2"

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
    # View NPU network configuration
    cat /etc/hccn.conf
    # Check the NPU TLS switch; every node must report the same value
    for i in {0..7}; do hccn_tool -i $i -tls -g | grep switch; done
    ```

    - `-link -g` should report `link status: UP`. If it reports `DOWN`, check the device port and its connection to the switch.
    - `-net_health -g` should report `net health status: Success` when the configured detection IP is reachable. `Init` means the check is initializing. Use `-netdetect -g` to verify the detection IP, then recheck the status.
    - Check the LLDP peer, gateway, and `/etc/hccn.conf` against the cluster network configuration.

=== "A3"

    A3 servers typically use RoCE for NPU traffic over Ethernet switches. If the servers are all in the same Atlas A3 SuperPoD, they can use HCCS over the supernode interconnect. Please confirm which transport methods your actual deployment uses.

    **HCCS.** Check the card and chip IDs with `npu-smi info -m`. The loop checks all 16 compute chips on an A3 node with eight dual-chip cards. Adjust the ranges if your mapping differs.

    ```bash
    npu-smi info -m
    for card in {0..7}; do
        for chip in 0 1; do
            echo "NPU $card, chip $chip"
            npu-smi info -t spod-info -i "$card" -c "$chip" | grep -E 'Super Pod ID|SDID'
            npu-smi info -t hccs -i "$card" -c "$chip" | grep 'hccs health status'
        done
    done
    ```

    The nodes should report the same `Super Pod ID`, and each participating chip should report `hccs health status: OK`.

    **RoCE.** Apply the port checks below to ports used for RoCE, including any used for KV cache transfer. Unused RoCE ports can report `DOWN` while HCCS is healthy.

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
    # View NPU network configuration
    cat /etc/hccn.conf
    # Check the NPU TLS switch; every node must report the same value
    for i in {0..15}; do hccn_tool -i $i -tls -g | grep switch; done
    ```

    - `-link -g` should report `link status: UP`. If it reports `DOWN`, check the device port and its connection to the switch.
    - `-net_health -g` should report `net health status: Success` when the configured detection IP is reachable. `Init` means the check is initializing. Use `-netdetect -g` to verify the detection IP, then recheck the status.
    - Check the LLDP peer, gateway, and `/etc/hccn.conf` against the cluster network configuration.

=== "950DT Products"

    950DT Products connect NPUs over UB instead of RoCE. The RoCE-oriented `hccn_tool`
    subcommands used on A2 and A3 (`-lldp`, `-ip`, `-gateway`, `-net_health`, `-ping`)
    reject the `-i <dev> -<cmd> -g` argument order on this product, and some of them are
    not supported at all (`Unsupported operation: The command is not supported on this
    product`). Use the UB-oriented checks below instead.

    ```bash
    # Show the UB port matrix of each NPU (UDie, port, speed, link status)
    for i in {0..7}; do hccn_tool -g -dev_info -i $i; done
    # Get the link status of individual UB ports (UP or DOWN)
    # -u selects the UDie and -p the port; see dev_info above for valid values
    for i in {0..7}; do for u in 0 1; do for p in {0..7}; do
        hccn_tool -g -link -i $i -u $u -p $p
    done; done; done
    # Check the driver and firmware version of the NPU network
    hccn_tool -g -version -i 0
    # List the UB endpoints, their EIDs and link state
    urma_admin show
    # View NPU network configuration
    cat /etc/hccn.conf
    ```

#### Verify inter-node connectivity {: #installation-multi-node-interconnect }

##### Obtain NPU addresses {: #installation-multi-node-npu-ip }

=== "A2"

    ```bash
    for i in {0..7}; do hccn_tool -i $i -ip -g | grep ipaddr; done
    ```

=== "A3"

    **HCCS.** On the peer node, query the destination chip and record its `SDID`. This example uses NPU 7, chip 1.

    ```bash
    npu-smi info -t spod-info -i 7 -c 1
    ```

    **RoCE.** Query the device IPv4 addresses on the peer node.

    ```bash
    for i in {0..15}; do hccn_tool -i $i -ip -g | grep ipaddr; done
    ```

=== "950DT Products"

    950DT Products address the peer NPUs by UB EID rather than by an IPv4 address. Run this on each node and keep the `ACTIVE` entries:

    ```bash
    urma_admin show
    ```

##### Test the inter-node link {: #installation-multi-node-ping }

=== "A2"

    On the source node, use a local NPU device ID and an NPU IP address obtained from the other node. The destination is the remote NPU's network address, not the host's management IP:

    ```bash
    # Replace 0 with the source NPU device ID and x.x.x.x with the remote NPU IP.
    hccn_tool -i 0 -ping -g address x.x.x.x
    ```

=== "A3"

    **HCCS.** On the source node, use the local chip’s `Phy-ID` from `npu-smi info -m` (here, `15`). Replace `<peer-sdid>` with the `SDID` you recorded on the peer node.

    ```bash
    hccn_tool -i 15 -hccs_ping -g sdid <peer-sdid>
    ```

    **RoCE.** From a local NPU port used for RoCE, ping the IP address of the peer NPU.

    ```bash
    # Replace 0 with the source NPU device ID and x.x.x.x with the remote NPU IP.
    hccn_tool -i 0 -ping -g address x.x.x.x
    ```

=== "950DT Products"

    A UB EID is a 128-bit endpoint identifier written as eight hexadecimal groups, and
    each NPU exposes several of them. The EID after `-I` is a local EID of the source
    node, and the argument is the EID of the remote node, both taken from the `ACTIVE`
    rows of `urma_admin show` on the respective node:

    ```bash
    # Replace the placeholders with a local and a remote UB EID.
    urma_ping -I <local-eid> <remote-eid>
    ```

    This requires a working UB stack on both nodes: `urma_admin show topo` must return the
    fabric topology built from `/etc/hixlep`, `/lib/route.conf` and
    `/etc/hccl_rootinfo.json`. If it reports `Failed to recv netlink msg, ret=-1` or
    `Failed to get ubagg topo, ret:-1`, the UB stack is not ready and `urma_ping` cannot
    send any packet.

A successful ping test reports equal transmitted and received packet counts and zero packet loss. For example, on an A2 or A3 RoCE port:

```output
3 packets transmitted, 3 received, 0.00% packet loss
```

`urma_ping` reports the same counters in its own `N packets transmitted, N received, 0% packet loss` summary.

Test each NPU pair used by the deployment in both directions. If packets are lost, check the link and the peer chip's SDID (HCCS), IPv4 address (RoCE), or EID (UB). Follow up with a distributed inference test to verify the deployment.

#### Start containers on each node {: #installation-multi-node-container }

- Use the official vLLM Ascend containers described in [Quick Start > Installation](quick_start.md#quick-start-installation) to quickly prepare consistent multi-node runtime environments.

- Commands for multi-node model serving are outside the scope of this installation guide. Continue with the relevant [Feature Tutorial](../tutorials/features/index.md) or [Model Tutorial](../tutorials/models/index.md).

### Manual device mapping without Ascend Docker Runtime {: #installation-container-without-runtime }

{% include "getting_started/installation/without_ascend_docker_runtime.inc.md" %}
