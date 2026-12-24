# Multi-node CI tests

Multi-node CI tests distributed scenarios of very large models on a cluster of machines, for example disaggregated prefill with several data-parallel ranks.

## Architecture

The following picture shows the basic deployment view of the multi-node CI mechanism. It shows how the GitHub action interacts with [LWS](https://lws.sigs.k8s.io/docs/overview/) (a kind of Kubernetes CRD resource).

![Deployment view: GitHub Actions creates an LWS multi-node cluster](../../assets/deployment.png)

From the workflow perspective, we can see how the final test script is executed. The key point is that the shared files `tests/e2e/common/multi_node/lws.yaml.jinja2` and `tests/e2e/common/multi_node/run.sh` define the cluster template and pod entry script. Each node executes different logic according to the [LWS_WORKER_INDEX](https://lws.sigs.k8s.io/docs/reference/labels-annotations-and-environment-variables/) environment variable, so that multiple nodes can form a distributed cluster to perform tasks. `run.sh` launches the common pytest entrypoint, which reads `dp_load_balancing` from the config and delegates to `internal_dp/test_multi_node.py` or `external_dp/test_external_dp.py`.

![Workflow view: each LWS worker node runs run.sh to launch the pytest case](../../assets/workflow.png)

## Triggering multi-node cases

Multi-node cases run through the same `/ci nightly` (and `/ci weekly`) comment
commands as every other nightly case; see
[Nightly and weekly CI tests](./nightly_ci_test.md#trigger-tests-from-your-pr)
for the command syntax and permissions. A3 multi-node and double-node cases are
declared under `a3.multi_node.test_config` and `a3.double_node.test_config` in
`.github/workflows/configs/nightly_config.yaml`, and `/ci nightly <name>` resolves
them the same way as single-node names.

The `Nightly-A3` workflow builds the multi-node and double-node matrix at run
time: the `setup-vars` job runs
`.github/workflows/scripts/resolve_nightly_tests.py --mode=matrix` over
`nightly_config.yaml`, and each entry becomes one matrix job of the reusable
`.github/workflows/_e2e_nightly_multi_node.yaml`. The weekly `Weekly-A3`
workflow (`.github/workflows/schedule_weekly_test_a3.yaml`) runs the same
multi-node and double-node jobs from `weekly_config.yaml`. Neither workflow
hardcodes a test matrix.

A PR-triggered run carries `(PR)` in its run-name; scheduled runs use that
marker to force-cancel in-flight PR runs before they start (see
[Scheduling and timeouts](#scheduling-and-timeouts)).

## Test config reference

Each multi-node case is described by a YAML config under
`tests/SIT/cases/models/configs/<model-family>/`. The main fields:

| Field | Meaning |
|-------|---------|
| `test_name` | Free-form description of the case. |
| `model` | Model id, typically under ModelScope's [vllm-ascend](https://www.modelscope.cn/organization/vllm-ascend) organization. |
| `num_nodes` / `npu_per_node` | Cluster size: number of nodes and NPUs per node. |
| `dp_load_balancing` | `internal` or `external`; selects `internal_dp/test_multi_node.py` or `external_dp/test_external_dp.py`. Missing values fall back to the legacy path with a warning; other values fail the test. |
| `env_common` (YAML anchor) | Environment variables shared by all nodes. |
| `disaggregated_prefill` | `enabled`, `prefiller_host_index`, `decoder_host_index` for P/D deployments. |
| `deployment` | Per-node list of `envs` and the `vllm serve` command (`server_cmd`). The `name` field is optional description only. |
| `benchmarks` | Benchmark keys (e.g. `acc`) with a `case_type` (`accuracy` / `performance`) and benchmark settings consumed by AISBench. |
| `cluster_hosts` | Top-level list of node IPs, only needed for non-Kubernetes runs (see [Running multi-node tests locally](#run-multi-node-tests-locally)). |

The following example is the real `tests/SIT/cases/models/configs/DeepSeek/DeepSeek-V3.yaml`,
trimmed to the fields most cases need:

```yaml
test_name: "test DeepSeek-V3 disaggregated_prefill"
model: "vllm-ascend/DeepSeek-V3-W8A8"
num_nodes: 2
npu_per_node: 16
dp_load_balancing: internal
env_common: &env_common
  VLLM_USE_MODELSCOPE: true
  OMP_PROC_BIND: false
  OMP_NUM_THREADS: 1
  HCCL_BUFFSIZE: 1024
  SERVER_PORT: 8080
disaggregated_prefill:
  enabled: true
  # node index(a list) which meet all the conditions:
  #  - prefiller
  #  - no headless(have api server)
  prefiller_host_index: [0]
  # node index(a list) which meet all the conditions:
  #  - decoder
  decoder_host_index: [1]
deployment:
  - envs:
      <<: *env_common
    server_cmd: >
      vllm serve "vllm-ascend/DeepSeek-V3-W8A8"
      --host 0.0.0.0 --port $SERVER_PORT
      # ... the full vllm serve flags, just like you run locally
  - envs:
      <<: *env_common
    server_cmd: >
      vllm serve "vllm-ascend/DeepSeek-V3-W8A8"
      --host 0.0.0.0 --port $SERVER_PORT
      # ... the decoder-side flags
benchmarks:
  acc:
    case_type: accuracy
    dataset_path: vllm-ascend/gsm8k-lite
    request_conf: vllm_api_general_chat
    dataset_conf: gsm8k/gsm8k_gen_0_shot_cot_chat_prompt
    max_out_len: 4096
    batch_size: 512
    baseline: 95
    threshold: 10
```

## Adding a multi-node test case

1. Upload custom weights

    If you need customized weights, for example, you quantized a w8a8 weight for DeepSeek-V3 and you want your weight to run on CI, uploading weights to ModelScope's [vllm-ascend](https://www.modelscope.cn/organization/vllm-ascend) organization is welcome. If you do not have permission to upload, please contact @Potabk.

2. Add config yaml

    Add the config YAML under `tests/SIT/cases/models/configs/<model-family>/`
    and pass that directory through `config_base_path` in the matrix entry (or
    `CONFIG_BASE_PATH` locally). Set `dp_load_balancing` in the YAML to
    `internal` or `external` to select the corresponding runtime. See
    [Test config reference](#test-config-reference).

3. Add the case to the nightly matrix

    Append an entry under `a3.multi_node.test_config` (or
    `a3.double_node.test_config` for two-node cases) in
    `.github/workflows/configs/nightly_config.yaml`. Every multi-node entry
    must set `config_base_path` when it uses `config_file_path`; `size` is the number of nodes. For example
    (real entries from the current matrix):

    ```yaml
    a3:
      multi_node:
        test_config:
          - name: QWEN3_235B_PD_3_5K_1_5k
            config_file_path: QWEN3_235B_PD_3_5K_1_5k.yaml
            config_base_path: tests/SIT/cases/models/configs/Qwen
            size: 3
      double_node:
        test_config:
          # A pytest-driven case skips the YAML config entirely:
          - name: glm53-flash-pd-mooncake-128k
            tests: tests/SIT/cases/features/kv_pool/test_glm53_flash_w8a8_a3.py::test_glm53_flash_pd_mooncake_128k
            size: 2
    ```

    A pytest-driven entry uses `tests:` instead of `config_file_path` and does
    not need a model YAML.

4. Trigger the case from your PR with `/ci nightly <name>` — the matrix is read
   from your PR branch, so the new case runs without merging. To run the case
   in the weekly suite as well, add the same entry to
   `.github/workflows/configs/weekly_config.yaml`.

## Run multi-node tests locally

### 1. Use Kubernetes

This section assumes that you already have a [Kubernetes](https://kubernetes.io/docs/setup/) NPU cluster environment locally. Then you can easily start our test with one click.

- Step 1. Install LWS CRD resources

    See the [LWS installation guide](https://lws.sigs.k8s.io/docs/installation/), which can be used as a reference.

- Step 2. Deploy the following yaml file `lws.yaml` as needed

    This manifest mirrors `tests/e2e/common/multi_node/lws.yaml.jinja2`. The
    `workerTemplate` differs from the `leaderTemplate` only in the container
    name (`vllm-worker`), the missing `ports` list, and the missing `memory`
    request. The `image` below is the template's fallback default; CI passes
    `swr.cn-north-12.myhuaweicloud.com/base_image/ascend-ci/vllm-ascend:nightly-ci-<branch>-a3`
    (see [Triggering multi-node cases](#triggering-multi-node-cases)) — use
    whatever image your cluster can pull.

    ```yaml
    apiVersion: leaderworkerset.x-k8s.io/v1
    kind: LeaderWorkerSet
    metadata:
      name: vllm
      namespace: vllm-project
    spec:
      replicas: 1
      leaderWorkerTemplate:
        size: 2
        restartPolicy: None
        leaderTemplate:
          metadata:
            labels:
              role: leader
          spec:
            containers:
              - name: vllm-leader
                imagePullPolicy: Always
                image: swr.cn-southwest-2.myhuaweicloud.com/base_image/ascend-ci/vllm-ascend:nightly-a3
                env:
                  - name: CONFIG_YAML_PATH
                    value: DeepSeek-V3.yaml
                  - name: CONFIG_BASE_PATH
                    value: tests/SIT/cases/models/configs/DeepSeek
                  - name: WORKSPACE
                    value: "/vllm-workspace"
                  - name: FAIL_TAG
                    value: FAIL_TAG
                command:
                  - sh
                  - -c
                  - |
                    bash /vllm-workspace/vllm-ascend/tests/e2e/common/multi_node/run.sh
                resources:
                  limits:
                    huawei.com/ascend-1980: 16
                    memory: 512Gi
                    ephemeral-storage: 100Gi
                  requests:
                    huawei.com/ascend-1980: 16
                    memory: 512Gi
                    ephemeral-storage: 100Gi
                    cpu: 125
                ports:
                  - containerPort: 8080
                # readinessProbe:
                #   tcpSocket:
                #     port: 8080
                #   initialDelaySeconds: 15
                #   periodSeconds: 10
                volumeMounts:
                  - mountPath: /root/.cache
                    name: shared-volume
                  - mountPath: /usr/local/Ascend/driver
                    name: ascend-driver
                  - mountPath: /dev/shm
                    name: dshm
            volumes:
              - name: dshm
                emptyDir:
                  medium: Memory
                  sizeLimit: 15Gi
              - name: shared-volume
                persistentVolumeClaim:
                  claimName: nv-action-vllm-benchmarks-v2
              - name: ascend-driver
                hostPath:
                  path: /usr/local/Ascend/driver
        workerTemplate:
          spec:
            containers:
              - name: vllm-worker
                imagePullPolicy: Always
                image: swr.cn-southwest-2.myhuaweicloud.com/base_image/ascend-ci/vllm-ascend:nightly-a3
                env:
                  - name: CONFIG_YAML_PATH
                    value: DeepSeek-V3.yaml
                  - name: CONFIG_BASE_PATH
                    value: tests/SIT/cases/models/configs/DeepSeek
                  - name: WORKSPACE
                    value: "/vllm-workspace"
                  - name: FAIL_TAG
                    value: FAIL_TAG
                command:
                  - sh
                  - -c
                  - |
                    bash /vllm-workspace/vllm-ascend/tests/e2e/common/multi_node/run.sh
                resources:
                  limits:
                    huawei.com/ascend-1980: 16
                    memory: 512Gi
                    ephemeral-storage: 100Gi
                  requests:
                    huawei.com/ascend-1980: 16
                    ephemeral-storage: 100Gi
                    cpu: 125
                volumeMounts:
                  - mountPath: /root/.cache
                    name: shared-volume
                  - mountPath: /usr/local/Ascend/driver
                    name: ascend-driver
                  - mountPath: /dev/shm
                    name: dshm
            volumes:
              - name: dshm
                emptyDir:
                  medium: Memory
                  sizeLimit: 15Gi
              - name: shared-volume
                persistentVolumeClaim:
                  claimName: nv-action-vllm-benchmarks-v2
              - name: ascend-driver
                hostPath:
                  path: /usr/local/Ascend/driver
    ---
    apiVersion: v1
    kind: Service
    metadata:
      name: vllm-leader
      namespace: vllm-project
    spec:
      ports:
        - name: http
          port: 8080
          protocol: TCP
          targetPort: 8080
      selector:
        leaderworkerset.sigs.k8s.io/name: vllm
        role: leader
      type: ClusterIP
    ```

    ```bash
    kubectl apply -f lws.yaml
    ```

    Verify the status of the pods:

    ```bash
    kubectl get pods -n vllm-project
    ```

    Should get an output similar to this:

    ```output
    NAME       READY   STATUS    RESTARTS   AGE
    vllm-0     1/1     Running   0          2s
    vllm-0-1   1/1     Running   0          2s
    ```

    Verify that the distributed inference works:

    ```bash
    kubectl logs -f vllm-0 -n vllm-project
    ```

    The leader log shows the config being loaded, the cluster IPs being
    resolved, the resolved per-node environment, and the `vllm serve` command
    each node starts.

### 2. Test without Kubernetes

The same `tests/e2e/common/multi_node/run.sh` entrypoint can be used
on prepared bare-metal or container hosts. Without LWS, set the values that
Kubernetes normally injects yourself:

- `cluster_hosts` in the config yaml, using IPs reachable from every node.
- `LWS_WORKER_INDEX` on each node, starting from `0`.
- `CONFIG_YAML_PATH` as the config file name and `CONFIG_BASE_PATH` as the
  config directory.

Use the host NIC IPs that can reach each other, for example addresses shown by
`ip addr` or `ifconfig` on the active network interface. Do not use per-host
Docker bridge addresses such as `172.17.0.1`, because each host has its own
local bridge.

Local `cluster_hosts` edits should be removed before submitting a PR unless the
hosts are part of a committed test environment.

#### 2.1 Internal DP local run

##### 2.1.1 Add cluster hosts

Edit the internal DP config you want to run, for example:

```text
tests/SIT/cases/models/configs/DeepSeek/DeepSeek-V3.yaml
```

Add `cluster_hosts` as a top-level field, for example near `num_nodes` and
`npu_per_node`:

```yaml
cluster_hosts:
  - "172.22.0.xxx"
  - "172.22.0.xxx"
```

##### 2.1.2 Prepare the environment

Install vllm-ascend development dependencies on every cluster host:

```bash
cd /vllm-workspace/vllm-ascend
python3 -m pip install -r requirements-dev.txt
```

Install AISBench on the first host, which is the node with
`LWS_WORKER_INDEX=0`:

```bash
export AIS_BENCH_TAG="v3.1-20261125-master"
export AIS_BENCH_URL="https://github.com/AISBench/benchmark.git"
export BENCHMARK_HOME=/vllm-workspace/vllm-ascend/benchmark

git clone -b ${AIS_BENCH_TAG} --depth 1 ${AIS_BENCH_URL} $BENCHMARK_HOME
cd $BENCHMARK_HOME
pip install -e . -r requirements/api.txt -r requirements/extra.txt -r requirements/response_anomaly.txt
```

If your local image already contains the model, benchmark data, Ascend runtime,
and AISBench, you only need the run-time exports in the next step.

##### 2.1.3 Start each node

Run the script on each node separately. Start worker nodes first, then start
node 0.

On node 1:

```bash
export WORKSPACE=/vllm-workspace
export IS_PR_TEST=false
export CONFIG_YAML_PATH=DeepSeek-V3.yaml
export CONFIG_BASE_PATH=tests/SIT/cases/models/configs/DeepSeek
export LWS_WORKER_INDEX=1

cd $WORKSPACE/vllm-ascend
bash tests/e2e/common/multi_node/run.sh
```

On node 0:

```bash
export WORKSPACE=/vllm-workspace
export IS_PR_TEST=false
export CONFIG_YAML_PATH=DeepSeek-V3.yaml
export CONFIG_BASE_PATH=tests/SIT/cases/models/configs/DeepSeek
export LWS_WORKER_INDEX=0

cd $WORKSPACE/vllm-ascend
bash tests/e2e/common/multi_node/run.sh
```

Internal DP logs are mainly printed to the terminal running `run.sh`. When
`LOG_PREFIX` is set, the shared script also backs up Ascend logs to:

```text
$LOG_PREFIX/node_<LWS_WORKER_INDEX>_plogs/
```

#### 2.2 External DP local run

##### 2.2.1 Add cluster hosts

Edit the external DP config you want to run. For example:

```text
tests/SIT/cases/models/configs/GLM/GLM5_1-W8A8-EP-external.yaml
```

Add `cluster_hosts` as a top-level field, for example near `num_nodes` and
`npu_per_node`:

```yaml
cluster_hosts:
  - "172.22.0.xxx"
  - "172.22.0.xxx"
  - "172.22.0.xxx"
  - "172.22.0.xxx"
```

##### 2.2.2 Prepare the environment

Install vllm-ascend development dependencies on every cluster host:

```bash
cd /vllm-workspace/vllm-ascend
python3 -m pip install -r requirements-dev.txt
```

Install AISBench on node 0:

```bash
export AIS_BENCH_TAG="v3.1-20261125-master"
export AIS_BENCH_URL="https://github.com/AISBench/benchmark.git"
export BENCHMARK_HOME=/vllm-workspace/vllm-ascend/benchmark

git clone -b ${AIS_BENCH_TAG} --depth 1 ${AIS_BENCH_URL} $BENCHMARK_HOME
cd $BENCHMARK_HOME
pip install -e . -r requirements/api.txt -r requirements/extra.txt -r requirements/response_anomaly.txt
```

If your local image already contains the model, benchmark data, Ascend runtime,
and AISBench, you only need the run-time exports in the next step.

##### 2.2.3 Start each node

External DP uses the same shared `run.sh`. Set `CONFIG_BASE_PATH` to the model
family directory containing the config. The config's `dp_load_balancing` field
selects `external_dp/test_external_dp.py`.

Then start non-master nodes first, and start node 0 last. The following example
uses `GLM5_1-W8A8-EP-external.yaml`, which is a 4-node disaggregated prefill
case.

On node 1, node 2, and node 3, set the matching `LWS_WORKER_INDEX`:

```bash
export WORKSPACE=/vllm-workspace
export IS_PR_TEST=false
export CONFIG_BASE_PATH=tests/SIT/cases/models/configs/GLM
export CONFIG_YAML_PATH=GLM5_1-W8A8-EP-external.yaml
export LWS_WORKER_INDEX=1  # Use 2 on node 2, and 3 on node 3.

cd $WORKSPACE/vllm-ascend
bash tests/e2e/common/multi_node/run.sh
```

On node 0:

```bash
export WORKSPACE=/vllm-workspace
export IS_PR_TEST=false
export CONFIG_BASE_PATH=tests/SIT/cases/models/configs/GLM
export CONFIG_YAML_PATH=GLM5_1-W8A8-EP-external.yaml
export LWS_WORKER_INDEX=0

cd $WORKSPACE/vllm-ascend
bash tests/e2e/common/multi_node/run.sh
```

For `GLM5_1-W8A8-EP-external.yaml`, node 0 and node 1 start prefiller ranks,
node 2 and node 3 start decoder ranks, and node 0 also starts the proxy and
benchmark.

##### 2.2.4 Read logs while the test is running

The terminal running `run.sh` prints pytest orchestration logs. For external DP,
AISBench output is also printed on node 0, while rank and proxy stdout/stderr
are written to `EXTERNAL_DP_LOG_DIR`. The default layout is:

```text
/tmp/external_dp_logs/
  node-0/
    rank-0.log
    rank-1.log
    proxy.log
  node-1/
    rank-0.log
    rank-1.log
```

The first line of each rank log records the exact command and environment used
to start that rank. `proxy.log` exists only on the configured proxy node,
usually node 0.

Use a separate log directory when running multiple local experiments:

```bash
export EXTERNAL_DP_LOG_DIR=/tmp/external_dp_logs_pd_local
```

To watch logs in real time, run these commands in another terminal on the
corresponding node:

```bash
# node 0: ranks and proxy
tail -F /tmp/external_dp_logs/node-0/rank-0.log \
        /tmp/external_dp_logs/node-0/rank-1.log \
        /tmp/external_dp_logs/node-0/proxy.log

# node 1: ranks
tail -F /tmp/external_dp_logs/node-1/rank-0.log \
        /tmp/external_dp_logs/node-1/rank-1.log

```

## Scheduling and timeouts

Single-node, multi-card, and multi-node jobs are not serialized with `needs`
or throttled with `max-parallel`. All workloads are submitted at the same time,
and the LWS pods set `schedulerName: npu-scheduler`, which queues pending pods
in FIFO order. This applies to scheduled runs as well as `/ci nightly` and
`/ci weekly` comment-triggered runs. The A3 leg of `/ci nightly all` submits the
whole A3 matrix at once and may hold more pending jobs than can run
concurrently — prefer targeting specific test names when possible.

The cluster does not use a dedicated-night taint, and the workflows no longer
run taint-cleanup steps. The LWS template still sets a `tolerations` entry for
`dedicated=night:NoSchedule` (`tests/e2e/common/multi_node/lws.yaml.jinja2`),
which is inert without the matching taint.

When two branches run at the same time, the concurrency group includes the
`vllm_ascend_branch` input even though both runs are triggered from `main`, so
one branch no longer cancels the other. Log cleanup is also scoped to
`${ASCEND_LOG_PREFIX}/<branch>` and leaves the other branch's in-flight logs
untouched.

Scheduled nightly and weekly runs are dispatched with `request_id` empty and
`test_cases=all`. Nightly and weekly workflows have no in-repo cron trigger;
the external scheduler dispatches them through `workflow_dispatch` with
`-f drain_pr_runs=true`. Before they create any workload, the `setup-vars` job
force-cancels PR-triggered runs of the same workflow whose `run-name` contains
`(PR)`, using `secrets.PAT_TOKEN`. This prevents an earlier PR run from keeping
the shared FIFO queue busy past the nightly or weekly start time. The drain is
opt-in because `request_id` is also empty for a normal manual dispatch; without
`drain_pr_runs=true` a manually started run leaves PR runs alone. `force-cancel`
bypasses the `if: always()` `Post process` step, so LWS resources created by a
force-cancelled run may need to be cleaned up separately.

`_e2e_nightly_multi_node.yaml` separates the test-run budget from the overall
job budget:

- `testcase_timeout` bounds the `Stream logs` step, i.e. the test execution
  window. It defaults to 120 minutes (2h); the weekly A3 multi-node and
  double-node jobs use the same 2h test window.
- `job_timeout` bounds the whole job. It defaults to 360 minutes (6h) for
  nightly runs, while the weekly A3 multi-node and double-node jobs pass 1200
  minutes (20h). The extra headroom covers checkout, LWS creation, NPU queue
  wait, log collection and artifact upload, so the job is not cancelled before
  its logs are uploaded.
- PR-triggered runs ignore these inputs and use a fixed budget: a 240-minute test
  window (1440 minutes when AOP is enabled) inside a 360-minute job (1560 minutes
  with AOP), which leaves 120 minutes of headroom.

## Troubleshooting

**How to obtain more detailed logs to pinpoint problems for multi-node tests?**

- For most issues, the stdout pop-up logs from GitHub Actions are sufficient (this log always represents the logs from the first node).
- If the logs from a first node are no longer sufficient to provide effective logging information, see the summary of your jobs to download log archive for the corresponding test, which includes the framework-side logs and plog information for each node, structured as follows:

  ```text
  .
  ├── node0
  │   ├── root
  │   │   └── ascend
  │   │       └── log
  │   └── var
  │       └── log
  │           └── vllm-deepseek-v3-0f233d-0_logs.txt
  └── node1
      ├── root
      │   └── ascend
      │       └── log
      └── var
          └── log
              └── vllm-deepseek-v3-0f233d-0-1_logs.txt
  ```
