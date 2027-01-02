# FAQs

## Version Specific FAQs

- [[v0.35.0rc1] FAQ & Feedback](https://github.com/vllm-project/vllm-ascend/issues/26650)
- [[v0.34.0] FAQ & Feedback](https://github.com/vllm-project/vllm-ascend/issues/26812)
- [[v0.34.0rc1] FAQ & Feedback](https://github.com/vllm-project/vllm-ascend/issues/23465)
- [[v0.32.0rc1] FAQ & Feedback](https://github.com/vllm-project/vllm-ascend/issues/19888)
- [[v0.30.0rc1] FAQ & Feedback](https://github.com/vllm-project/vllm-ascend/issues/17748)
- [[v0.26.0rc1] FAQ & Feedback](https://github.com/vllm-project/vllm-ascend/issues/14766)
- [[v0.23.0] FAQ & Feedback](https://github.com/vllm-project/vllm-ascend/issues/12916)
- [[v0.23.0rc1] FAQ & Feedback](https://github.com/vllm-project/vllm-ascend/issues/12238)
- [[v0.22.1rc1] FAQ & Feedback](https://github.com/vllm-project/vllm-ascend/issues/10593)
- [[v0.21.0rc1] FAQ & Feedback](https://github.com/vllm-project/vllm-ascend/issues/9970)
- [[v0.20.2rc1] FAQ & Feedback](https://github.com/vllm-project/vllm-ascend/issues/9586)
- [[v0.19.1rc1] FAQ & Feedback](https://github.com/vllm-project/vllm-ascend/issues/8819)
- [[v0.18.0] FAQ & Feedback](https://github.com/vllm-project/vllm-ascend/issues/8238)

## General FAQs

### 1. What devices are currently supported?

The following devices are supported. See
[Installation > Environment requirements](getting_started/installation.md#installation-environment-requirements)
for the validated hardware and software stack of each release:

- Atlas A2 Products: Atlas 800T A2, Atlas 900 A2 PoD, Atlas 200T A2 Box16, Atlas 300T A2, Atlas 800I A2, and others
- Atlas A3 Products: Atlas 800T A3, Atlas 900 A3 SuperPoD, Atlas 9000 A3 SuperPoD, Atlas 800I A3, and others
- 950PR & 950DT Products: Atlas 850E, Atlas 650E, Atlas 850, Atlas 650, and others
- [Experimental] Atlas Inference Series Products: Atlas 300I Duo and Atlas 200I Pro

Below series are NOT supported yet:

- Atlas 200I A2 (Ascend-cann-kernels-310b) unplanned yet
- Ascend 910, Ascend 910 Pro B (Ascend-cann-kernels-910) unplanned yet

From a technical view, vllm-ascend supports devices if TorchNPU is supported. Otherwise, we have to implement it by using custom ops. We also welcome you to join us to improve together.

### 2. How to get our Docker containers?

You can get our containers at `Quay.io`, e.g., [<u>vllm-ascend</u>](https://quay.io/repository/ascend/vllm-ascend?tab=tags) and [<u>CANN</u>](https://quay.io/repository/ascend/cann?tab=tags).

If you are in China, you can use `daocloud` or some other mirror sites to accelerate your downloading:

```bash
# Replace with tag you want to pull
TAG=v0.9.1
docker pull m.daocloud.io/quay.io/ascend/vllm-ascend:$TAG
# or
docker pull quay.nju.edu.cn/ascend/vllm-ascend:$TAG
```

#### Load Docker Images for offline environment {: #load-docker-images-for-offline-environment }

If you want to use container image for offline environments (no internet connection), you need to download container image in an environment with internet access:

**Exporting Docker images:**

```bash
# Pull the image on a machine with internet access
TAG={{ vllm_ascend_version }}
docker pull quay.io/ascend/vllm-ascend:$TAG

# Export the image to a tar file and compress to tar.gz
docker save quay.io/ascend/vllm-ascend:$TAG | gzip > vllm-ascend-$TAG.tar.gz
```

**Importing Docker images in environment without internet access:**

```bash
# Transfer the tar/tar.gz file to the offline environment and load it
TAG={{ vllm_ascend_version }}
docker load -i vllm-ascend-$TAG.tar.gz

# Verify the image is loaded
docker images | grep vllm-ascend
```

### 3. What models does vllm-ascend support?

Find more details on [<u>supported models</u>](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/support_matrix/supported_models.html).

### 4. How to get in touch with our community?

There are many channels that you can communicate with our community developers / users:

- Submit a GitHub [<u>issue</u>](https://github.com/vllm-project/vllm-ascend/issues?page=1).
- Join our [<u>weekly meeting</u>](https://docs.google.com/document/d/1hCSzRTMZhIB8vRq1_qOOjx4c9uYUxvdQvDsMV2JcSrw/edit?tab=t.0#heading=h.911qu8j8h35z) and share your ideas.
- Join our [<u>WeChat</u>](https://github.com/vllm-project/vllm-ascend/issues/227) group and ask your questions.
- Join our Ascend channel in [<u>vLLM forums</u>](https://discuss.vllm.ai/c/hardware-support/vllm-ascend-support/6) and publish your topics.

### 5. What features does vllm-ascend V1 support?

Find more details on [supported features](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/support_matrix/supported_features.html).

### 6. How to solve the problem of "Failed to infer device type" or "libatb.so: cannot open shared object file"?

Basically, the reason is that the NPU environment is not configured correctly. You can:

1. try `source /usr/local/Ascend/nnal/atb/set_env.sh` to enable NNAL package.
2. try `source /usr/local/Ascend/ascend-toolkit/set_env.sh` to enable CANN package.
3. try `npu-smi info` to check whether the NPU is working.

If the above steps are not working, you can try the following code in Python to check whether there are any errors:

```python
import torch
import torch_npu
import vllm
```

If all above steps are not working, feel free to submit a GitHub issue.

### 7. How does vllm-ascend work with vLLM?

`vllm-ascend` is a hardware plugin for vLLM. Stable releases usually align with the same vLLM version, while RC releases may use the corresponding vLLM final release version. For example, `vllm-ascend` `v0.18.0rc1` matches vLLM `v0.18.0`. For the main branch, we ensure that `vllm-ascend` and `vllm` are compatible at every commit.

### 8. Does vllm-ascend support Prefill-Decode (PD) Disaggregation feature?

Yes, vllm-ascend supports Prefill-Decode Disaggregation feature with Mooncake backend. See the [official tutorial](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/features/pd_disaggregation_mooncake_multi_node.html) for example.

If Mooncake reports `TransferEngine initialization previously failed`, inspect the
first initialization error, correct its cause, and restart the affected process.
The shared transfer engine is published only after initialization succeeds. Once
native construction or initialization fails, further attempts in that process
are rejected because Mooncake `0.3.11.post1` can leak native transport resources
on failure. This guard prevents repeated failures from accumulating resources.
It does not reclaim resources leaked by the first failure.

The upstream cleanup fix, [Mooncake #2332](https://github.com/kvcache-ai/Mooncake/pull/2332),
is included in the `v0.3.12` source. Retrying remains disabled until the minimum
supported dependency includes the fix and repeated-failure cleanup is validated
on Ascend. Installing a newer Mooncake package alone does not disable this guard.

### 9. Does vllm-ascend support quantization method?

Currently, w8a8, w4a8, and w4a4 quantization methods are already supported by vllm-ascend.

### 10. How is vllm-ascend tested?

vllm-ascend is tested in three aspects: functions, performance, and accuracy.

- **Functional test**: We added CI, including part of vllm's native unit tests and vllm-ascend's own unit tests. In vllm-ascend's tests, we test basic functionalities, popular model availability, and [supported features](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/support_matrix/supported_features.html) through E2E test.

- **Performance test**: We provide [benchmark](https://github.com/vllm-project/vllm-ascend/tree/main/benchmarks) tools for E2E performance benchmark, which can be easily re-run locally. We will publish a perf website to show the performance test results for each pull request.

- **Accuracy test**: We are working on adding accuracy test to the CI as well.

- **Nightly test**: we'll run full test every night to make sure the code is working.

For each release, we'll publish the performance test and accuracy test report in the future.

### 11. How to fix the error "InvalidVersion" when using vllm-ascend?

This problem can occur when a development or editable build reports a valid version that differs from the vLLM source it was built from. vLLM Ascend uses the detected vLLM version to select version-specific code paths. For example, suppose the installed vLLM development build reports version `0.32.1`, but was built from the vLLM `0.32.0` source. To make vLLM Ascend select the compatibility path for the vLLM `0.32.0` APIs, set:

```bash
export VLLM_VERSION=0.32.0
```

`VLLM_VERSION` overrides the vLLM version that vLLM Ascend uses for compatibility checks; it does not change the installed version of either package. This may also resolve import errors such as `No module named 'vllm.v1.core.kv_cache_planning'` when that module is not present in the vLLM source version you built. Set `VLLM_VERSION` to the release version that source is based on. See the [versioning policy](community/versioning_policy.md#backward-compatibility) for details.

### 12. How to handle the out-of-memory issue?

OOM errors typically occur when the model exceeds the memory capacity of a single NPU. For general guidance, you can refer to [vLLM OOM troubleshooting documentation](https://docs.vllm.ai/en/latest/usage/troubleshooting/#out-of-memory).

In scenarios where NPUs have limited high bandwidth memory (on-chip memory) capacity, dynamic memory allocation/deallocation during inference can exacerbate memory fragmentation, leading to OOM. To address this:

- **Limit `--max-model-len`**: Reduce the context length if a single request at the configured maximum length cannot fit in the KV cache. This does not guarantee a proportional reduction in reserved on-chip memory.

- **Adjust `--gpu-memory-utilization`**: Lower this fraction to leave more on-chip memory available for other processes. See details in: [vLLM - Inference and Serving - Engine Arguments](https://docs.vllm.ai/en/latest/cli/serve/#-gpu-memory-utilization).

- **Configure `PYTORCH_NPU_ALLOC_CONF`**: Set this environment variable to optimize NPU memory management. For example, you can use `export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True` to enable virtual memory feature to mitigate memory fragmentation caused by frequent dynamic memory size adjustments during runtime. See details in [PYTORCH_NPU_ALLOC_CONF](https://www.hiascend.com/document/detail/zh/Pytorch/700/comref/Envvariables/Envir_012.html).

When multiple instances share a single NPU, set `--gpu-memory-utilization` for each instance as a fraction of **total** on-chip memory, not the memory left by the first instance. For example, on a 64 GiB NPU, two instances at `0.4` each budget 25.6 GiB, leaving 12.8 GiB outside those budgets for overhead and other processes. The 25.6 GiB covers the entire instance. With automatic KV cache sizing, vLLM subtracts model weights, peak activations and other profiled non-KV allocations from this budget. Only the remainder is available for the KV cache.

Start the instances one at a time on distinct ports. Check free on-chip memory with `npu-smi info` before starting the next instance. If free on-chip memory is below the new instance's budget at startup, lower the per-instance utilization budgets or run fewer instances.

### 13. Failed to enable NPU graph mode when running DeepSeek

Enabling NPU graph mode for DeepSeek may trigger an error. This is because when both MLA (Multi-Head Latent Attention) and NPU graph mode are active, the number of queries per KV head must be 32, 64, or 128. However, DeepSeek-V2-Lite has only 16 attention heads, which results in 16 queries per KV—a value outside the supported range. Support for NPU graph mode on DeepSeek-V2-Lite will be added in a future update.

And if you're using DeepSeek-V3 or DeepSeek-R1, please make sure after the tensor parallel split, `num_heads`/`num_kv_heads` is {32, 64, 128}.

```bash
[rank0]: RuntimeError: EZ9999: Inner Error!
[rank0]: EZ9999: [PID: 62938] 2025-05-27-06:52:12.455.807 numHeads / numKvHeads = 8, MLA only support {32, 64, 128}.[FUNC:CheckMlaAttrs][FILE:incre_flash_attention_tiling_check.cc][LINE:1218]
```

### 14. Failed to reinstall vllm-ascend from source after uninstalling vllm-ascend

You may encounter the problem of C/C++ compilation failure when reinstalling vllm-ascend from source using pip. If the installation fails, use `python setup.py install` (recommended) to install, or use `python setup.py clean` to clear the cache.

### 15. How to generate deterministic results when using vllm-ascend?

**Setting `temperature=0` alone does not guarantee identical outputs.** Greedy decoding selects the highest-scoring token at each step. When the scheduler groups a prompt with different requests, small floating-point differences can change which token wins a close comparison. Later tokens then depend on that choice.

If results vary with batch size or request order, check the [Batch Invariance guide](user_guide/feature_guide/batch_invariance.md) for tested models, required operators, and scheduling limitations. This feature is in beta.

1. To use greedy decoding, set `temperature=0` in `SamplingParams`.

    ```python
    from vllm import LLM, SamplingParams

    prompts = [
      "Hello, my name is",
      "The president of the United States is",
      "The capital of France is",
      "The future of AI is",
      ]

    # Create a sampling params object.
    sampling_params = SamplingParams(temperature=0)
    # Create an LLM.
    llm = LLM(model="Qwen/Qwen3-0.6B")

    # Generate texts from the prompts.
    outputs = llm.generate(prompts, sampling_params)
    for output in outputs:
      prompt = output.prompt
      generated_text = output.outputs[0].text
      print(f"Prompt: {prompt!r}, Generated text: {generated_text!r}")
    ```

2. Set the following environment parameters:

    ```bash
    export LCCL_DETERMINISTIC=1
    export HCCL_DETERMINISTIC=true
    export ATB_MATMUL_SHUFFLE_K_ENABLE=0
    export ATB_LLM_LCOC_ENABLE=0
    ```

### 16. How to fix the error "ImportError: Please install vllm[audio] for audio support" for the multi-modal models?

Some multi-modal models requires the `librosa` package to be installed. You need to install the `qwen-omni-utils` package to ensure all dependencies are met. For Qwen-omni, run `pip install qwen-omni-utils`.
This package will install `librosa` and its related dependencies, resolving the `ImportError: No module named 'librosa'` issue and ensuring that the audio processing functionality works correctly.

### 17. How to troubleshoot and resolve size capture failures resulting from stream resource exhaustion, and what are the underlying causes?

```output
capture_begin:../torch_npu/csrc/core/npu/NPUGraph.cpp:230 NPU function error: c10_npu::acl::AclmdlRICaptureBegin(capture_stream_, capture_mode), error code is 207008
[Error]: Stream resources are insufficient.
[PID: ...] Insufficient_Stream_Resources(EL0009): The stream resources are insufficient.
```

When vllm-ascend recognizes this capture-time stream-resource signature in the error text, it re-raises the error with targeted guidance for ACL graph sizing and mitigation.

Recommended mitigation strategies:

1. Upgrade to a newer HDK/CANN stack if one is available for your environment. Recent releases improve ACL graph capacity, so older workarounds may no longer be necessary.
2. Manually reduce the configured graph sizes, for example: '{"cudagraph_capture_sizes":[size1, size2, size3, …]}', or lower `max_cudagraph_capture_size`.
3. If your workload is mostly uniform decode, try ACLGraph's `FULL` or `FULL_DECODE_ONLY` mode instead of the `PIECEWISE`.
4. If you use `PIECEWISE` or `FULL_AND_PIECEWISE` and still hit this failure after upgrading, set `cudagraph_capture_sizes` manually according to your real workload and reduce the configured coverage.
5. If you are debugging a startup failure, temporarily disable graph mode (`cudagraph_mode="NONE"` / `enforce_eager=True`) to confirm the issue is capture-related.

Root cause analysis:
ACL graph capture can still fail when the runtime resources required by the selected graph sizes exceed what the current software/hardware stack can provide. This is most visible in `PIECEWISE` scenarios because the number of captured graphs scales with model depth and capture-size coverage. vLLM Ascend applies capture-size pruning for selected hardware profiles. If capture still fails, upgrade the matching HDK/CANN stack or reduce the configured graph sizes explicitly. The runtime guidance is intentionally narrow: it is only added when capture fails with the confirmed stream-resource signature above.

### 18. How to install custom version of TorchNPU?

TorchNPU will be overridden when installing vllm-ascend. If you need to install a specific version of TorchNPU, you can manually install the specified version of TorchNPU after vllm-ascend is installed.

### 19. On certain systems (e.g., Kylin OS), docker pull may fail with an invalid tar header error

On certain operating systems, such as Kylin OS, you may encounter an `invalid tar header` error during the `docker pull` process:

```text
failed to register layer: ApplyLayer exit status 1 stdout: stderr: archive/tar: invalid tar header
```

This is often due to system compatibility issues. You can resolve this by using an offline loading method with a second machine.

1. On a separate host machine (e.g., a standard Ubuntu server), pull the image for the target ARM64 architecture and package it into a `.tar` file.

    ```bash
    export IMAGE_TAG=v0.10.0rc1-310p
    export IMAGE_NAME="quay.io/ascend/vllm-ascend:${IMAGE_TAG}"
    # If in China region, uncomment to use a mirror:
    # export IMAGE_NAME="m.daocloud.io/quay.io/ascend/vllm-ascend:${IMAGE_TAG}"

    # Pull the image for the ARM64 platform and save it
    docker pull --platform linux/arm64 "${IMAGE_NAME}"
    docker save -o "vllm_ascend_${IMAGE_TAG}.tar" "${IMAGE_NAME}"
    ```

2. Transfer the image archive

   Copy the `vllm_ascend_<tag>.tar` file (where `<tag>` is the image tag you used) to your target machine.

### 20. Why am I getting an error when executing the script to start a Docker container? The error message is: "operation not permitted"

`--shm-size` sets the size of `/dev/shm`; it does not itself require a privileged container. Check which operation reports "operation not permitted". For NPU access, pass the required device nodes with `--device` and ensure the container user can access them. If the failure is caused by insufficient shared memory, increase `--shm-size` instead.

### 21. How to set SOC_VERSION when building from source on a CPU-only machine?

When building from source (e.g. `pip install -e .`), the build may try to infer the target chip via `npu-smi`. If `npu-smi` is not available (common in CPU-only build environments), you must set `SOC_VERSION` manually before installation.

You can use the defaults from `Dockerfile*` as a reference. For example:

```bash
# Atlas A2
export SOC_VERSION="ascend910b1"

# Atlas A3
export SOC_VERSION="ascend910_9391"

# Atlas 300I
export SOC_VERSION="ascend310p1"

# 950PR&950DT Products
export SOC_VERSION="<value starting with ascend950>"
```

### 22. Why does TPOT increase drastically as concurrency grows?

When testing a vLLM server, one may find that TPOT increases as concurrency increases (for example, TPOT increases by 0.5 ~ 1ms when concurrency increases by 4). This phenomenon is normal in most cases. However, sometimes TPOT may increase dramatically (10 to 100ms for example) as concurrency grows. This is possibly caused by [**PREEMPTION**](https://docs.vllm.ai/en/latest/configuration/optimization/#preemption) in vLLM.
Generally, when your server hits KV cache limits, vLLM tries to free KV cache of requests to ensure sufficient space for other requests, which is called preemption in vLLM. When a request is preempted, the default behavior is to recompute the KV cache of this request again in the future, which is why the performance might drop significantly. There are several ways to verify this:

- vLLM usually logs stats on your server. You might see metrics like `NPU KV cache usage: 99.0%`. When reaching 100%, it triggers preemption.
- When launching a vLLM server, you will see logs like `NPU KV cache size: 66340 tokens` and `Maximum concurrency for 16,384 tokens per request: 4.05`. These are estimated KV cache capacity for a single DP group. You can adjust the overall request traffic according to this.

Preemption cannot be avoided completely since KV cache usage always has a limit. But there are methods to reduce the chances of preemption. As is suggested in [**PREEMPTION**](https://docs.vllm.ai/en/latest/configuration/optimization/#preemption), the core strategy is to increase available KV cache. For example, one can increase `--gpu-memory-utilization` or decrease `--max-num-seqs` && `--max-num-batched-tokens`.

### 23. How do I choose between single-node and multi-node deployment?

Single-node deployment is recommended when the model fits within the memory of a single node's NPUs. For models like Qwen3-32B (BF16), which requires 4 × 64GB cards, multi-NPU within a single node (TP) is sufficient. Multi-node deployment is only needed when the total NPU count exceeds a single node's capacity.

### 24. What quantization method should I use?

- **BF16**: Best accuracy, highest memory footprint. Use for accuracy-critical applications or when memory is sufficient.
- **W8A8**: Good balance of accuracy and memory reduction. Use for large models (e.g., 32B) on memory-constrained hardware.
- **W4A8/W4A4**: Maximum memory reduction. Suitable for deploying larger models on smaller hardware configurations, with some accuracy trade-off.

### 25. What is the difference between FIA and PA operators for attention?

FIA (Fused Infer Attention) is the default attention operator in vLLM Ascend. In some batch-size settings (particularly medium concurrency), FIA may exhibit suboptimal performance. The PA (Page Attention) operator can be manually enabled via `pa_shape_list` in `--additional-config`. When the runtime batch size matches a value in `pa_shape_list`, the framework switches to PA. This is a temporary tuning knob — future FIA optimizations will make this parameter obsolete.

### 26. Why do host pinned memory allocations fail with 207001 / EL0018 "out of memory" when the host still has free memory? {: #faq-host-pinned-memory-207001 }

```text
torch.OutOfMemoryError: allocate_host_memory_slowpath:
  ../torch_npu/csrc/core/npu/CachingHostAllocator.cpp:252
  NPU function error: aclrtMallocHostWithCfg, error code is 207001

[Error]: EL0018 Resource_Error_Insufficient_Host_Memory:
  Failed to allocate 134217728 bytes (128MB) host memory requested by
  the RUNTIME module. rtsMallocHost execution failed,
  reason=driver error: out of memory
```

`207001` (TorchNPU) and `EL0018` (CANN runtime) report the same failed host
pinned allocation.

**Root cause:** the Ascend driver backs host pinned memory with 2 MB compound
pages, so one 128 MB request needs 64 contiguous 2 MB blocks. On a host that
also runs long-lived large host-memory consumers, the remaining free memory is
mostly 4 KB fragments, and the kernel can rebuild 2 MB blocks only by
compaction, which needs CPU time. When the supply of 2 MB blocks reaches zero,
the allocation fails even though hundreds of GB are still free. The failure can
occur while a worker starts or while the service is running, and it is a
host-side problem: `free -g` and `dmesg` look normal and every NPU stays
healthy.

**Mitigation:**

**Step 1: check how many 2 MB blocks the host still has free.**

```bash
# Free 2 MB blocks in every Normal zone. The buddy order follows the page size:
# 4 KB pages use order 9, 64 KB pages (common on ARM64 servers) use order 5.
ps=$(getconf PAGESIZE 2>/dev/null || echo 4096)
awk -v ps="$ps" 'BEGIN {o = 0; while ((2 ^ o) * ps < 2097152) o++} $4 == "Normal" {s += $(5 + o)} END {print s + 0}' /proc/buddyinfo
```

Compare the result with a known-good value from the same host: a healthy
idle 2-3 TB host reports several thousand, and a 1 TB server proportionally
less. Close to zero means the next pinned allocation will probably fail.

**Step 2: if the number is low, check where the host memory went.**

```bash
free -h
```

When `free` is small while `buff/cache` is large, reclaim the file cache.
Only page cache, dentries and inodes are dropped; process memory and pinned
memory are not affected:

```bash
# Needs root; if the shell is not root, use:
#   echo 3 | sudo tee /proc/sys/vm/drop_caches
echo 3 > /proc/sys/vm/drop_caches
```

**Step 3: merge the fragmented 4 KB pages back into 2 MB blocks.**

```bash
# Needs root; if the shell is not root, use:
#   echo 1 | sudo tee /proc/sys/vm/compact_memory
echo 1 > /proc/sys/vm/compact_memory
```

Run the check from step 1 again. The count normally recovers within seconds
to a couple of minutes; start the service after it is back to the healthy
range.

**Step 4: once the service is up, check `free -h` again.** If `free` is still
small, clear the cache to give the memory back:

```bash
# Drops clean file cache only; the running service keeps its memory.
# Needs root; if the shell is not root, use:
#   echo 3 | sudo tee /proc/sys/vm/drop_caches
echo 3 > /proc/sys/vm/drop_caches
```

The next weight load will be slower, because the weights have to be read
from storage again.

Steps 2 and 3 are most effective right before a (re)start, because weight
loading fills the page cache again and compaction recovers the blocks only for a
short while.

### 27. Why is prefix cache reuse low when requests share a long prefix?

For hybrid GDN and KDA models with prefix caching enabled, reuse requires a
recurrent-state checkpoint within the shared prefix. With the default retention
interval of `0`, a cold request may leave its replay checkpoint in its unique
suffix. A later request with a different suffix may then recompute the shared prefix.

For this workload, try adding [`--prefix-cache-retention-interval None`](https://docs.vllm.ai/en/latest/configuration/engine_args/#-prefix-cache-retention-interval)
to the serving command (Prefill in a PD deployment). Denser retention can
increase cache use. Compare against the default using fresh prefixes in each
run. Record prefix-cache hits, time to first token (TTFT), and cache usage.

### 28. Why does the container fail to start with a Glibc version error? {: #faq-glibc-version-error }

{% include "getting_started/installation/ascend_docker_runtime_glibc_faq.inc.md" %}

### 29. How do I configure HugeTLB to avoid slow host-offloaded Engram or PLE startup under memory fragmentation or tight host RAM? {: #faq-engram-hugetlb }

When models with large host-offloaded embedding tables (such as DeepSeek-V4.1-Flash
Engram, HY V4 Flash Engram, or Qwen4 Exp PLE) offload tables to host memory on
Ascend A2, A3, or 950DT&950PR servers (especially x86_64 hosts with IOMMU
enabled), every backing page is registered with CANN via `aclrtHostRegisterV2`
(`ACL_HOST_REG_MAPPED`). On fragmented hosts or hosts where checkpoint loading
fills the OS page cache, transparent huge pages (THP) can trigger direct memory
compaction and silently fall back to base pages (typically 4 KiB or 64 KiB
depending on the host kernel), severely slowing host registration.

Automatic HugeTLB selection requires a vLLM Ascend build containing
[#29379](https://github.com/vllm-project/vllm-ascend/pull/29379) for native UVA
(`SharedUvaBuffer` / `HostUvaBuffer`), and a compatible `deep-ep-ascend` `p5+`
wheel for 950DT&950PR DeepEP CPU offload (`EngramBuffer`). Each allocation path
falls back automatically when a HugeTLB pool is absent or too small:

| Allocation path | Fallback sequence |
| :--- | :--- |
| **`SharedUvaBuffer`** (A2/A3/A5 shared UVA) | 1 GiB HugeTLB `memfd` -> 2 MiB HugeTLB `memfd` -> THP `memfd` (or THP-enabled `/dev/shm` when `shmem_enabled=[never]` and `MADV_COLLAPSE` is unsupported) -> `SharedMemory` |
| **`HostUvaBuffer`** (A2/A3/A5 private UVA, e.g. `DP=1`) | 1 GiB anonymous HugeTLB -> 2 MiB anonymous HugeTLB -> anonymous THP -> `aclrtMallocHost` |
| **`deep-ep-ascend` `p5+`** (950DT&950PR DeepEP CPU offload) | 1 GiB HugeTLB `memfd` -> 2 MiB HugeTLB `memfd` -> THP `memfd` -> temporary file in `/dev/shm` |

During HugeTLB/THP allocation, the allocating thread applies best-effort
`MPOL_INTERLEAVE` across all allowed NUMA nodes (and attempts to restore its
previous memory policy afterward) so pools balanced across sockets can be used
evenly. For model-specific pool sizes (for example, DeepSeek-V4.1-Flash A5 MXFP
vs A2/A3 W4A8/W8A8 vs BF16), see
[DeepSeek-V4.1-Flash Section 10.5](tutorials/models/DeepSeek-V4.1-Flash.md#engram-hugetlb-faq).

#### Choosing between 1 GiB HugeTLB, 2 MiB HugeTLB, and THP

| Backing option | Reboot needed? | Best suited for | Sizing & trade-offs |
| :--- | :--- | :--- | :--- |
| **1 GiB HugeTLB** | Usually yes on x86_64 (`GRUB_CMDLINE_LINUX`); runtime allocation may work on fresh aarch64 hosts | Servers with >= 1 TiB RAM and ample headroom | Minimizes page-table entries and IOMMU/SMMU mappings; rounds each table >= 1 GiB up to a 1 GiB multiple |
| **2 MiB HugeTLB** | No (runtime sysfs write, subject to free contiguous memory) | Fragmented hosts or tight-RAM hosts (e.g., 768 GiB–1 TiB) | Reduces compaction and base-page fallback risk with negligible rounding waste; recommended default when rebooting is impractical |
| **THP fallback** | No | Multi-tenant hosts that cannot reserve fixed HugeTLB pools | Keeps all host RAM flexible, but remains vulnerable to fragmentation under heavy page-cache pressure |

!!! warning "Tight host RAM, transient staging buffers, and shared HugeTLB pools"
    - **Ordinary RAM deduction:** Reserved HugeTLB pages are unavailable for
      ordinary allocations (`MemAvailable`) while reserved—they cannot be used
      by worker processes, weight-loading buffers, OS page cache, or DRAM KV
      cache. Avoid over-reserving on tight-RAM servers (for example,
      768 GiB–1 TiB), or leave HugeTLB at `0` if ordinary RAM headroom is
      insufficient.
    - **Transient staging peak:** Some offload paths (such as 950DT&950PR
      DeepEP CPU offload) briefly hold pageable CPU staging tensors alongside
      the shared host table during startup; reserve enough ordinary RAM for
      both worker overhead and staging buffers.
    - **Other HugeTLB consumers (Memcache / Mooncake / multi-instance):** If
      Memcache, Mooncake Store, or additional model instances on the same host
      also consume explicit HugeTLB pages, add their page counts separately per
      page size. Writing `nr_hugepages` sets the **total** pool size and can
      shrink existing reservations.
    - **Fallback behavior:** An undersized HugeTLB pool falls back
      automatically rather than failing immediately, but startup can still fail
      if ordinary RAM or `/dev/shm` is exhausted by the fallback.

#### Preflight: check supported HugeTLB page sizes and allowed NUMA nodes

Before reserving pages, verify which HugeTLB sysfs pools exist on your kernel
(for example, 64 KiB base-page arm64 kernels may expose different HugeTLB sizes
than 4 KiB kernels) and which NUMA nodes your process is allowed to allocate on:

```bash
getconf PAGESIZE
cat /sys/kernel/mm/transparent_hugepage/hpage_pmd_size
ls -d /sys/kernel/mm/hugepages/hugepages-*
grep Mems_allowed_list /proc/self/status
```

Only use Option A or Option B below when the corresponding `hugepages-2048kB`
or `hugepages-1048576kB` directory exists.

#### Option A: Reserve 2 MiB HugeTLB pages (no reboot, recommended baseline)

Runtime reservations can partially succeed even when the write exits `0`;
always verify the actual `nr_hugepages` and per-NUMA `free_hugepages` counts
afterward. On a host with heavy file page cache, flushing reclaimable caches
and triggering compaction first often helps free contiguous 2 MiB blocks:

```bash
# Optional on fragmented hosts with heavy file page cache:
# sync && echo 3 | sudo tee /proc/sys/vm/drop_caches && echo 1 | sudo tee /proc/sys/vm/compact_memory

# Example (DeepSeek-V4.1-Flash):
#   950DT&950PR official MXFP -> 196 GiB (100352 x 2 MiB)
#   A2/A3 W4A8 or W8A8        -> 212 GiB (108544 x 2 MiB)
echo 100352 | sudo tee /sys/kernel/mm/hugepages/hugepages-2048kB/nr_hugepages
```

#### Option B: Reserve 1 GiB HugeTLB pages (for ample-RAM hosts)

On hosts with enough contiguous free memory (commonly fresh aarch64 nodes), you
can save the current host-wide `nr_hugepages` target and attempt runtime
allocation:

```bash
ORIG_1G=$(cat /sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages)
# Example (DeepSeek-V4.1-Flash):
#   950DT&950PR official MXFP -> add 208 GiB (208 x 1 GiB); on TP4/TP8 also add 6 GiB (3072 x 2 MiB) for <1 GiB scale shards
#   A2/A3 W4A8 or W8A8        -> add 224 GiB (TP1-4) or 256 GiB (TP8)
echo $((ORIG_1G + 208)) | sudo tee /sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages
```

On x86_64, smaller-RAM hosts, or long-running servers, runtime 1 GiB allocation
often adds `0` or only a partial pool (for example, reaching 100 instead of
`ORIG_1G + 208`) even when hundreds of GiB are free: a 1 GiB page requires
262,144 contiguous 4 KiB pages, so a single unmovable kernel page (slab, page
table, driver/IOMMU mapping, or pinned buffer) blocks that 1 GiB region.
Running `drop_caches` only reclaims file page cache and cannot relocate
unmovable kernel pages, so it rarely fixes runtime 1 GiB allocation (unlike
2 MiB HugeTLB).

- **To use 1 GiB HugeTLB reliably**, reserve the total pool at boot in
  `GRUB_CMDLINE_LINUX`—for example `hugepagesz=1G hugepages=208` (or `224` /
  `256` per your model's sizing table, plus any pre-existing host
  reservations)—regenerate the GRUB configuration, and reboot.
- **If runtime 1 GiB allocation only obtains a partial pool and you cannot
  reboot**, restore `hugepages-1048576kB/nr_hugepages` to `"$ORIG_1G"` (`0` if
  the pool started empty) so newly added unused 1 GiB pages do not remain
  locked out of `MemAvailable` without shrinking pre-existing reservations,
  then use **Option A (2 MiB HugeTLB)** instead:

```bash
echo "$ORIG_1G" | sudo tee /sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages
```

#### Container and Kubernetes notes

- Shared UVA and DeepEP use `memfd_create(MFD_HUGETLB)`, and private UVA uses
  anonymous `MAP_HUGETLB`; **no `hugetlbfs` mount** is required inside the
  container (ensure the container has `CAP_IPC_LOCK` or `hugetlb_shm_group`
  permission if restricted by host policy).
- In Kubernetes, set matching page-size-specific `requests` and `limits`
  (for example, `hugepages-2Mi: 196Gi` or `hugepages-1Gi: 208Gi`; request both
  `hugepages-1Gi` and `hugepages-2Mi` when using a mixed pool). Docker cgroup
  hugetlb limits use separate daemon/flag syntax.
- HugeTLB reduces allocation and `aclrtHostRegisterV2` registration overhead;
  parallel checkpoint loading handles cold disk-read latency when OS page cache
  is cold.

#### Verify HugeTLB usage

1. Check worker startup logs:
    - `SharedUvaBuffer`: look for `Shared Engram registration start ... shm=memfd:huge1g:...`
      or `shm=memfd:huge2m:...` paired with a matching `end ... rc=0` line.
    - `HostUvaBuffer` (private UVA): check `/proc/<pid>/smaps` for
      `KernelPageSize: 1048576 kB` / `2048 kB` and the host pool counters below.
    - `deep-ep-ascend` (`p5+`): look for
      `Engram shared CPU table ready: backing=huge1g` (or `backing=huge2m`;
      newer builds also report `hugepage_coverage=100.0%` when `smaps` is
      readable).
2. Inspect both global and per-NUMA pool counters (unlike `/proc/meminfo`, this
   covers mixed 2 MiB + 1 GiB pools and reserved pages). Check
   `free_hugepages - resv_hugepages` before startup, while serving, and after
   shutdown:

```bash
for size in 2048 1048576; do
    pool="/sys/kernel/mm/hugepages/hugepages-${size}kB"
    [ -d "$pool" ] || continue
    echo "$pool"
    grep -H . "$pool"/{nr_hugepages,free_hugepages,resv_hugepages}
    for node in /sys/devices/system/node/node*/hugepages/hugepages-"${size}"kB; do
        [ -d "$node" ] || continue
        grep -H . "$node"/{nr_hugepages,free_hugepages}
    done
done
```

### 30. How do I troubleshoot Engram host-offload registration errors (207001 / 507899 / 107000 / 207000) or startup stalls? {: #faq-engram-registration-errors }

When `--engram-config '{"cpu_offload":true,...}'` is enabled, each worker
registers the host-offloaded Engram tables with CANN via `aclrtHostRegisterV2`
(and related driver memory-mapping calls). Use the table below to identify the
most common error codes and startup stalls:

| Symptom / CANN return code | Likely root cause | Recommended actions |
| :--- | :--- | :--- |
| **`rc=207001`** (`EL0018`, `aclrtHostRegisterV2` or `aclrtMallocHostWithCfg`) | (1) Host 2 MiB physical memory fragmentation or insufficient free host RAM; or (2) per-rank / device page-table or in-chip AP / HBM mapping exhaustion when every rank registers ~200+ GiB on 4 KiB base pages (common with `TP=1` on A2/A3 or older HDK). | Check `free -h` and `/proc/buddyinfo` per [FAQ #26](#faq-host-pinned-memory-207001); pre-allocate 2 MiB or 1 GiB HugeTLB ([FAQ #29](#faq-engram-hugetlb)) to cut page-table entries by 512×–262,144×; on A2/A3, increase `TP` (e.g., `DP8/TP2` or `DP4/TP4`) to reduce per-rank registered bytes; verify HDK version. |
| **`rc=507899`** (`aclrtHostRegisterV2 failed: rc=507899`, or `AclrtMapMem` / `devmm_msg_to_agent_mem_map ret=-22`) | Ascend driver / DevMM internal mapping failure: either host UVA registration is unsupported on the current HDK/driver, or per-device DevMM mapping resources are exhausted after registering very large host tables (can also surface during `profile_run` / expandable segments or be followed by device heartbeat loss). | Inspect `dmesg` and `/var/log/npu/slog/` for `devmm`, `halMemMap`, or heartbeat errors; enable HugeTLB ([FAQ #29](#faq-engram-hugetlb)); increase `TP` to reduce per-rank mapped host memory; align HDK/driver and CANN to the validated stack in [Environment requirements](getting_started/installation.md#installation-environment-requirements). |
| **`rc=107000` / `rc=207000`** (`ACL_ERROR_INVALID_PARAM` or unsupported flag) | Older HDK/CANN driver rejecting registration flags (such as pinned or read-only flags) or unaligned mapping length/address. | Align HDK/CANN and vLLM Ascend to a validated release (current builds use `ACL_HOST_REG_MAPPED` (`0x2`) with page-aligned HugeTLB sizes) and verify no custom patches override registration flags. |
| **Long startup stall at `Shared Engram registration start`** (no immediate error) | Silent fallback to 4 KiB base pages under host memory fragmentation or heavy page cache—most severe on x86_64 Ascend 950 hosts with IOMMU enabled, where registering ~189 GiB on 4 KiB pages can take 10–20+ minutes. | Check backing page size in logs/smaps and pre-allocate 2 MiB or 1 GiB HugeTLB pages ([FAQ #29](#faq-engram-hugetlb)). |

**Step-by-step triage:**

1. **Identify the failing rank, table, and return code** in the worker logs:
   look for `Shared Engram registration start` / `end` lines (which report
   global rank, layer, table `codes`/`scales`, `bytes`, `shm`, `elapsed`, and
   `rc=`). An unmatched `start` shows which call stalled or aborted.
2. **Check host memory, fragmentation, and HugeTLB status**: run `free -h`,
   the `/proc/buddyinfo` check in [FAQ #26](#faq-host-pinned-memory-207001), and
   the HugeTLB pool check in [FAQ #29](#faq-engram-hugetlb).
3. **Check kernel and Ascend driver logs** (essential for `507899` and device
   heartbeat errors):

```bash
dmesg -T | grep -iE 'devmm|ascend|davinci|heartbeat|oom' | tail -n 50
grep -rnE '507899|207001|107000|207000|EL0018|devmm|halMemMap' /var/log/npu/slog/ 2>/dev/null | tail -n 50
```

4. **Reduce per-rank registration pressure and verify the stack**:
   - Enable 2 MiB or 1 GiB HugeTLB ([FAQ #29](#faq-engram-hugetlb)).
   - If the error occurs with `TP=1` (where every rank maps the entire Engram
     table), test a higher `TP` (for example `DP8/TP2` or `DP4/TP4`) so each
     rank registers proportionally fewer host bytes.
   - Verify device health (`npu-smi info`) and confirm your HDK/driver and CANN
     versions match [Environment requirements](getting_started/installation.md#installation-environment-requirements).
