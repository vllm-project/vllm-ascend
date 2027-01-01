# A3 双卡 Qwen4 DFlash2 AV 手动测评

参考 [#20361](https://github.com/vllm-project/vllm-ascend/pull/20361) 的 Sonnet 压测方法，测量 [#27959](https://github.com/vllm-project/vllm-ascend/pull/27959) 开启 AV 后的输出吞吐变化。两组使用相同的模型、软件和请求顺序。

| 组别 | DFlash2 | 辅助隐藏状态 | enable_adaptive_verification |
| --- | --- | --- | --- |
| Fixed（基线） | K=7 | hc_mix | false |
| Adaptive（实验组） | K=7 | hc_mix | true |

在同一个 A3 容器内打开两个 Bash 终端，进入同一个工作目录。终端 A 启动服务，终端 B 发起压测。

```text
生成一次 Sonnet 请求
        |
        v
A 启动 Fixed     -> B 压测并保存结果
        |
        v
A 停止 Fixed，等待双卡释放
        |
        v
A 启动 Adaptive  -> B 压测并保存结果
        |
        v
比较两份 JSON 的 output_throughput
```

## 1. 准备环境和数据

使用 `nightly-main-a3-openeuler` 的固定镜像 [fdb70bb7ab44](https://quay.io/repository/ascend/vllm-ascend/manifest/sha256:fdb70bb7ab444285debdd00c4579568f896e29a749d0b979e876d1c20cf9093a)。保留镜像自带的 vLLM `0.36.0+empty`，在容器内的空目录执行以下命令，只安装一次 vLLM-Ascend。记录提交号，两组共用同一份安装。

```bash
git init vllm-ascend-av
cd vllm-ascend-av
git fetch https://github.com/vllm-project/vllm-ascend.git refs/pull/27959/head
git checkout --detach FETCH_HEAD
git rev-parse HEAD
python -m pip install --no-deps --no-build-isolation -v .
cd benchmarks/scripts/qwen4_av
python - <<'PY'
from importlib.metadata import version
from packaging.version import Version
import vllm, vllm_ascend
print(vllm.__version__, vllm.__file__)
print(version("vllm-ascend"), vllm_ascend.__file__)
assert Version(vllm.__version__).public == "0.36.0"
PY
```

两组都保留 `--hf-overrides '{"aux_hidden_state":"hc_mix"}'`。Ascend 在 0.36.0 上将该字段转发到草稿配置，Qwen4 据此采集混合后的隐藏状态。此版本用指定的上下文长度校准 AV，未单独拟合 KV 读取成本。开启 AV 时检查服务日志中的 `Qwen4 DFlash2 adaptive verification ready: K=7`，然后用第 4 节的计数确认实际裁剪情况。

下文默认按并发 4 测评。复测并发 32 时，两组都将服务参数改为 `--max-num-seqs 32 --block-size 768`，压测参数改为 `--max-concurrency 32`，单独保存结果，避免覆盖并发 4 的数据。

确保两张卡空闲，模型已缓存或可从 ModelScope 访问。两个终端都进入上述 `benchmarks/scripts/qwen4_av` 目录。在终端 A 执行一次。

```bash
npu-smi info
ip -br -4 addr
python -m pip show vllm vllm-ascend

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
export VLLM_USE_MODELSCOPE=True
export PYTHONHASHSEED=0

mkdir -p sonnet_data results
python sonnet.py sonnet_data Eco-Tech/Qwen4-35B-A3B-w4a8c8
wc -l sonnet_data/requests.jsonl
sha256sum sonnet_data/requests.jsonl
```

确认生成 **200 条**请求。该版 vLLM 已移除 Sonnet 入口，因此按[旧版 Sonnet 采样逻辑](https://github.com/vllm-project/vllm/blob/3313825983dad6fd4291986e7f9ba647c059d1ff/vllm/benchmarks/datasets/datasets.py)生成 JSONL，再用 `custom` 回放。模板化后的输入最多 128 token，不固定共享诗行。实际长度保存在 `sonnet_data/dataset.json`。第二组直接复用同一份文件。

## 2. 终端 A 启动服务

填入上一步查到的容器 IPv4 和对应网卡名。第一轮用 `AV=false`。第二轮只改为 `AV=true`，重新执行整段。

```bash
set -o pipefail
local_ip="<LOCAL_SERVICE_IP>"
nic_name="<SERVICE_NETWORK_INTERFACE>"
AV=false

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
export VLLM_USE_MODELSCOPE=True
export PYTHONHASHSEED=0
export ASCEND_RT_VISIBLE_DEVICES=0,1
export VLLM_HOST_IP="$local_ip"
export HCCL_IF_IP="$local_ip"
export GLOO_SOCKET_IFNAME="$nic_name"
export TP_SOCKET_IFNAME="$nic_name"
export HCCL_SOCKET_IFNAME="$nic_name"
export HCCL_NPU_SOCKET_PORT_RANGE=61300-61399
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export HCCL_BUFFSIZE=768
export HCCL_BUFFSIZE_EP=768
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=pinned_mem_register:True
export VLLM_ENGINE_READY_TIMEOUT_S=2400
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800
export VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN=256

vllm serve Eco-Tech/Qwen4-35B-A3B-w4a8c8 \
    --host 127.0.0.1 \
    --port 18440 \
    --served-model-name Qwen4-35B-A3B \
    --trust-remote-code \
    --quantization ascend \
    --dtype bfloat16 \
    --enable-auto-tool-choice \
    --tool-call-parser qwen4 \
    --reasoning-parser qwen4 \
    --limit-mm-per-prompt '{"image":{"count":1,"width":448,"height":448},"video":0}' \
    --data-parallel-size 1 \
    --tensor-parallel-size 2 \
    --pipeline-parallel-size 1 \
    --enable-expert-parallel \
    --data-parallel-address "$local_ip" \
    --data-parallel-rpc-port 19850 \
    --master-addr "$local_ip" \
    --master-port 29950 \
    --block-size 2048 \
    --max-model-len 1048576 \
    --max-num-seqs 8 \
    --max-num-batched-tokens 4096 \
    --gpu-memory-utilization 0.9 \
    --enable-chunked-prefill \
    --enable-prefix-caching \
    --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' \
    --hf-overrides '{"aux_hidden_state":"hc_mix"}' \
    --speculative-config "{
        \"method\":\"dflash\",
        \"model\":\"RadixArk/Qwen4-35B-A3B-Dflash2\",
        \"num_speculative_tokens\":7,
        \"use_local_argmax_reduction\":false,
        \"enable_adaptive_verification\":$AV
    }" \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --additional-config '{"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":true,"enable_fused_mc2":0,"ascend_compilation_config":{"enable_static_kernel":false,"enable_super_kernel":false}}' \
    2>&1 | tee "results/server_av_$AV.log"
```

服务启动后保持终端 A 运行。Adaptive 组需要在 INFO 日志中看到 `Qwen4 DFlash2 adaptive verification ready: K=7`，确认 AV 初始化和图校准完成。

## 3. 终端 B 执行压测

先确认服务就绪。若请求失败，先查看终端 A 的日志。

```bash
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
curl -fsS http://127.0.0.1:18440/v1/models
```

返回的模型名应包含 `Qwen4-35B-A3B`。**终端 B 的 AV 变量只控制结果文件名**，请与终端 A 保持一致。每轮最大并发 4，预热 10 条，正式测量 200 条，每条输出 100 token。测试期间不要向服务发送其他请求。

```bash
set -o pipefail
export VLLM_USE_MODELSCOPE=True
export PYTHONHASHSEED=0
AV=false

vllm bench serve \
    --host 127.0.0.1 \
    --port 18440 \
    --backend vllm \
    --model Eco-Tech/Qwen4-35B-A3B-w4a8c8 \
    --served-model-name Qwen4-35B-A3B \
    --tokenizer Eco-Tech/Qwen4-35B-A3B-w4a8c8 \
    --trust-remote-code \
    --endpoint /v1/completions \
    --dataset-name custom \
    --dataset-path sonnet_data/requests.jsonl \
    --skip-chat-template \
    --disable-shuffle \
    --custom-output-len 100 \
    --max-concurrency 4 \
    --num-prompts 200 \
    --num-warmups 10 \
    --ignore-eos \
    --percentile-metrics "ttft,tpot,itl,e2el" \
    --metric-percentiles "50,95,99" \
    --seed 1 \
    --temperature 0 \
    --save-result \
    --save-detailed \
    --result-dir results \
    --result-filename "sonnet_av_$AV.json" \
    2>&1 | tee "results/sonnet_av_$AV.log"
```

服务停止前，可在终端 B 保存投机计数器快照。快照包含预热和试请求，正式对比使用 bench 写入 JSON 的测量窗口数据。

```bash
curl -fsS http://127.0.0.1:18440/metrics \
    | grep '^vllm:spec_decode' \
    | tee "results/spec_av_$AV.prom"
```

**切换到 Adaptive** 时，先确认 `results/sonnet_av_false.json` 已生成。在终端 A 按 Ctrl+C，等服务退出，用 `npu-smi info` 确认双卡已释放。然后将第 2、3 节中的 `AV=false` 都改为 `AV=true`，按顺序重新执行。重复同一组会覆盖同名文件，请提前保存旧结果。

## 4. 对比两组结果

两轮完成后，在终端 B 复制执行下面的命令。它会检查请求数量和长度，再打印吞吐、延迟和投机指标。

```bash
python - <<'PY'
import json
from pathlib import Path

lengths = json.loads(Path("sonnet_data/dataset.json").read_text())["input_lengths"]
def load(flag):
    path = Path(f"results/sonnet_av_{flag}.json")
    r = json.loads(path.read_text())
    if (r["completed"] != 200 or r["failed"] != 0 or
        r["total_output_tokens"] != 20000 or r["output_lens"] != [100] * 200 or
        r["input_lens"] != lengths or r["output_throughput"] <= 0):
        raise SystemExit(f"请检查请求数、输入输出长度和吞吐量 {path}")
    return r

fixed, adaptive = load("false"), load("true")
print(f"{'Metric':36} {'Fixed':>12} {'Adaptive':>12}")
for key in ["completed", "output_throughput", "request_throughput",
            "mean_ttft_ms", "mean_tpot_ms", "mean_itl_ms", "mean_e2el_ms",
            "spec_decode_acceptance_length", "spec_decode_acceptance_rate",
            "spec_decode_draft_tokens", "spec_decode_verified_tokens",
            "spec_decode_accepted_tokens"]:
    print(f"{key:36} {fixed[key]:12.2f} {adaptive[key]:12.2f}")
gain = adaptive["output_throughput"] / fixed["output_throughput"] - 1
print(f"Adaptive vs Fixed 输出吞吐变化 {gain:+.2%}")
PY
```

- **主要指标**为输出吞吐量（token/s）。收益 = (Adaptive 吞吐量 ÷ Fixed 吞吐量 − 1) × 100%。正值表示开启 AV 后吞吐增加。
- **延迟**看 TTFT（首 token）、TPOT（首 token 后每个输出 token 的平均耗时）、ITL（相邻输出间隔）和 E2EL（端到端耗时）。JSON 中也保存 P50、P95、P99，单位为毫秒。
- **AV 是否减少验证量**可对照草稿数 `spec_decode_draft_tokens` 与验证数 `spec_decode_verified_tokens`。如果两者相等，这轮没有观测到缩减。仅看到验证计数增长无法证明 AV 生效。
- 本次保留 A3 配置的前缀缓存，使用 Qwen4 和 DFlash2 K=7。#20361 使用 Qwen3.8、DSpark K=8 且关闭前缀缓存。只比较本次两组数据，结果仅代表这套配置下的 Sonnet 并发 4 场景。

<details>
<summary>附录 · vLLM Sonnet 采样代码许可（Apache 2.0）</summary>

~~~text
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
~~~

</details>

