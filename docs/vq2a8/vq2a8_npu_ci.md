# VQ2A8 NPU CI 与回归测试指南

导航：[功能与集成](vq2a8_gs32.md) · [吞吐测试](vq2a8_batch_throughput.md) · [精度评测](vq2a8_accuracy.md)

[NPU CI 入口](../../tools/tests/run_vq2a8_npu_ci.py)验证算子数值、路由、并行通信和图执行。
**测试自行加载模型，不连接 HTTP 服务；请使用空闲卡。** 通过所选套件不代表吞吐或答题精度已验收。

## 运行条件

- 在 Linux、Ascend950 的推理环境中，从当前待验证代码的**仓库根目录**执行。
- 使用完整的 DeepSeek-V4 mixed GS32 **source-v3** checkpoint，包含 `config.json` 和
  `model.safetensors.index.json`；VQ2 `out_dim_scale` 的低 13 位须为零。下方使用已准备好的 `scale13zero` 副本。
- 环境中的 vLLM、PyTorch、`torch_npu`、Triton 须匹配；当前 checkout 的 `vllm_ascend_C` 扩展和
  配套 ACLNN 算子须已安装，包括 SAS/QLI AICPU metadata 修复。源码更新后按[标准构建说明](vq2a8_gs32_runtime.md#在目标主机上构建)重建。
- 多卡先按[950DT 部署检查](../source/getting_started/installation.md#installation-multi-node-physical)配置 HCCL：
  `/etc/hccl_rootinfo.json` 必须是可读取的 JSON **文件**，并正确配置 `/lib/route.conf`、`/etc/hixlep`。
  不要用空 JSON 或其他机器的拓扑替代本机配置。

## 新 repack 权重四卡验收

常用 TP4/EP4、MRV2 验收直接运行 `tp4-b64`，已包含六个组件阶段和完整 FFN B64 整模型对照：

```bash
export MODEL=/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero
export TMPDIR=/tmp
export VLLM_RPC_BASE_PATH=/tmp
export VLLM_USE_BREAKABLE_CUDAGRAPH=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

test -f "$MODEL/config.json"
test -f "$MODEL/model.safetensors.index.json"

python tools/tests/check_vq2a8_hccl.py --devices 4,5,6,7
```

HCCL 检查通过后执行：

```bash
python tools/tests/run_vq2a8_npu_ci.py \
  --model "$MODEL" --devices 4,5,6,7 \
  --suite tp4-b64 \
  --result-dir benchmark-results/npu-ci-tp4
```

驱动自动设置各阶段的可见卡和 runner，并先检查当前 checkout、设备、算子 schema 与产物身份，
无需另跑 `--check-native-only`。在命令末尾加 `--dry-run` 可只查看计划，不初始化 NPU、不创建报告，也不验证环境可用性。

B64 用例比较同权重、同拓扑的 eager/graph，覆盖 B1/2/3/5/7/8/16/31/32/63/64、batch 切换和请求先后结束，
检查各 rank 专家归属、实际图回放、token 与 logprob。其短上下文、512-token 调度预算、每 worker 4 GiB KV
用于正确性检查，测试耗时不能当作服务吞吐。repack 前后是不同权重，不要求逐 token 一致。

## 套件选择

沿用上方命令，更换 `--suite`、`--devices` 和结果目录即可。卡数必须恰好匹配；默认 runner 为 V2。

| `--suite` | 卡数 / 示例 devices | 默认阶段数 | 六个组件之外的整模型覆盖 |
| --- | --- | --- | --- |
| `kernels` | 1 / `4` | 6 | 无 |
| `pr`（默认） | 2 / `4,5` | 7 | EP2 eager/decode graph，B1 |
| `nightly` | 2 / `4,5` | 8 | PR 覆盖 + 短/16K/短请求恢复 |
| `tp4-b64` | 4 / `4,5,6,7` | 7 | TP4/EP4 完整 FFN，B1～B64 |
| `dp4-b16` | 4 / `4,5,6,7` | 7 | TP1/DP4/EP4，每 engine B16 |
| `dspark-tp4` | 4 / `4,5,6,7` | 7 | TP4/EP4，DSpark 关闭/开启对照及图回放 |
| `dspark-dp4` | 4 / `4,5,6,7` | 7 | TP1/DP4/EP4，DSpark 关闭/开启对照及图回放 |

所有套件先在**第一张卡**运行六个组件：`activation`、`device_routes`、`full_ffn`、`grouped_operator`、
`ep_routes`、`ep_attention`。对应文件为 `tests/e2e/nightly/test_vq2a8_gs32_<阶段名>.py`。
其中 `full_ffn` 包含独立官方 GMM oracle、中间 FP8/E8M0、混精路由、图捕获/恢复和完整 EP 本地库存 profile。
组件阶段不能替代多卡通信和整模型验收；`nightly` 的 16K 恢复也不代表 256K/1M 已通过。

### DSpark

仅 DSpark 套件需要且允许传 `--dspark-model`；原始 0731 权重用作草稿，GS32 权重仍作为目标模型。
草稿须与目标同源、保留原始 FP8/FP4 格式及真实 `mtp.*` 权重，且 `dspark_block_size=5`：

```bash
DRAFT=/mnt/share/g00872988/DeepSeek-V4-Flash-0731
python tools/tests/run_vq2a8_npu_ci.py \
  --model "$MODEL" --dspark-model "$DRAFT" --devices 4,5,6,7 \
  --suite dspark-tp4 \
  --result-dir benchmark-results/npu-ci-dspark-tp4
```

DP4 改为 `--suite dspark-dp4`。这两项检查每 engine B16、短上下文及实际目标验证/草稿图回放；
更高并发和服务性能见 [DSpark 吞吐指南](vq2a8_batch_throughput_dspark.md)。

### runner 与 EP1 参考

四卡套件仅支持 `--model-runners v2`，不接受 `--single-card-reference`。
`pr`/`nightly` 默认省略可能放不下的 EP1 整模型参考；单卡容量足够时可加 `--single-card-reference`，
它只为已安排的 `ep2-v2` 增加参考。EP2 eager/graph 始终使用同 runner、同拓扑。

`kernels`/`pr`/`nightly` 还可选 `--model-runners v1` 或 `v1 v2`，组件使用首个 runner。
`ep2-v1` 已移出自动计划：`pr --model-runners v1` 只有组件；`nightly` 则为所选 runner 各加一项恢复测试。
需要 MRV1 的完整 EP2 eager/graph 对照时，使用下方单项入口。

## 验收结果

**完整验收要求 `summary.json` 中 `status=passed` 且 `coverage_complete=true`。** 其范围仅为所选套件。

| 退出码 | 含义 |
| --- | --- |
| `0` | 所有阶段通过；也可能是显式接受缺口的 `passed_with_coverage_gaps`，须查看汇总 |
| `1` | 预检、测试或报告校验失败；包括超时、零测试、未接受的 skip/xfail、整阶段全 skip、无效 JUnit 或 FFN profile |
| `2` | 命令行参数错误，例如套件与卡数不匹配 |
| `130` | Ctrl+C / SIGTERM 中断，保留已完成结果 |

任一失败会停止后续阶段，未运行的阶段标为 `not_run`。退出、超时或取消时清理该阶段自己的进程组及 worker。
`--timeout` 默认每个 pytest 阶段 7200 秒；预检单独限时 120 秒，整模型探针子进程仍有 1800 秒内部上限。
仅增大 `--timeout` 不会延长内部上限。

## checkpoint 缺少真实专家组合时

完整 FFN 要求 `vq2_to_vq2`、`vq2_to_mxfp4`、`mxfp4_to_mxfp4` 三种真实组合，
混合图测试还要求**同一层包含三种组合**。缺失默认阻断；`mxfp4_to_vq2` 不属于支持的生产组合。

若仅验收已有组合，可显式加 `--allow-missing-checkpoint-pairs vq2_to_mxfp4` 等选项。
它仅接受指定组合的已识别缺失用例，不能忽略混合层缺失、其他 skip/xfail 或数值失败；每阶段仍须有实际通过用例。
其余检查通过时报告 `passed_with_coverage_gaps`、`coverage_complete=false`，退出码为 `0`，
并在 `coverage_gaps` 保留组合、nodeid 和原因。不能把此状态当作完整覆盖。

## 日志与故障定位

终端会打印 `RESULT_DIR=...`、阶段日志路径、失败退出码及日志末尾。每次创建独立目录：

```text
benchmark-results/npu-ci-tp4/vq2a8-npu-ci-<时间戳>-<随机后缀>/
  summary.json                 # 命令、commit、计数、耗时、状态及证据链接
  environment.log              # 环境版本、加载路径和设备预检
  native-preflight.json        # 算子 schema、可见扩展/OPP 身份与 SHA256
  full-ep-ffn-profile.json      # 本轮完整 EP 本地库存 profile
  <阶段名>.log / .xml          # pytest 日志及 JUnit
  <阶段名>-tmp/                # 内层模型进程日志和报告
```

- 查失败先看阶段 `.log` 和 `summary.json`；“缺少 XML”可能是 pytest 启动或参数解析失败，应结合 `returncode`、`junit_error` 判断。
- 整模型加载/捕获进度要看 `*-tmp/` 内层日志，例如 `ep2-fused.log`、`ep2-full_graph.log`。
  外层 `PROBE_WAIT` 只表示仍在等待，不证明模型正在推进。
- Triton/BiSheng 编译失败时保留 stderr、缓存目录及版本信息，避免先清缓存丢失 IR。
- FFN profile 检查显存和 100 次交替回放；在单卡上选择 EP4 本地库存，不包含四卡通信，也没有自动性能回归阈值。

内部 CI 应归档**整个结果目录**；完整覆盖门禁同时检查上述状态字段。用 `tee` 保存终端输出前设置 `set -o pipefail`。

### 单项重跑

优先参照 `summary.json` 中失败阶段的命令和环境，重跑时为 `--junitxml`、`--basetemp` 另设路径，保留原报告。
也可单卡定位完整 FFN：

```bash
ASCEND_RT_VISIBLE_DEVICES=4 VLLM_USE_V2_MODEL_RUNNER=1 \
python -m pytest -vv -s -x -ra -o addopts= \
  tests/e2e/nightly/test_vq2a8_gs32_full_ffn.py \
  --vq2a8-model "$MODEL"
```

将测试文件换成对应组件即可。单独 pytest 的退出码 `0` 可能包含 skip，正式验收仍须重跑对应一键套件。
没有 NPU 时可先执行 `python -X utf8 tools/run_vq2a8_cpu_tests.py --suite all`，仅验证 CPU 合约，不替代真机验收。

### DP-EP 整模型验收

四卡使用 `dp4-b16`；需要 TP1/DP8/EP8 时手动运行：

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 VLLM_USE_V2_MODEL_RUNNER=1 \
python -m pytest -vv -s -x -ra -o addopts= \
  'tests/e2e/nightly/test_vq2a8_gs32_dp.py::test_gs32_dp_eager_and_decode_graphs[dp8]' \
  --vq2a8-model "$MODEL"
```

两卡可改为 `[dp2]` 和 `ASCEND_RT_VISIBLE_DEVICES=4,5`。DP 用例先加载同卡数 TP/EP eager B1 参考，
再对比 DP eager/graph，检查不均衡负载、空闲 rank 参与和实际 B16 图回放。
每 engine 上限 16：DP4 全局 64、DP8 全局 128；勿与 TP 全局 B64 混为相同容量。

### 其他 EP2 检查

默认 `pr` 不包含 EP2 B64；按需在两张卡上运行：

```bash
ASCEND_RT_VISIBLE_DEVICES=4,5 VLLM_USE_V2_MODEL_RUNNER=1 \
python -m pytest -vv -s -x -ra -o addopts= \
  tests/e2e/nightly/test_vq2a8_gs32_ep.py::test_gs32_ep2_decode_batch_smoke \
  --vq2a8-model "$MODEL"
```

补做 MRV1 的 B1 eager/graph 对照时，将上述环境改为 `VLLM_USE_V2_MODEL_RUNNER=0`，测试 node 改为
`'tests/e2e/nightly/test_vq2a8_gs32_ep.py::test_gs32_ep_real_model_eager_and_graphs_match_single_card[ep2]'`，
并加 `--vq2a8-gs32-ep-skip-single-card`；单卡能容纳整模型且需要 EP1 参考时才省略此参数。
