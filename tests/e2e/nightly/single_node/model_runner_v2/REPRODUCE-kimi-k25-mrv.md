# Kimi-K2.5 (W4A8) — Model Runner V1 / V2 可复现配置（A3 单机 16 die）

> 本文件是 `test_kimi_k25_mrv1_mrv2_parity.py` 与
> `tests/SIT/cases/models/configs/Kimi/Kimi-K2.5-W4A8-MRV{1,2}-A3.yaml` 的配套记录。
> 所有数值均为 2027-01-01 在 A3 单机上实测，不是估算。格式遵循仓库现有的 MRV 对比配置写法。

## 1. 镜像

| 项 | 值 |
|---|---|
| tag | `quay.io/ascend/vllm-ascend:v0.30.0-a3` |
| content digest | `sha256:e6c22b94f4ab3634ad20ae4ad28b73b79ef59a1e9eb0372454affd8c186e36a6` |
| local image id | `77aea9096250` |
| 说明 | `docker images --digests` 实测，digest 与 image id 一并留痕，供版本复核 |

## 2. 组件版本（容器内实测）

| 组件 | 版本 |
|---|---|
| vllm | `0.30.0`（commit `ced6857`） |
| vllm-ascend | `0.30.0`（commit `c09d3e20b`） |
| CANN | `9.2.1`（镜像内置；宿主驱动 `26.2.rc1`） |
| torch | `2.10.0+cpu` |
| torch_npu | `2.10.0.post7` |
| Python | `3.12.16` |
| OS（宿主） | openEuler 22.03 LTS-SP4 |

镜像内运行源码（`c09d3e20b`）与代码交付分支（基于最新 `upstream/main`）commit 不同，
属于「实验环境镜像版本」与「代码交付分支」两层，已如实记录；交付 patch 是 add-only，
不修改共享 runtime。

## 3. 硬件

| 项 | 值 |
|---|---|
| 机器 | Atlas 800I A3，单机 |
| NPU | 8 逻辑 NPU / 16 chips，64 GiB HBM per chip |
| 使用方式 | 16 chips 全部占用（TP8 × DP2，EP 跨 rank） |
| 实测稳态单 chip 峰值 | 61,458 / 61,402 / 61,235 MB（spec / MRV2 / MRV1），无 OOM |

## 4. 模型与权重指纹

| 项 | 目标模型 | 投机草稿 |
|---|---|---|
| 来源 | ModelScope `Eco-Tech/Kimi-K2.5-W4A8` | ModelScope `lightseekorg/kimi-k2.5-eagle3` |
| 结构 | `KimiK25ForConditionalGeneration`（`model_type=kimi_k25`，MLA MoE） | `LlamaForCausalLMEagle3`（Eagle3 auxiliary layers 2/30/58） |
| 量化 | W4A8（`--quantization ascend`） | bf16 |
| 分片 | 126 × `quant_model_weights-*-of-00126.safetensors` | 2 |
| safetensors 合计 | 535,846,192,968 B（≈499.1 GiB） | ≈5.92 GiB |
| 目录 apparent size | 535,908,998,197 B | — |
| index `metadata.total_size` | 535,807,534,048 B（279,120 个 weight_map 条目） | — |
| index sha256 | `eaea6655258a65e5fdb90f191d7bba07180247654da4c085040533f958f9da55` | 未采集 |
| config sha256 | `b192afdc6340ee8e5ac16ce6c41af051ce2eb0f4eb6766dd9e394e70de589824` | 未采集 |
| quant description sha256 | `5ee20f6c895989d781a3135c18bdd982cde3fc682b11d9943f36d37ae2f2d760` | — |

权重来自 ModelScope（**非 git 仓库**），因此用 **index 文件 sha256 + config sha256 +
分片数 + 总字节数** 作为可复现的 revision 标识，替代 `master` 这类浮动引用。
这组值只用于标识**架构与量化包的结构指纹**；我们未对 126 个分片逐一计算 sha256，
故**不声称逐分片字节一致**，也不据此推断权重内容等价。`model_type` 仍为 `kimi_k25`，
与任务要求的 K2.5 一致。

## 5. 并行与运行配置

| 参数 | 值 |
|---|---|
| TP / DP / EP | `8 / 2 / enabled`（`--enable-expert-parallel`） |
| 图模式 | `FULL_DECODE_ONLY`，capture sizes `[256,192,160,128,96,64,32,16,8,4,2,1]` |
| 上下文 | `--max-model-len 32768`（官方 2027-01-01 书面确认「就用 32k，不用 128k」） |
| 批 | `--max-num-seqs 256`，`--max-num-batched-tokens 12288` |
| 显存 | `--gpu-memory-utilization 0.9` |
| 前缀缓存 | 关闭（`--no-enable-prefix-caching`） |
| 加载 | `--safetensors-load-strategy prefetch` |
| 前端解析 | `--reasoning-parser kimi_k2`；**vLLM 0.30.0 已移除 `--tool-call-parser`**，改用可判定的确定性 tool_call 文本（官方已书面认可） |
| seed | `42`（server）/ `1234`（parity 用例内请求） |
| 投机组合（独立批次） | `{"method":"eagle3","model":"<draft>","num_speculative_tokens":3,"draft_tensor_parallel_size":1}`，capture sizes 全为 `n*(K+1)=4` 的倍数 |

`--additional-config {"ascend_scheduler_config":...,"torchair_graph_config":...}` 是本镜像
`VllmConfig` 不接受的废弃键，故意不加。

## 6. 完整可复制命令

```bash
IMG=quay.io/ascend/vllm-ascend:v0.30.0-a3
MODEL=Eco-Tech/Kimi-K2.5-W4A8          # 或本地已下载目录，例如 /models/Kimi-K2.5-W4A8
WEIGHTS=/mnt/weight/Kimi-K2.5-W4A8      # 仅当使用本地权重时需要挂载

# 下载（ModelScope，非 git；126 分片，约 499 GiB）
python3 - <<'PY'
from modelscope import snapshot_download
p = snapshot_download('Eco-Tech/Kimi-K2.5-W4A8',
                      local_dir='/mnt/weight/Kimi-K2.5-W4A8', max_workers=12)
print('DONE', p)
PY

docker run -d --name vllm-ascend-a3 --privileged --shm-size 64g \
  -v /dev:/dev \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v /mnt/weight:/mnt/weight \
  --entrypoint bash $IMG -c "exec sleep infinity"

# 容器内任何 python/vllm 调用都走 bash -lc，以便 source CANN set_env.sh。
# 两个 runner 只差 VLLM_USE_V2_MODEL_RUNNER；其余参数逐字相同。
docker exec vllm-ascend-a3 bash -lc '
export VLLM_USE_V2_MODEL_RUNNER=0    # MRV1；改成 1 即 MRV2
export VLLM_USE_V1=1
export HCCL_OP_EXPANSION_MODE=AIV HCCL_BUFFSIZE=1536
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export OMP_PROC_BIND=false OMP_NUM_THREADS=1 TASK_QUEUE_ENABLE=1
exec vllm serve ${KIMI_MODEL_PATH:-Eco-Tech/Kimi-K2.5-W4A8} \
  --host 0.0.0.0 --port 8000 --served-model-name kimi \
  --reasoning-parser kimi_k2 --quantization ascend \
  --safetensors-load-strategy prefetch --trust-remote-code \
  --tensor-parallel-size 8 --data-parallel-size 2 --enable-expert-parallel \
  --max-num-seqs 256 --max-model-len 32768 --max-num-batched-tokens 12288 \
  --no-enable-prefix-caching --gpu-memory-utilization 0.9 \
  --allowed-local-media-path / --seed 42 --async-scheduling \
  --mm-processor-cache-type shm --mm-encoder-tp-mode data \
  --compilation-config '"'"'{"cudagraph_capture_sizes":[256,192,160,128,96,64,32,16,8,4,2,1], "cudagraph_mode":"FULL_DECODE_ONLY"}'"'"'
'
```

冷启动约 7~8 分钟；切 runner 前必须停服并等进程数与 HBM 归零（SIGTERM 后显存稍后才释放）。

### 采集与测试入口（快照模式 · 手工复现步骤，非 CI 现状）

> **适用范围声明**：下面这段是「怎么在专用 16 卡 A3 节点上手工复现一遍」的操作说明，
> **不是对当前 CI 流程的描述，也不表示已有任何 job 在执行这些命令**。本分支没有注册
> nightly / weekly 矩阵条目，也没有为这个用例配置 CI job；这些步骤目前只是文档，
> 由人按需执行。本节所有「job / CI」字样都指**将来若接入**时的前提，不是既成事实。

**这个 pytest 文件不自动起服务、不自动采集**：它需要两个 runner 各自的原始响应快照，
把 499 GiB 权重下载和 8 分钟冷启动留给人手工完成，而不是塞进一次自动化 job。手工步骤：

```bash
cd /vllm-workspace/vllm-ascend
export KIMI_K25_BASE_URL=http://127.0.0.1:8000/v1
export KIMI_K25_PARITY_DIR=/tmp/kimi_k25_parity
export KIMI_MODEL_PATH=/mnt/weight/Kimi-K2.5-W4A8   # 可选，默认 ModelScope 仓库名

# 1) 起 MRV1 服务（见上），等 /health OK
python3 tests/e2e/nightly/single_node/model_runner_v2/test_kimi_k25_mrv1_mrv2_parity.py mrv1
# 2) 停服、等 HBM 归零，起 MRV2 服务，等 /health OK
python3 tests/e2e/nightly/single_node/model_runner_v2/test_kimi_k25_mrv1_mrv2_parity.py mrv2
# 3) 比较两份快照
pytest -sv tests/e2e/nightly/single_node/model_runner_v2/test_kimi_k25_mrv1_mrv2_parity.py
```

快照缺失时测试 **`pytest.fail`（不是 skip）**：**若该用例被接入 CI 或被手动执行**，
缺快照会直接失败，不会出现「全部通过但什么都没测」；这里说的是用例自身的行为，不代表当前有 CI 在跑它。
本分支未在 `.github/workflows/configs/nightly_config.yaml` / `weekly_config.yaml` 注册条目，
保持 add-only、不碰共享 CI 矩阵；**它是手工 / 快照驱动的可复现回归用例，不是 nightly 调度项**，
当前不由本分支的 CI 执行，需要专用 16 卡 A3 节点。要在 CI 跑，需先由 job 按上面命令起服务并完成两侧采集。

## 7. 判定口径

| 维度 | 规则 |
|---|---|
| greedy token | 逐 token 字符串完全一致（硬门禁） |
| greedy logprob | 选中 token `pytest.approx(abs=0.02)`，对齐仓库既有「按用例自定义容差」范式（`test_mtp_logprobs.py:91` 用 `abs=0.1`） |
| fixed-seed non-greedy | **只作诊断数据，不作为门禁**：MRV1/MRV2 RNG 实现不同（#19701 / 官方 2027-01-01 书面确认） |
| 性能 | 任务书第 3 条定性「不得有未解释回退」+ 解释/关联 issue 兜底，无官方数值阈值；`0.05` 只是内部排序默认值 |
| 长上下文 | 32K 量级覆盖即可（官方书面确认不用 128K） |
| 交付件 | 精度数据表、性能原始数据、结论、新增回归用例（任务书第 4 条）；数据与报告随任务广场验收材料/交付附件提交 |

### 回归用例覆盖边界

本 pytest 的 6 条 prompt 只覆盖 **greedy parity + fixed-seed non-greedy 诊断 + 输出可解析性**，
不含投机解码、量化路径对比、性能指标与 HBM 的自动化断言。它负责「有实体、能复现、能比对」，
不是长期 CI 防线。完整证据（24 精度 case、16 性能 case × 3 轮 × 多批次、投机专项、
per-case peak HBM、服务端 `/metrics` 差分、7 条稳定 TTFT 回退）在任务报告与统一 JSON
artifact 中，不在这个 add-only 回归用例里。
