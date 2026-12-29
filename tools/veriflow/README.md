# VeriFlow

**面向 LLM 推理服务的自动化批处理验证测试（verification-flow）框架。**

VeriFlow 支持预先定义测试用例列表，然后运行精度 / 性能 / 长稳测试工具（`vllm bench`、`lm-eval`、`evalscope`）/ badcase测试，最后将结果与 YAML 中定义的验收标准进行比对，最终输出报告会汇总哪些测试用例通过、哪些失败以及原因。一次定义测试用例配置文件，多次运行验证，适合于新模型、新vLLM版本在生产上线前的验证测试。

---

## 为什么选择 VeriFlow

- **一个配置文件 = 一个测试项目。** 模型、数据集、节点、默认服务参数以及按顺序排列的测试用例全部通过声明式 YAML 管理。
- **可以让AI帮你写配置文件。**你对AI工具说，请你参考config下的样例，编写一个yaml，要求测试gsm8k和一个性能测试用例（输入2K输出1K），就可以啦。
- **验收标准即数据。** 每个测试用例都包含 `criteria`（`{metric, op, value}`），VeriFlow 会逐条评估并给出每个用例的通过/失败结论。
- **失败不中断。** 编排器会捕获所有失败（服务启动失败、工具报错、标准未达标等）并继续执行，因此每次运行都会产出完整的通过/失败全景。

## 整体流程

```
run_veriflow.py → veriflow.cli → VeriflowOrchestrator (orchestrator.py)
                        │
   每个测试用例：  启动模型服务（VLLMServerManager → NodeManager：本地 | SSH）
                 → 运行测试工具（runners/*） → 收集指标（metrics.py）
                 → 评估验收标准（criteria.py） → 通过 / 失败
                        │
                        └→ ReportGenerator（report.py）：veriflow_report.md
                                                     + veriflow_report.json
                                                     + veriflow_summary.json
```

## 功能特性

| 能力 | 测试工具 | 说明 |
|---|---|---|
| 性能 / 吞吐 | `vllm_bench` | `vllm bench serve`；支持 `random` / `spec_bench` / `sharegpt` / `hf` 等数据集；可扫描输入/输出长度 |
| 精度 | `lm_eval` | 通过 `lm-evaluation-harness` 的 `local-completions` 方式运行；支持完整 `--model_args` 覆盖 |
| 精度 | `evalscope` | `evalscope eval --eval-type openai_api`；**原始数据集本地优先（`datasets/<task>/` 自动下载），处理缓存在 repo 外**；解析报告 JSON 为指标；内置 27 个数据集目录（见 `config/evalscope_benchmarks.yaml`） |
| 性能 | `evalscope_perf` | `evalscope perf`（openai 压测）；TTFT/TPOT/ITL/吞吐统计；`openqa` 等 JSONL 语料驱动 |
| 长稳 | `long_stability` | 在指定 `duration_hours` 内循环运行性能工具；最差指标仍须通过 |
| 前缀缓存 | `prefix_repeat` | **特定重复率 prefix 性能测试**（移植自 benchmarks 项目）：共享前缀负载下两阶段（预热+正式）压测，/metrics 差值实测 prefix cache 命中率 ≈ `repeat_rate` |
| 请求速率寻优 | `vllm_bench` / `long_stability` / `prefix_repeat` | `request_rate: tune_max`：小探针括界 + 全量（真实 prompt 数）确认 + 精细二分，自动寻找满足全部准则的最大请求速率（含运行间静默等待）；同配置用例复用寻优结果；prefix_repeat 用例在生成的**前缀语料**上探测（含缓存预热），与真实负载同分布 |
| 投机解码 | 所有工具 | `spec_method` → `--speculative-config`；可采集 Prometheus 投机解码计数器 |
| 外部服务测试 | 所有工具 | `external_server: {host, port}`：服务已手工启动，veriflow 只测试——不启动、不停止、不做启动清理（仅连通性探测）；或 `{base_url, api_key, model}` 直连 OpenAI 兼容**在线模型服务**（令牌全报告脱敏）。`vllm:`/`external_server:`/`sglang:` 三引擎互斥，同项目只能配一种 |
| 单节点 | — | 本地子进程；支持 CPU / GPU / NPU |
| 多节点数据并行 | — | `deploy.nodes:` 主节点 + 无头工作节点 |
| PD 分离 | — | `deploy.kind: pd_disaggregation`；P/D 分组、Mooncake KV 传输、代理路由 |

## 环境要求

- Python 3.11+
- `pyyaml`、`requests`（`datasets`/`pyarrow`/`modelscope` 经 evalscope 传递安装，见 `requirements.txt`）
- **vLLM** 在 PATH 中可用（`vllm serve` + `vllm bench serve`）。已在 0.19.x 上测试。
- 可选：`lm-evaluation-harness`（用于 `lm_eval`）、`evalscope`（用于 `evalscope`）。若工具缺失，VeriFlow 会优雅降级。
- 可选：昇腾 910B + CANN 环境脚本（存在时自动 source，不存在则跳过——VeriFlow 也支持 GPU/CPU 版 vLLM）。

```bash
pip install -r requirements.txt
```

## 快速开始（本地冒烟）

默认配置 `config/project1.yaml` 会在本地启动 `Qwen3-0.6B` 并运行一个小型 `spec_bench` 测试：

```bash
./run_veriflow.sh                       # 默认配置（config/project1.yaml）
# 或
python3 run_veriflow.py -c project1 -v
```

查看运行结果：

```bash
cat results/run_*/veriflow_report.md    # 人类可读的报告
cat results/run_*/veriflow_summary.json # 代理可读的摘要
echo $?                                 # 0 = 全部通过，非零 = 有失败
```

## 命令行用法

```bash
# 可通过项目名（解析为 config/<name>.yaml）或完整路径指定配置。
./run_veriflow.sh vllm_bench_example           # 按配置文件名
./run_veriflow.sh evalscope_benchmarks         # 按配置文件名
./run_veriflow.sh vllm_bench_example --test-case perf-random-512-128 --limit 8 -v    # 测试指定用例，每个用例子集仅测试8个数据
TORCH_DEVICE_BACKEND_AUTOLOAD=0 nohup bash run_veriflow.sh external_server_example > veri.log 2>&1 &    # 在无NPU卡场景或者不需要veriflow工具拉起vLLM服务的场景，建议使用TORCH_DEVICE_BACKEND_AUTOLOAD=0，避免import torch自动加载NPU相关组件报错。

python3 run_veriflow.py --list-configs                  # 列出可用项目
python3 run_veriflow.py -c vllm_bench_example --list    # 列出模型/数据集/用例
python3 run_veriflow.py -c multi_node_example --dry-run # 预览每个节点的服务+测试命令，不实际启动
python3 run_veriflow.py -c vllm_bench_example --test-case perf-random-512-128 -v
python3 run_veriflow.py -c evalscope_benchmarks --download-dataset all   # 预下载该项目全部数据集
```

| 参数 | 作用 |
|---|---|
| `-c / --config` | 配置文件路径或项目名（`foo` → `config/foo.yaml`） |
| `-p / --project` | 仅运行配置中该名字的项目（缺省 = 配置文件里的项目） |
| `--test-case` | 仅运行指定测试用例（逗号分隔多个） |
| `--results-dir` | 覆盖结果输出目录 |
| `--limit` | 填充统一的 `limit` 字段：evalscope/lm_eval → `--limit`，vllm bench → `--num-prompts`，evalscope perf → `--number`（工具参数块里的显式值优先） |
| `--list` | 列出项目的模型/数据集/测试用例后退出 |
| `--list-configs` | 列出 `config/` 下的项目配置后退出 |
| `--dry-run` | 构建并打印每个节点的 `vllm serve` + 测试命令，不实际启动 |
| `--download-dataset` | 预下载原始数据集到 `datasets/<task>/` 后退出（任务名/配置数据集名，逗号分隔，或 `all`）——用于离线环境准备 |
| `--force` | 与 `--download-dataset` 搭配：删除已有 store 重新下载 |
| `--cleanup` | 启动 vllm 托管项目时，清除残存 `vllm serve` / sglang 进程并删除 torch AOT 编译缓存。**不带 `--cleanup`（默认）只检测**：发现残存即非零退出、提示加 `--cleanup`（保护性地不擅自 pkill）。对 `external_server` 项目无效（它只做连通性探测） |
| `-v / --verbose` | 提高日志详细程度（`-v`、`-vv`） |

**退出码：** 所有测试用例通过时返回 `0`，任一失败则返回非零——便于接入 CI 和代理循环。

**启动保护性检查：** 每个项目运行开始时，按项目引擎类型分支：

- **vllm 托管项目**（配了 `vllm:` 或默认）：默认**只检测**残存 serve 进程（`vllm serve`、`VLLM::*` worker/EngineCore、sglang，pgrep 不杀）。检测到残存且未带 `--cleanup` → 告警并**非零退出**，提示重跑时加 `--cleanup`（避免端口/显存冲突导致的混乱失败，也绝不擅自 pkill 你手动启动的服务）。带了 `--cleanup` → TERM 后 KILL 残存进程，再删除 vLLM torch AOT 编译缓存 `<$VLLM_CACHE_ROOT|~>/.cache/vllm>/torch_compile_cache/torch_aot_compile` 下的**内容**（root 用户即 `/root/.cache/vllm/...`；vLLM 下次启动会重新生成——频繁启停可能损坏该缓存导致下次启动失败，vLLM 自身报错也建议删除它）。检测/清理都 best-effort，失败只记日志；但"检测到残存且无 `--cleanup`"是硬中止。
- **external_server 项目**：**不杀进程、不打 "Startup cleanup" 日志**（`--cleanup` 对它无效）。改为对所有外部端点做**连通性探测**（`GET /health` 或 `{base_url}/models`，~30s 超时）；任一不通 → 报错并**非零退出、不跑任何用例、不写报告**。`vllm:` / `external_server:` / `sglang:` 三种引擎**互斥**，同项目只能配一种；纯 `sglang:` 项目会报错（serving 未实现，请改用 `external_server` 指向已启动的 sglang）。

启动检查仅在实际运行（`run_project`）时触发；`--dry-run` / `--list` / `--download-dataset` 不触发（配置校验仍生效）。退出时 `run_veriflow.sh` 还会兜底清理一次**本次 veriflow 自己启动的** serve 进程（`--cleanup` 只管启动时的残留，与退出兜底互补、不冲突）。

## 配置文件

一个配置文件对应一个客户项目。顶层 YAML 字典（除 `results_dir` / `env` 外）即为项目；文件名（不含扩展名）默认作为项目名。

```yaml
results_dir: results

env:
  ascend_scripts: [/usr/local/Ascend/.../setenv.bash]   # CANN 脚本唯一来源（字符串或列表）；未配置则不 source；路径缺失/source 失败会告警
  HCCL_OP_EXPANSION_MODE: "AIV"                        # 扁平键 = 共享环境变量
  PYTORCH_NPU_ALLOC_CONF: "expandable_segments:True"   # （等价于启动前 shell export）
  vars: { OMP_NUM_THREADS: "10", ...}                  # 嵌套写法，与扁平键等效（冲突时 vars 优先）

nodes:
  local: { host: localhost }                            # host=localhost → 本地子进程
  node0: { host: 10.0.0.10, user: root, key_path: ~/.ssh/id_rsa, nic_name: eth0, ... }

vllm:                  # vLLM 引擎（serve）参数 —— 每个键对应一个命令行参数
  host: 0.0.0.0
  port: 8000
  served_model_name: my-model
  trust_remote_code: true

vllm_bench:            # vllm bench 公共 flag（任意 bench flag，原样透传；建议放在 vllm: 之后、models: 之前）
  max_concurrency: 1
  num_prompts: 8
  ignore_eos: true
  percentile_metrics: "ttft,tpot,itl,e2el"

evalscope:             # evalscope 公共参数（可选）。与数据集/用例级 `evalscope_args:`
                       # 块同 schema（每个键都是 evalscope eval 命令的参数），
                       # 三级逐键深合并：本公共块 < 数据集级 < 用例级
  eval_batch_size: 10
  generation_config: {retries: 5, stream: true, timeout: 600}

mooncake_master:       # Mooncake master 服务（可选）。配置后每个用例的 DRAM/SSD
  host: 10.246.63.49   # 命中率优先取 master 自身 /metrics 的计数器差值（仅指标采集源，
  port: 9003           # 不改变测试流量走向）；host 缺省 127.0.0.1，port 必填

models:
  my-model: { path: /path/to/weights, served_model_name: my-model, trust_remote_code: true }

datasets:
  random:    { dataset_name: random }                   # vllm bench 内置随机提示
  spec_bench:{ dataset_name: spec_bench, dataset_path: ./datasets/spec_bench/question.jsonl, ... }
  gsm8k:     { lm_eval_task: gsm8k, num_fewshot: 5, lm_eval_model_args: "model=...,base_url={base_url},..." }
  gsm8k_es:  { evalscope_args: {generation_config: {max_tokens: 2048},   # 任务名默认=键名 gsm8k
                                eval_batch_size: 3} }
  gsm8k_perf:{ evalscope_perf_dataset: openqa,          # evalscope perf 语料（读 JSONL 的 question 字段）
               dataset_path: datasets/gsm8k,            # 原始仓库目录（自动下载/派生）
               dataset_subset: main, dataset_split: test }

spec_methods:
  baseline: { method: none }
  mtp:      { method: mtp, num_speculative_tokens: 1, enforce_eager: true }

test_cases:
  - name: perf-random-512-128
    model: my-model
    test_tool: vllm_bench        # vllm_bench | lm_eval | evalscope | evalscope_perf | long_stability | prefix_repeat
    dataset: random
    # node 缺省 local、spec_method 缺省 baseline，单机基线用例可省略。
    # 工具参数一律写在工具自己的参数块里：bench 族 → vllm_bench_args
    # （max_concurrency / num_prompts / request_rate ...），evalscope_perf →
    # evalscope_perf_args（parallel / number ...），evalscope → evalscope_args，
    # lm_eval → 数据集的 lm_eval_model_args（并发即其中的 num_concurrent=）。
    request_rate: tune_max      # 可选：tune_max 自动寻优满足全部准则的最大速率
                               # （固定开环速率是普通 bench 参数：vllm_bench_args.request_rate）
    # limit: 8                   # 统一回退字段（CLI --limit 落点）：参数块没给条数时
    #                             # 才生效（evalscope/lm_eval → --limit，bench → --num-prompts，
    #                             # evalscope_perf → --number，prefix_repeat 正式阶段条数）
    duration_hours: 0            # 仅 long_stability 使用
    tool_timeout: 0              # 单次测试工具子进程超时（秒）；默认 0=不限时，正数封顶
    vllm_flags: {}               # 本用例的服务参数覆盖
    vllm_bench_args:             # 本用例的 bench 参数（覆盖 vllm_bench 公共块）
      random_input_len: 512
      random_output_len: 128
    # evalscope_perf_args:       # （evalscope_perf 用例）本用例的 perf 参数，
    #   parallel: 4              # 覆盖数据集级 evalscope_perf_args（逐键、用例胜）
    # evalscope_args:            # （evalscope 精度用例）本用例的 evalscope 参数，
    #   limit: 8                 # 键同公共块，逐键覆盖数据集级
    criteria:                    # 验收标准 → 通过/失败
      - { metric: completed,        op: ">=", value: 1 }
      - { metric: output_throughput, op: ">",   value: 0 }
```

### 推荐配置顺序

`vllm:`（引擎参数） → `vllm_bench:`（bench 公共参数） → `evalscope:`（evalscope 公共参数，可选） → `models:` → `datasets:` → `nodes:` → `spec_methods:` → `test_cases:`。

### 指标命名

- `vllm_bench`：扁平指标，如 `completed`、`output_throughput`、`mean_ttft_ms`、`mean_tpot_ms`、`total_throughput` 等；分位指标按 bench 的 `--metric-percentiles`（默认 `"99"`；如 `"50,99"`）原样透出——`p50_ttft_ms`、`p99_tpot_ms`、`p99.9_itl_ms` 等均可直接用于 criteria。
- `lm_eval`：`<任务>.<指标>`，例如 `gsm8k.exact_match,flexible-extract`、`gsm8k.exact_match,strict-match`。
- `evalscope`（精度）：`<任务>.score`（总分）、`<任务>.num`（样本数）、`<任务>.<指标名>`（如 `gsm8k.accuracy`，大驼峰与 snake_case 均可）、`<任务>.<指标名>.<子集>`，以及评测期性能指标（`<任务>.latency_mean`、`<任务>.n_samples` 等；流式输出含 ttft/tpot）——来自 evalscope 报告 JSON（stdout 结果表作为回退）。
- `evalscope_perf`（性能）：扁平指标 `output_throughput`、`total_throughput`、`request_throughput`、`mean_ttft_ms`、`mean_tpot_ms`、`mean_itl_ms`、`avg_latency_s`、`completed`、`failed_requests`、`duration_s` 等，也可用 `<数据集>.<指标>` 寻址。
- `long_stability`：取多次迭代中的最差值（吞吐取最小，延迟取最大）——稳定性即最差情况仍须通过。
- `prefix_repeat`：`prefix_cache_hit_rate`（正式阶段实测 prefix cache 命中率，≈ `repeat_rate`）、`warmup_prefix_cache_hit_rate`（= `(dp-1)/dp`）、`prefix_cache_hit_tokens`、`prefix_cache_queries_tokens`、`repeat_rate`，外加正式阶段 vllm bench 的全部延迟/吞吐指标。

### 缓存命中率指标公式

自动采集缓存命中率指标。每个用例的实测指标表开头四行为**缓存命中率**（HBM / 外部 / DRAM / SSD），由每个用例正式测试前后两次 `/metrics` 快照的计数器**差值**计算（快照前值即"每用例重置"基线——vLLM 计数器无法经 API 重置）。所有计数器均跨 engine/worker 标签求和（进程内数据并行每个 engine 贡献一行带标签的值）。实现：`veriflow/metrics.py` 的 `collect_cache_hierarchy()` + `cache_hit_info()`。

**HBM / 外部——所有服务器通用**（分母是核心 vLLM prefix-cache 计数器，无论是否接 KV connector 都存在，故 HBM/外部在任何服务器上均可计算）：

- **HBM 命中率** = `prefix_cache_hits_total / prefix_cache_queries_total`
- **外部命中率** = `external_prefix_cache_hits_total / prefix_cache_queries_total`

二者共享同一分母 `prefix_cache_queries_total`，互补地切分全部 prefix 查询（HBM 驻留命中 vs. 经 connector 下降命中）。

**DRAM / SSD——数据源按优先级选择**：配置了顶层 `mooncake_master:` 时**优先**取 Mooncake master 自身 `/metrics` 的计数器差值（许多 vLLM 构建不在自身 `/metrics` 暴露 Mooncake 层计数器——不配 master 这些就采不到，DRAM/SSD 显示 `-`）；否则按本用例哪个 tier 暴露了非零差值判定活跃 connector（仅实际在用的 connector 才会发射这些计数器）。tier 命中占比统一乘以**外部命中率**（即"下降到 connector 缓存的查询份额"）：

- **配置了 `mooncake_master:`（优先）**——数据源为 master 自身 `/metrics`（master 是全局服务，差值覆盖用例窗口内连接它的全部引擎）：
  - **DRAM 命中率** = `mem_cache_hit_nums_ / total_get_nums_ × 外部命中率`（master 未暴露 `total_get_nums_` 时分母取 `mem_cache_hit_nums_ + file_cache_hit_nums_`，此时 DRAM+SSD 恰好完全切分外部命中率）
  - **SSD 命中率** = `file_cache_hit_nums_ / total_get_nums_ × 外部命中率`（分母同上）
- **接 Mooncake**：
  - **DRAM 命中率** = `mem_cache_hit_nums_ / total_get_nums_ × 外部命中率`
  - **SSD 命中率** = `file_cache_hit_nums_ / total_get_nums_ × 外部命中率`
- **接 Memcache**：
  - **DRAM 命中率** = `memcache_get_hits_dram_total / (memcache_get_hits_dram_total + memcache_get_hits_ssd_total) × 外部命中率`
  - **SSD 命中率** = `memcache_get_hits_ssd_total / (memcache_get_hits_dram_total + memcache_get_hits_ssd_total) × 外部命中率`
- **接 UCM**（`cache_lookup_hit_blocks_total` 与 `posix_lookup_hit_blocks_total` 均为多个 engine 相加）：
  - **DRAM 命中率** = `cache_lookup_hit_blocks_total / (cache_lookup_hit_blocks_total + posix_lookup_hit_blocks_total) × 外部命中率`
  - **SSD 命中率** = `posix_lookup_hit_blocks_total / (cache_lookup_hit_blocks_total + posix_lookup_hit_blocks_total) × 外部命中率`

某项分母差值为 0（该 connector 计数器在当前服务器不存在，或本用例无此类活动）时，对应比率记为 `-`（不可测量），绝不会显示误导性的 0%——真正的 0 命中/N 查询会算出 `0.0%`，与此不同。在线模型服务不暴露 `/metrics`，HBM/外部/DRAM/SSD 均为 `-`。

### 比较运算符

`>=  <=  >  <  ==  !=`

**两种自动 FAIL**（防止空洞通过）：工具本身报错/超时 → 全部准则直接判失败；**准则涉及的指标全部为 0** → 同样等同工具错误判失败——过载下全部请求失败时，vllm bench 对空列表取 `np.mean([] or 0) == 0.0`，延迟指标会输出字面量 0，`<=` 类准则不能在这些 0 上通过（速率寻优的探测与用例正式评估共用此规则）。

### 请求速率寻优（`request_rate: tune_max`）

在模型性能测试中，经常需要测试满足特定SLO条件下的最大吞吐。本功能支持在限定TTFT、TPOT等条件下，自动寻优找到最大的request rate，测试出来最大吞吐。

性能用例可以不指定并发数，改用**开环请求速率**驱动负载，并让 veriflow 自动寻找能满足该用例**全部验收准则**的最大速率——寻优完成后再按用例配置的 prompt 数跑正式测试（实现：`veriflow/request_rate_tuner.py`）。

```yaml
test_cases:
  - name: tune-random-ttft
    model: Qwen3
    test_tool: vllm_bench
    dataset: random
    request_rate: tune_max        # 触发寻优（固定速率写 vllm_bench_args.request_rate）
    vllm_bench_args: { random_input_len: 128, random_output_len: 16 }
    criteria:
      - { metric: mean_ttft_ms, op: "<=", value: 20000 }
      - { metric: mean_tpot_ms, op: "<=", value: 2000 }
```

**寻优算法（三阶段）**：核心纪律是**最终速率必须用正式测试自己的 prompt 数确认过**——64 prompt 的探测通过的速率，正式测试（如 100 prompt）可能失败：开环下更长的运行会累积更深的排队。

1. **小探针搜索**：从默认速率开始，每次探测是一次完整的小规模 `vllm bench serve`（开环、无并发上限、`PROBE_NUM_PROMPTS` 条请求），用全部准则判定通过与否——不满足则速率减半，满足则倍增，先括定"最大通过 / 最小失败"边界，再在边界内**粗**二分；边界间隔收窄到 `FULL_SCALE_INTERVAL_THRESHOLD`（默认 2/s）以下即停。
2. **全量确认（仅当正式测试的 prompt 数 > 探测数）**：改用**正式测试的真实 prompt 数**在当前最佳速率上重测。通过 → 该速率在正式测试规模上得到确认；失败 → **回灌**（失败速率作为边界上界），并以真实 prompt 数继续向下搜索，直到找到全量规模下通过的速率。
3. **精细二分**：以真实 prompt 数（未触发全量确认时仍用探测数）在边界内二分，直到间隔 < `RATE_INTERVAL_THRESHOLD`（0.2）；结果取**已确认通过**的最大速率。

若一路降到下限仍无通过，该用例直接 FAIL（不跑正式测试）。工具报错/超时，或准则指标**全为 0**（过载下全部请求失败、bench 输出 0），在探测中均按"该速率不满足"处理。`prefix_repeat` 用例的探测有额外保真处理（`runners/prefix_repeat.py` 的 `prepare_rate_tune_setup`）：先按用例旋钮生成（或复用缓存的）行数 ≥ max(探测数, 正式数) 的前缀语料，并先跑一次预热阶段填充前缀缓存——否则冷缓存的首次探测会假性失败，把整个搜索区间错误地压到起始速率以下；随后探测在该前缀语料上、带正式阶段的协议参数（output_len / temperature 0 / ignore_eos / 跳过 chat template）运行。

**运行间残留（静默等待）**：每次探测之前——以及所有开环用例（`request_rate` 寻优或固定值）正式测试之前——veriflow 先等服务器排空：`veriflow/metrics.py` 的 `wait_for_quiescence` 轮询 `/metrics`，直到 `vllm:num_requests_running` 与 `vllm:num_requests_waiting`（跨引擎标签求和）同时为 0。被 `tool_timeout` 杀掉的过载探测会在服务端留下仍在处理的请求队列；不等排空就开下一轮，下一轮会继承这些排队请求，测到的是残留而不是服务器本身（例如探测 0.75/s 时 TTFT 6.4s、正式测试却 18.8s 的失真）。尽力而为、带超时兜底（`QUIESCE_TIMEOUT_S`，默认 900s）：超时仍忙则响亮告警后照常继续；不暴露这些 gauge 的服务器立即通过；永不阻塞、永不抛错。

**可调参数**（`veriflow/request_rate_tuner.py` 模块级变量，易于人工修改）：

| 变量 | 默认值 | 含义 |
|---|---|---|
| `DEFAULT_REQUEST_RATE` | 8.0 | 寻优起始速率（请求/秒） |
| `MIN_REQUEST_RATE` | 0.05 | 寻优下限——降到它仍无通过则用例直接 FAIL |
| `MAX_PROBES` | 16 | 探测次数上限（防止无限搜索） |
| `RATE_INTERVAL_THRESHOLD` | 0.2 | 停止寻优的速率间隔门槛 |
| `FULL_SCALE_INTERVAL_THRESHOLD` | 2.0 | 边界间隔低于此值即切换到真实 prompt 数确认 |
| `PROBE_NUM_PROMPTS` | 64 | 每次探测的 prompt 数 |

**结果复用**：serve 配置（vllm 参数）+ 负载形状（测试工具 + 数据集及用例级 `prefix:` 覆盖 + 影响负载的 bench 参数；`request_rate`/`num_prompts`/`max_concurrency` 这几个寻优自管旋钮除外）+ 验收准则 + **确认规模**（`max(最终条数, 探测条数)`——不超过探测规模（64）的条数归入同一桶可互相复用；更大的条数单独成键，1000 条的用例绝不复用仅按 64 条确认的速率）完全相同的后续用例，直接复用前面寻到的速率，不重复探测（prefix_repeat 用例命中复用时连前缀语料生成与缓存预热也一并跳过）。

**产物与报告**：每次探测落在 `<用例目录>/rate_tune/probe_NNN/`（bench 日志 + 结果 JSON）；报告总览表新增**请求速率**列，用例详情标注速率及来源（`auto-tuned (N probes[, confirmed at the real prompt count])` / `reused from an earlier identical case`）；`case_result.json` 的 `raw.request_rate_history` 记录每次探测的速率、**prompt 数（探测规模 vs 真实规模）**与结论。

```bash
python3 run_veriflow.py -c request_rate_tune_example --dry-run   # 预览（寻优用例显示占位速率）
./run_veriflow.sh request_rate_tune_example                      # 实跑（寻优 → 正式测试 → 复用 → 固定速率）
```

## 输出文本质量检测（`text_quality`）

自动检测模型输出质量。对 evalscope 精度评测的**逐样本模型最终输出**做启发式检测，用于发现乱码、重复、火星文/异常字符、协议/特殊标记等问题。**结果仅写入报告，不参与 PASS/FAIL 判定。**

- **开关**：写在**每个测试用例**里（`test_cases` 的条目），`text_quality: true` 开启；`false` 或不写为关闭（**默认关闭**）。每个用例独立控制，互不影响。
- **取值**：只接受布尔值 `true` / `false`（`true` 开启；`false` 或不写为关闭）；其它类型（列表、字典等）会报错。
- **适用工具**：仅 `test_tool: evalscope` 的精度用例；其它工具忽略该开关。
- **检测类别**：

  | 类别 | 说明 |
  |---|---|
  | 乱码 `garbled` | U+FFFD、异常控制字符、典型 mojibake 片段、Unicode 非字符 |
  | 重复 `repetition` | 单字符长串、短周期循环、长块复读、重复行 |
  | 火星文/异常字符 `weird` | 私用区/生僻区码位、组合字符（Zalgo）、变体选择符 |
  | 协议/特殊标记 `special` | 语义占位标记、协议控制标记、内容边界标记、通用 pipe 标记 |

最小用法（每个 evalscope 用例显式加开关；不写 = false，默认关闭）：

```yaml
name: my_project
models:
  Qwen: { path: /path/to/weights, served_model_name: Qwen }
datasets:
  gsm8k: {}
  gpqa_diamond: {}
test_cases:
  - name: acc-gsm8k
    model: Qwen
    test_tool: evalscope
    dataset: gsm8k
    text_quality: true        # 开启检测
  - name: acc-gpqa
    model: Qwen
    test_tool: evalscope
    dataset: gpqa_diamond
    text_quality: true        # 开启检测（不写或 false → 不检测）
```

检测汇总会写入报告的 markdown / json / summary；可直接运行的示例见 `config/text_quality_example.yaml`。

## 示例项目

| 配置 | 说明 |
|---|---|
| `config/project1.yaml` | 本地冒烟（spec_bench + vllm_bench）——默认配置 |
| `config/project_my.yaml` | 用户综合项目：7 个 evalscope 精度数据集 + 前缀负载长稳（NPU 部署、服务复用） |
| `config/project_zh.yaml` | 中文注释的最小项目（vllm_bench 公共块 + evalscope 公共块示例） |
| `config/vllm_bench_example.yaml` | vllm bench 使用 `random` 数据集扫描输入/输出长度（512/1k/2k） |
| `config/multi_node_example.yaml` | 2 节点数据并行部署（主节点 + 无头工作节点，dp=2） |
| `config/PD_Disaggregation_example.yaml` | 预填充/解码分离部署（P/D 分组、KV 传输、代理） |
| `config/imeval_example.yaml` | `lm_eval` gsm8k 5-shot 精度测试 |
| `config/evalscope_benchmarks.yaml` | **evalscope 27 个数据集精度目录**（24 个移植自 benchmarks 项目 + piqa / race-high / mbpp_plus）+ gsm8k 精度/性能冒烟对 |
| `config/external_server_example.yaml` | **外部（手工启动）服务测试**：evalscope 精度 + evalscope perf + vllm bench 直接打手工启动的服务（host:port） |
| `config/text_quality_example.yaml` | **输出文本质量检测**（`text_quality: true`）最小示例 |
| `config/external_online_example.yaml` | **在线模型服务测试**（OpenAI 兼容 API）：`base_url` / `api_key` / `model` 直连厂商 API——精度 + 性能 + bench 三用例，另含按用例切换另一家服务的写法（令牌全报告脱敏） |
| `config/long_stability_example.yaml` | **2 小时长稳测试**：`duration_hours` 内循环 vllm bench random（轮间无间隔），取最差一轮指标判定（e2e 已验证：50 轮 / 0 错误 / PASS） |
| `config/request_rate_tune_example.yaml` | **请求速率自动寻优**：`request_rate: tune_max` 探测+二分找最大可满足速率（含复用用例 + 固定速率用例） |
| `config/prefix_repeat_example.yaml` | **前缀重复率性能测试**：`repeat_rate` 共享前缀负载，两阶段（预热+正式）vllm bench，/metrics 实测命中率（单前缀 dp=1 + 用例级 `prefix:` 覆盖 prefix_num/dp=4 两用例） |

可通过 `--dry-run` 不启动任何进程地预览它们：

```bash
python3 run_veriflow.py -c multi_node_example --dry-run
python3 run_veriflow.py -c PD_Disaggregation_example --dry-run
python3 run_veriflow.py -c imeval_example --dry-run
```

## evalscope 精度 + 性能测试（27 个数据集）

`config/evalscope_benchmarks.yaml` 将 benchmarks 项目的 evalscope 评测能力完整移植到 VeriFlow：**27 个精度数据集**（gsm8k、aime25/26、hmmt25、math_500、math_vista、ceval、mmlu_pro、gpqa_diamond、super_gpqa、piqa、race-high、ifeval、ifbench、humaneval、mbpp_plus、livecodebench v6、longbench_v2、bfcl_v3/v4、real_world_qa、mmmu、mmmu_pro、ocr_bench、simplevqa、hle、tau2_bench；其中 24 个移植自 benchmarks 项目，另加 piqa / race-high / mbpp_plus）+ **evalscope perf 性能压测**，全部通过 evalscope CLI 驱动。

### 数据集：工具无关的原始仓库 + repo 外缓存

数据集与测试工具无关：每个数据集的**原始文件**（parquet 等仓库原格式）只存一份，在 repo 内的 `datasets/<task>/`（如 `datasets/gsm8k/main/test-*.parquet`），首次使用时自动从 benchmark registry 的默认仓库下载。精度测试把它作为本地 `dataset_id` 传给 evalscope（HF datasets 会把 `<subset>/<split>-*.parquet` 布局映射为子集/切分，evalscope 对本地路径不产生任何缓存）；性能测试从同一份原始文件派生 JSONL 语料。**所有处理产物都缓存在 repo 外**（默认 `~/.cache/veriflow/`，可用环境变量 `VERIFLOW_CACHE_DIR` 覆盖）。

`modelscope_dataset_id` 解析顺序（满足“优先本地、缺失在线下载”）：

1. 显式路径且存在 → 直接从本地加载；
2. 其他值 → 视为远程仓库 id，原始文件下载到 `datasets/<task>/`；
3. 未设置 → 探测 `datasets/<task>/`（预先放置本地副本即可离线运行）；
4. benchmark registry 默认仓库 id → 自动下载（仅首次）；
5. 回退到 evalscope 内置远端默认（其缓存在 repo 外的 `~/.cache/veriflow/evalscope/`）。

```yaml
evalscope:                                            # 公共参数（可被逐键覆盖）
  eval_batch_size: 10
  generation_config: {retries: 5, retry_interval: 10, stream: true, timeout: 600}

datasets:
  gsm8k:
    # dataset_name: hmmt25    # 仅当键名≠任务名时才需要写（默认任务名=键名）
    # modelscope_dataset_id: /path/to/local      # 可选：本地路径或远程仓库 id
    evalscope_args:                               # 统一参数块（键 = evalscope eval 命令的参数）
      dataset_args: {trust_remote_code: true}     # --dataset-args 内层 payload（自动包任务键 + 注入数据源）
      generation_config: {max_tokens: 2048, timeout: 900}  # 只写与公共块不同的键（按键深合并）
      eval_batch_size: 3                          # 覆盖公共的 10
  gsm8k_perf:                                    # evalscope perf 语料
    evalscope_perf_dataset: openqa               # 插件：openqa 读 JSONL 的 question 字段
    dataset_path: datasets/gsm8k                 # 原始仓库目录（与精度共用同一份数据）
    dataset_subset: main
    dataset_split: test
    evalscope_perf_args: {max_tokens: 256}

test_cases:
  - name: acc-gsm8k
    test_tool: evalscope
    dataset: gsm8k
    evalscope_args:                              # 用例级覆盖（最深层优先）
      eval_batch_size: 20
      generation_config: {timeout: 1200}
      limit: 8                                   # 普通 CLI flag 直接写
```

**`evalscope_args:` 统一参数块**（数据集级与用例级同 schema、同含义——都是 `evalscope eval` 命令的参数；顶层公共块名字保持 `evalscope:`，与 `vllm_bench:`/`vllm_bench_args:` 命名惯例一致）。键分三类：

- `generation_config` / `dataset_args` —— 取 **dict**（结构化 payload，跨层按键深合并）或 **string**（原样透传 CLI 值：整键替换、不合并、不注入）。`dataset_args` 的 dict 是**内层 payload**（如 `{subset_list: [high]}`），veriflow 自动包任务键并注入解析出的数据源 `dataset_id`（raw store 始终是数据的权威来源；payload 里自带 `dataset_id` 会被覆盖并告警）——**推荐 dict 形态**；string 形态则完全照原样传给 `--dataset-args`，数据源自理。
- `dataset_dir` —— 普通键，缺省补 veriflow repo 外缓存目录。
- 其余一切键 —— 普通 evalscope CLI flag（`limit`、`eval_batch_size`、`judge_strategy`、`sandbox`……），尾部通用循环透传（`_`→`-`，`true`→裸 flag）。

**三级覆盖**（逐键深合并，深层优先）：顶层 `evalscope:` 公共块 < 数据集级 `evalscope_args:` < 用例级 `evalscope_args:` 块。合并结果携带 `limit` 时，用例/数据集的 `limit` **字段**被抑制并告警（保证 `--limit` 只发射一次——旧写法里同名双发射会静默取后者，正是曾经的坑）。块内写 `modelscope_dataset_id` 会**直接报错**（它是数据集级字段，不进块）；veriflow 托管的 flag（`model`/`api-url` 等）和其余 `evalscope_` 前缀键从块里丢弃并告警；只应出现在 `dataset_args` 内层的键（`subset_list` 等）写在块顶层会告警但保留（晚失败好过静默跑错子集）。用例级块配在非 evalscope 工具上告警丢弃（evalscope_perf 用 `evalscope_perf_args`）；公共块 flag **不**流向 evalscope_perf 用例（那是另一条命令）。

任务名（`--datasets` 值）取自工具无关的 `dataset_name` 字段（也是 vllm bench 的 `--dataset-name`），未设置时默认等于数据集键名——键名=任务名的数据集（绝大多数）无需再写。

`dataset_path` 支持三种形态：现成 `.jsonl/.json/.txt/.csv` 语料文件（原样使用）；`.parquet` 文件（转成 JSONL 缓存到 `~/.cache/veriflow/perf/`）；原始仓库目录（配合 `dataset_subset`/`dataset_split` 选定 parquet，如 `datasets/gsm8k` + `main`/`test` → 派生 1319 条语料，源文件变化时自动重新生成）。

注意 `max_tokens` + 提示长度必须不超过 vllm `max_model_len`（vllm 会直接拒绝超长请求）。`datasets/` 已加入 `.gitignore`（数据不进 git；已跟踪的 `datasets/spec_bench/` 等不受影响）。

#### 离线（无网）环境运行

```bash
# 联网机器上：预下载该项目引用的全部数据集（也可指定单个任务名/数据集名，逗号分隔）
python3 run_veriflow.py -c evalscope_benchmarks --download-dataset all
python3 run_veriflow.py --download-dataset gsm8k --force   # 删除已有 store 重新下载

# 然后把整个项目目录（含 datasets/）拷贝到无网机器即可直接运行：
python3 run_veriflow.py -c evalscope_benchmarks --test-case acc-gsm8k,perf-gsm8k --limit 8
```

预置的 `datasets/<task>/` 会被运行时解析直接命中（步骤 3），全程零网络；perf 派生语料从原始文件本地生成（无需预拷缓存）。注意：`lm_eval` 工具的数据集（HF datasets 自管缓存）不在该命令覆盖范围内；无网机器上需自备 Python 环境与 evalscope/vllm 等依赖。

### 运行示例

```bash
# gsm8k 精度（--limit 8 快速冒烟；全量 1319 条去掉 --limit）
python3 run_veriflow.py -c evalscope_benchmarks --test-case acc-gsm8k --limit 8

# gsm8k 性能（evalscope perf，含 TTFT/TPOT/ITL）
python3 run_veriflow.py -c evalscope_benchmarks --test-case perf-gsm8k

# 两个用例一次跑完（同一服务签名 → 只加载一次模型）
python3 run_veriflow.py -c evalscope_benchmarks --test-case acc-gsm8k,perf-gsm8k --limit 8

# 完整 27 数据集目录（按需 --test-case 选择；连续同签名用例自动复用服务）
./run_veriflow.sh evalscope_benchmarks
```

多模态数据集（real_world_qa、math_vista、mmmu、mmmu_pro、ocr_bench、simplevqa、hle 多模态部分）需要视觉模型；需要 LLM 裁判的数据集（hle、real_world_qa）与 tau2_bench 的用户模拟器端点请通过用例级 `evalscope_args:` 传入 evalscope 的 `--judge-*` 参数。

## 前缀重复率性能测试（prefix_repeat）

验证 vLLM prefix cache 在"每条请求 input 有 `repeat_rate` 比例共享前缀"负载下的收益（移植自 benchmarks 项目的 repeat_rate 机制，压测客户端换成 `vllm bench serve`）。数据构造与执行分离：

- **数据构造**（`veriflow/prefix_dataset.py`，与压测工具无关）：每条请求 input = `共享前缀 + 3 个唯一 token 断点 + 私有后缀`，`prefix_len = int(input_len × repeat_rate)`。3 个唯一 token 保证每条请求在 `prefix_len` 处立即分叉，实测命中率精确跟踪 `repeat_rate`。生成结果缓存于 `~/.cache/veriflow/prefix_repeat/`（文件名编码全部参数，同参数确定性复用）。
- **两阶段执行**（`veriflow/runners/prefix_repeat.py`，各阶段委托 `VLLMBenchRunner`，落盘 `<case>/prefix_repeat/{warmup,main}/`）：
  1. **预热**：发预热文件（`dp × prefix_num` 行，每行一个共享前缀），`--output-len 1`、并发 = `dp`（闭环，不受 `request_rate` 影响），把前缀灌进服务端 prefix cache；
  2. **正式压测**：发主数据集（`num_prompts` 行），按用例 bench 参数的并发/输出长度压测（协议强制 `temperature 0` + `ignore_eos`）。请求条数优先取合并 bench 参数里的显式 `num_prompts`（如 `vllm_bench:` 公共块），否则用例 `limit` 字段；**全都未指定时正式阶段完全不传 `--num-prompts`**，走 vllm bench 自身默认（`VLLM_BENCH_DEFAULT_NUM_PROMPTS`，1000，镜像自 vllm 源码）。有效条数（显式值或镜像默认）同时决定生成的主文件行数，二者永不错位——文件比请求短会被 vllm bench 的 CustomDataset 过采样（随机复制已有行），而重复行会整体命中缓存、把实测命中率推高到远超 `repeat_rate`，所以未指定时文件按恰好 1000 行生成。寻优的 `final_num_prompts` 同样映射到该有效条数：未指定条数的用例按 1000 条做全量确认。用例可设 `request_rate: tune_max` 让正式阶段开环限速（固定速率写在 bench 参数 `request_rate` 里），寻优探测在前缀语料上进行（见上文"请求速率寻优"）。

  每阶段前后抓服务端 `/metrics` 的 `vllm:prefix_cache_{queries,hits}_total` 差值 → 实测命中率（跨 engine 标签求和；工具无关，对 veriflow 自启 / 外部 / PD 代理服务通用）。

命中率预期（写准则时参考）：

- **正式阶段 ≈ `repeat_rate`**（tokenizer 编解码往返 ± 几个百分点；vLLM 按 block 粒度缓存——把 `prefix_len` 对齐 `block_size` 的整数倍可避免损失，如 block_size 16 + input_len 160 + repeat_rate 0.9 → 144 = 9×16，理论 90%）。变长模式（`random_range_ratio` / `prefix_length_*`）下逐请求 `prefix_len = round(实采长度 × repeat_rate)` 随长度变化，无法逐请求精确块对齐（每条至多损失一个 block），对齐名义长度只对齐平均值。
- **预热阶段 = `(dp-1)/dp`**：每个前缀发 `dp` 份，第 1 份必然冷启动（dp=1 时预热命中率 0 属预期，要写预热准则须 dp>1）。

数据集字段（`datasets.<name>` 的 `prefix_*` 系列）：

```yaml
datasets:
  gsm8k_prefix:
    dataset_path: datasets/gsm8k        # 语料（jsonl/txt 文件或 raw store 目录，同 evalscope_perf）
    dataset_subset: main
    dataset_split: test
    repeat_rate: 0.9                    # 共享前缀 token 占比（"90%" 亦可）
    prefix_input_len: 160               # 定长模式：单条请求 input token 数
    # prefix_length_mean/std 或 prefix_length_min/max  # 变长模式（替代 prefix_input_len）
    # random_range_ratio: 0.2           # 变长模式：以 prefix_input_len 为中心 ±比例 均匀采样
                                        #   [len−int(len×ratio), len+int(len×ratio)]（同 vllm bench
                                        #   --random-range-ratio；需 prefix_input_len，与 prefix_length_* 互斥）
    prefix_output_len: 16               # 正式阶段输出 token 数
    prefix_num: 1                       # 共享前缀种类数（第 i 条用第 i%prefix_num 个）
    prefix_dp: 1                        # 每个前缀在预热文件中重复 dp 份
    prefix_seed: 1024                   # 生成种子（默认 1024）
    # prefix_apply_chat_template: true  # 默认 --skip-chat-template（裸文本使命中率精确=repeat_rate）

test_cases:
  - name: prefix-rr90-dp1
    test_tool: prefix_repeat
    dataset: gsm8k_prefix
    vllm_bench_args:            # 负载参数与其它 bench 用例同通道
      max_concurrency: 2
      num_prompts: 8
    criteria:
      - { metric: prefix_cache_hit_rate, op: ">=", value: 0.75 }   # ≈ repeat_rate 0.9
```

**用例级 `prefix:` 覆盖**：上述旋钮（语料源字段除外）可写在测试用例上逐键覆盖数据集值，未写的键继承数据集——多个用例共享一个数据集、只差个别旋钮时不用再复制整份数据集条目（例如同一语料测多个序列长度：数据集不写 `prefix_input_len`，各用例 `prefix: { prefix_input_len: 21500 / 131000 }`，或 `prefix: { prefix_input_len: 21500, random_range_ratio: 0.2 }` 变长带）。注意：**写进块里的键即生效**（`null`/`0` 表示清除为工具默认值而非继承数据集）；`dataset_path/subset/split` 不可在此覆盖（换语料请另建数据集）；非 prefix_repeat 工具上的 `prefix:` 块与未知键都会告警并忽略。报告的 前缀缓存 行在变长带模式下显示 `input_len=基准（lo~hi）`。注意 `random_range_ratio` 与 bench 参数 `vllm_bench_args.random_range_ratio`（random 数据集的 vllm bench 旗标）同名但通道不同。

```yaml
test_cases:
  - name: prefix-21k-380
    test_tool: prefix_repeat
    dataset: gsm8k_prefix          # 共享旋钮（repeat_rate / output_len / seed ...）
    prefix:
      prefix_input_len: 21500      # 17200 = 1075×block(16)，精确块对齐
  - name: prefix-128k-380          # 同数据集、不同长度：语料缓存按旋钮自动分开
    test_tool: prefix_repeat
    dataset: gsm8k_prefix
    prefix:
      prefix_input_len: 131000     # 104800 = 6550×16
```

服务端需开启 prefix cache（`vllm.enable_prefix_caching`，0.19.x 默认开）。`--dry-run` 会打印两个阶段的命令。完整示例见 `config/prefix_repeat_example.yaml`（单前缀 dp=1 + 4 前缀 dp=4 两用例——后者用 `prefix: { prefix_num: 4, prefix_dp: 4 }` 用例级覆盖，同一 serve 签名复用服务）：

```bash
python3 run_veriflow.py -c prefix_repeat_example --dry-run
python3 run_veriflow.py -c prefix_repeat_example --test-case prefix-rr90-dp1
```

## 跨节点支持

`nodes:` 定义计算节点。`host: localhost`（或空）表示本地子进程；其他主机则通过 SSH 密钥认证驱动（`key_path`，不支持密码）。测试用例的 `node:` 字段决定 vLLM 服务运行在哪个节点上；测试工具在本地运行，并连接对应服务的 `host:port`。

### 多节点数据并行部署

在测试用例上设置 `deploy.nodes:`（节点角色列表）。第一个条目是**主节点**（对外提供 API，做健康检查），其余为**工作节点**（以 `--headless` 启动，不做健康检查）。共享 vLLM 参数（`data_parallel_size`、`data_parallel_address` 等）放在 `vllm:` 下；每个角色的覆盖参数放在对应角色的 `vllm_flags` 下。详见 `config/multi_node_example.yaml`。

### PD 分离部署

`deploy.kind: pd_disaggregation`：预填充（Prefill）和解码（Decode）分别运行在专用节点组上，通过 Mooncake KV 传输层互联，并由一个独立的**代理**进程负责请求路由——测试工具直接压测代理，而非单个 vLLM 实例。`deploy.groups` 列出 `prefill` / `decode` 分组（每组包含 `dp_size`/`tp_size`/部署位置/分组专属 `vllm_flags` 含 `kv_transfer_config` 与环境变量等）；`deploy.proxy` 指定代理脚本路径、所在节点、host/port。VeriFlow 会为每个 DP rank 启动一个 vLLM 进程（自动计算 `ASCEND_RT_VISIBLE_DEVICES`、`--data-parallel-rank`、`--port`），然后启动代理；如未显式指定，预填充/解码路由列表会根据分组自动生成。详见 `config/PD_Disaggregation_example.yaml`。

## 性能优化：服务复用与长运行

- **跨用例服务复用。** 当连续的单节点用例具有相同的**服务签名**（同一节点 + 完全相同的 `vllm serve` 命令：模型、合并后的 vllm 参数、投机方法）时，VeriFlow 会让推理服务保持热启动并直接复用，而不会在每次切换用例时都停止再重新启动（重新启动会重新加载模型）。只有当签名变化、遇到多节点/PD 用例、或整个运行结束时，服务才会停止。例如对同一个模型进行 3 个输入长度扫描只需启动一次服务。
- **单次调用超时。** `tool_timeout`（秒，**默认 0=不限时**；设为正数封顶，如 7200=2 小时）限制每次测试工具子进程的运行时间。对于 `long_stability`，它限制每次迭代的内部工具子进程——整个循环仍按 `duration_hours` 运行，没有外层上限。

## 外部（手工启动）服务测试

模型服务已由人工 / 外部系统启动好时，用例上设置 `external_server`，veriflow 只负责"测试"这一段——**不启动 vllm、不停止 vllm、不做启动清理**（external_server 项目不杀任何进程、不打 "Startup cleanup" 日志；启动时只对端点做连通性探测，不通则报错退出、不跑用例），等 `/health` 就绪后直接对既有服务跑测试：

```yaml
test_cases:
  - name: acc-gsm8k-external
    model: Qwen3                # served_model_name 必须与手工服务一致
    test_tool: evalscope
    dataset: gsm8k
    external_server:            # host 缺省 127.0.0.1（可为远程机器）
      host: 127.0.0.1
      port: 8000                # 必填
      wait_timeout: 600         # /health 就绪等待（秒），缺省 600
    criteria:
      - { metric: gsm8k.score, op: ">=", value: 0.2 }
```

- 顶层 `external_server:` 公共块（与 `vllm:`/`evalscope:` 平级）一旦出现，本项目就是 external_server 项目：**所有用例默认为外部用例**（不写该字段的用例也继承公共块，等同 `external_server: {}`）；用例块逐键覆盖（如 `external_server: {port: 8001}`）。`vllm:` / `external_server:` / `sglang:` 三引擎**互斥**，同项目只能配一种（混配加载即报错）；external 项目下用例不得再配 `vllm_flags` / `deploy` / 非基准 `spec_method`，vllm 项目下用例不得带 `external_server` 键。纯 `sglang:` 项目报错（serving 未实现，改用 `external_server` 指向已启动的 sglang）。
- 用例上的 `node` / `vllm_flags` / `spec_method` 不起作用（它们只用于配置 veriflow 自己要启动的服务）。
- `model.path` 可选：仅作本地 tokenizer（`vllm_bench` / `evalscope_perf` 需要本地分词；vllm bench 用例可通过 `vllm_bench_args.tokenizer` 指定）与缺省模型名。
- 服务不可达时该用例记为失败（带明确的探测错误），不影响其余用例。
- `./run_veriflow.sh` 的退出清理对外部服务运行自动跳过，同样不会杀手工服务。
- 与自管用例可混用；但若清理节点与外部服务同机，veriflow 会告警提示可能误杀——建议外部用例单独放一个项目文件。

**在线模型服务**（`base_url` 形态）：同一个 `external_server` 块也可以指向 OpenAI 兼容的在线服务（ModelScope API-Inference / DashScope 兼容模式 / DeepSeek / SiliconFlow / 内网网关……）——不启动任何 vllm，直接打 HTTP：

```yaml
external_server:                        # 顶层公共块：服务地址 + 令牌
  base_url: https://api.siliconflow.cn/v1   # OpenAI SDK 同款约定，带 /v1
  api_key: sk-xxxxx                       # Bearer 令牌（报告中脱敏）
  wait_timeout: 60
test_cases:
  - name: acc-gsm8k-online
    model: online_model                  # 模型条目可不写 path/served_model_name
    test_tool: evalscope
    dataset: gsm8k
    external_server:
      model: Qwen/Qwen3-8B               # 请求的 model id（覆盖 served_model_name）
    criteria:
      - { metric: gsm8k.score, op: ">=", value: 0.5 }
```

- 就绪探测为 `GET {base_url}/models`（带 Bearer 头）；**401/403 会立刻判为令牌被拒**（快速失败，不跑注定全错的测试），其余任何 HTTP 响应即就绪。
- 令牌按工具投递：`evalscope` / `evalscope_perf` 走 `--api-key`；`vllm bench` 走 `--base-url` + `OPENAI_API_KEY` 环境变量；`lm_eval` 走 `OPENAI_API_KEY`（特殊鉴权可原样写 `lm_eval_model_args`）。**令牌在所有报告/日志中脱敏（`***`）**。
- 四个工具（evalscope / evalscope_perf / vllm_bench / lm_eval）均支持；`base_url` 与 host/port 二选一（base_url 优先，同时出现会告警）。
- 在线服务完整样例见 `config/external_online_example.yaml`（独立的可用项目：精度 / 性能 / bench 三用例 + 按用例切换另一家服务）。

手工启动服务（host:port 形态）的完整示例见 `config/external_server_example.yaml`：

```bash
# 1) 手工启动服务
vllm serve /mnt/d/models/Qwen3-0.6B --host 0.0.0.0 --port 8000 \
  --served-model-name Qwen3 --max-model-len 4096
# 2) veriflow 只做测试（--limit 8 冒烟）
python3 run_veriflow.py -c external_server_example --limit 8
```

## AI 代理集成

- 每次运行都会生成 `veriflow_summary.json`：
  `{run_id, total, passed, failed, [planned_total, complete], failures:[{project, test_case, test_tool, model, node, dataset, reason, failed_criteria, server_log}]}`。
  代理读取这份小文件即可知道哪里失败、服务器日志在哪。
- **报告自带环境与命令信息。** markdown 报告分三章：**1. 用例验收总览**（结果表——含**测试数据量**列，实际完成条数，部分完成（如过载丢请求）时显示 `实际/配置`——加准则与实测汇总）；**2. 测试环境配置**——先给出配置文件 `env:` 块的环境配置（共用变量按 `export K=V` 等效语义列出、`ascend_scripts` 按 `source` 语义列出、每节点 `nodes.<name>.env` 独有覆盖；敏感值如 TOKEN/KEY 一律脱敏，未配置则整节省略），再列 veriflow 启动过的每条 `vllm serve` 命令（连续复用同一热服务的用例归并为"一次启动、服务 N 个用例"；多节点/PD 用例列出全部实例与代理的命令；外部用例列出预启动服务地址与就绪探测），命令可直接复制复现；**3. 用例详情**——每个用例的信息行给出**测试数据量**（该用例实际测试了多少条数据：bench 家族 = 完成请求数，evalscope/lm_eval = 评估样本数；部分完成时 `实际/配置` 标注，`long_stability` 注明 `M 轮 × P 条/轮`，`prefix_repeat` 只计主阶段），验收准则表之后、实测指标之前给出**测试命令**（测试工具的完整执行命令行；`prefix_repeat` 分 warmup/main 两段，`long_stability` 取第 1 轮并注明后续各轮仅 `--seed` 递增；命令在工具运行前即捕获，失败用例同样可见）。`veriflow_report.json` 同步携带每个用例的 `serve` / `tool_commands` / `data_count` 字段、顶层 `environment` 汇总与顶层 `env_config`（脱敏后的 env 块）。
- **报告增量落盘。** 每完成一个测试用例，三份报告产物（`veriflow_report.md` / `.json` /
  `veriflow_summary.json`）就用当前进度重写一次——运行被中断（Ctrl-C、进程被杀、断电）后，
  磁盘上仍保留已完成用例的报告。运行未结束时报告自带进度标记（markdown 中为
  ⚠️ `运行未结束: 已完成 X/N 个用例`，两份 JSON 中为 `planned_total` + `complete` 字段）；
  Ctrl-C 时 CLI 仍会写出最终报告并以 130 退出。
- **工具屏幕输出完整落盘。** 每次测试工具调用都会把完整的 stdout+stderr **实时**写入
  `<run_dir>/<project>/<case>/<tool>/<tool>.log`（头部含时间戳和完整命令行；追加模式），
  即使工具超时被杀，此前打印的一切也保留在文件里；失败用例的 `reason` 会直接给出该文件路径，
  定位问题不再依赖已经滚走的终端输出。服务器日志则在 `<case>/logs/vllm_*.log`。
- 编排器不会因用例失败而抛出异常，而是记录结论并继续执行，因此代理在决定修复和重跑前总能拿到完整的通过/失败全景。
- 失败时退出码非零，便于代理循环（`/loop` 或 CI）检测回归；运行被 Ctrl-C 中断时退出码为 130。

## 项目结构

```
run_veriflow.py / run_veriflow.sh   # CLI 入口
veriflow/
  config.py        # 数据类 + YAML 加载器（NodeConfig、TestCase、Project、deploy 类型等）
  env_utils.py     # source_ascend_env()、build_node_env()、跨节点环境变量派生
  nodes.py         # NodeManager：本地子进程 + SSH 生命周期、健康检查
  vllm_server.py   # VLLMServerManager（含多节点与 PD 部署管理器）、build_serve_command
  orchestrator.py  # VeriflowOrchestrator：每个用例的 serve→test→check→stop；服务复用；每完成一个用例即重写报告（增量落盘）
  runners/
    base.py        # TestRunner 抽象基类、CaseResult、_run_tool()（工具完整输出实时落盘 <case>/<tool>/<tool>.log）、bench_arg/append_flags 助手
    vllm_bench.py  # vllm bench serve
    lm_eval.py     # lm-evaluation-harness（local-completions）
    evalscope.py   # evalscope 精度评测（openai_api + 原始数据集本地优先 + 报告 JSON 解析）
    evalscope_perf.py  # evalscope perf 性能压测（benchmark_summary.json 解析）
    long_stability.py
    prefix_repeat.py  # 前缀重复率两阶段压测（预热灌缓存 + 正式压测，/metrics 命中率差值）
  dataset_store.py # 工具无关的原始数据集仓库（datasets/<task>/ 自动下载）+ repo 外缓存
  prefix_dataset.py # 前缀重复率数据生成（共享前缀 + 3 唯一 token 断点 + 私有后缀；缓存 ~/.cache/veriflow/prefix_repeat/）
  metrics.py       # MetricSet、extract_metrics()（vllm bench / lm_eval / evalscope）、PrometheusCollector
  criteria.py     # Criterion.evaluate() → Verdict
  report.py        # ReportGenerator + TestCaseRecord（md + json + summary）
  cli.py           # argparse CLI（--config、--project、--test-case、--results-dir、--limit、--list、--list-configs、--dry-run、--download-dataset、--force、-v）
config/            # 每个示例项目一个 YAML
datasets/          # 原始数据集仓库（datasets/<task>/，自动下载、gitignore）+ spec_bench 提示数据
results/           # 运行输出（报告、日志、每个用例的 JSON）
```

## 环境说明

- 昇腾 910B + CANN 环境脚本不会自动探测：仅当 YAML `env.ascend_scripts` 显式配置（字符串或列表）时才 source，未配置则不 source；路径缺失 / source 失败会告警。
- vLLM 可执行文件通过 `shutil.which("vllm")` 查找；可通过 `nodes.<name>.vllm_bin` 按节点覆盖。
- 共享环境变量写在顶层 `env:` 块（扁平键，如 `HCCL_OP_EXPANSION_MODE: "AIV"`）或其嵌套 `vars` 下，等价于启动前 shell `export`，完整作用于：veriflow 自身进程（健康检查、/metrics、数据集下载）、每个节点的 vllm serve 进程、以及各种部署形态下本地执行的测试工具（本地 / 远端节点 / 多机 / PD / external server）。YAML 值按 export 语义归一（bool → `"true"`/`"false"`、null → 空串，不会导出 `"True"`/`"None"`）；TOKEN/KEY/SECRET 类变量在 serve 启动日志中自动脱敏。节点专属变量放 `nodes.<name>.env`（优先级最高），扁平键与 `vars` 冲突时 `vars` 优先。`HCCL_IF_IP` 自动从 `local_ip` 派生，`GLOO/TP/HCCL_SOCKET_IFNAME` 自动从 `nic_name` 派生。
- 冒烟测试模型：`Qwen/Qwen3-0.6B`（在线拉取；本地 CPU 备选 `/mnt/d/models/Qwen3-0.6B`）。spec_bench 数据集：`datasets/spec_bench/question.jsonl`（480 条提示）。
- 单元测试：`python3 -m pytest tests/ -v`（366 个用例，覆盖 config / env / criteria / metrics / evalscope / vllm_server / 各 runner 的命令构建 / report / request-rate 调参（三阶段 + 静默等待）/ prefix_repeat；需安装 pytest）。

## 起源说明

本项目由 SpecEval（投机解码评测）项目重构而来。投机解码指标支持作为一项能力保留，但框架现在以项目/用例/验收标准为核心组织。
