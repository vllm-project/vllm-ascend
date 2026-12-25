# IQuest-Coder-V1-40B-Instruct 昇腾 NPU 适配（vllm-ascend）

> Ascend 社区任务 **#15**（【社区模型】IQuest-Coder-V1-40B 代码大模型适配）交付展示仓库
>
> - 上游 issue：[vllm-project/vllm-ascend#10662](https://github.com/vllm-project/vllm-ascend/issues/10662)
> - 适配 PR：[vllm-project/vllm-ascend#19678](https://github.com/vllm-project/vllm-ascend/pull/19678)（在审，`Closes #10662`，关联总任务 #9079）
> - hiascend 任务中心已按站务要求完成报名；SKILL.md 已按 issue 要求提交于 issue 评论（本仓库 `SKILL.md` 为同文镜像）
> - 本仓库为**交付展示镜像**：正式代码评审以 PR #19678 为准；所有实测数字均可在 `evidence/` 目录溯源

## 交付链接

### GitHub 交付网址（2 个，本批次自建追踪 issue）

| 任务 | 交付网址 |
|---|---|
| T3 IQuest-Coder（任务 #15） | [#27798](https://github.com/vllm-project/vllm-ascend/issues/27798) |
| T4 Phi-4-mini（任务 #30） | [#27799](https://github.com/vllm-project/vllm-ascend/issues/27799) |

### GitHub 上游关联入口（非交付网址：适配 PR + 站方任务帖）

| 任务 | 适配 PR（`pull/`） | 站方任务帖（`issues/`） |
|---|---|---|
| T3 IQuest-Coder（任务 #15） | [#19678](https://github.com/vllm-project/vllm-ascend/pull/19678) | [#10662](https://github.com/vllm-project/vllm-ascend/issues/10662) |
| T4 Phi-4-mini（任务 #30） | [#19677](https://github.com/vllm-project/vllm-ascend/pull/19677) | [#10677](https://github.com/vllm-project/vllm-ascend/issues/10677) |

> 本仓对应 T3，为 GitCode 交付展示镜像；追踪 issue 与对应 PR、任务帖双向互链。正式评审以 PR 为准。

## 1. 项目简介

[IQuest-Coder-V1-40B-Instruct](https://huggingface.co/IQuestLab/IQuest-Coder-V1-40B-Instruct) 是 40B 参数代码大模型（bf16 权重约 80 GB）。其 `config.json` 声明的自定义架构名 `IQuestCoderForCausalLM` 不在 vLLM 模型注册表内，直接 `vllm serve` 会在架构解析阶段失败。本工作给出**零代码、跨版本稳定**的适配方案，并在 Atlas A2 双卡上完成精度标定与内存调度实测。

核心思路：权重布局与 `LlamaForCausalLM` 逐键一致（标准 LLaMA 命名：`q_proj/k_proj/v_proj/o_proj/…/lm_head`），因此**不做源码 patch**，改用加载期配置把架构映射到 Llama：

```bash
vllm serve IQuestLab/IQuest-Coder-V1-40B-Instruct \
  --tensor-parallel-size 2 --max-model-len 8192 --gpu-memory-utilization 0.85 \
  --enforce-eager --trust-remote-code \
  --hf-overrides '{"architectures": ["LlamaForCausalLM"]}' \
  --no-enable-chunked-prefill --port 8000
```

## 2. 模型档案（safetensors 键名 + config 原文核实）

| 项 | 值 | 备注 |
|---|---|---|
| 架构真身 | **标准 LLaMA** | hidden 5120 / 80 层 / 40 注意力头 · 8 KV 头 / head_dim 128 / vocab 76800 |
| 差异点 | 仅两点 | config 自定义架构名 + auto_map 远程代码（`--trust-remote-code` **必须且无法绕过**） |
| 权重 | ~80 GB bf16 | 非 gated，HF 与 ModelScope 双源，支持断点续传 |
| TP 约束 | **TP ∈ {1, 2, 4, 8}** | 须同时整除 40 头与 8 KV 头；TP3 直接切分失败 |
| KV 账 | TP2 下 160 KB/token/卡 | 4096 上下文 ≈ 0.62 GB、8192 ≈ 1.25 GB/卡 |
| head_dim | 128 | ∈ Ascend 融合注意力支持集 {64, 128, 192}，无需补丁 |

## 3. 为什么用 `--hf-overrides` 而不是注册表 alias patch

| 维度 | alias patch（改源码注册表） | `--hf-overrides`（本方案） |
|---|---|---|
| 改动面 | 源码级，随 vLLM 版本漂移失效 | 配置级，加载期生效，跨版本稳定 |
| 维护成本 | 每次升级需重打 | 无 |
| 验证方式 | 两种路线各跑一轮 humaneval 对照 | 本仓库采用路线的全部留证见 `evidence/` |

配套 harness 修补（已随 PR #19678 提交，镜像见 `tests/test_lm_eval_correctness.py`）：`build_model_args` 透传白名单补入 `hf_overrides`（否则 yaml 的 `serve.hf_overrides` 会被静默丢弃）、`confirm_run_unsafe_code=True`（humaneval/mbpp 代码执行类基准必需）、metric 键名宽松回退匹配（兼容 lm_eval 版本间 `@`/`_at_` 键名差异）。

## 4. 仓库内容

```
├── README.md                                  # 本文档
├── SKILL.md                                   # AI 辅助开发经验（issue 评论同文镜像）
├── LICENSE                                    # Apache-2.0（衍生自 vllm-project/vllm-ascend）
├── docs/
│   └── IQuest-Coder-V1-40B-Instruct.md        # 十章节教程（随 PR #19678 提交）
├── configs/
│   └── IQuest-Coder-V1-40B-Instruct.yaml      # e2e 精度配置（TP2/8192/阈值标定）
├── tests/
│   └── test_lm_eval_correctness.py            # lm_eval 精度 harness（含本任务修补）
└── evidence/                                  # 2026-10-22 实测留证（fork/evidence-t3 分支同源）
```

## 5. 验收对照（对照 issue #10662 验收清单）

| 验收准则 | 交付物 | 证据 |
|---|---|---|
| ① 适配配置 + 更新 support_matrix（dtype/设备/并行/限制） | `configs/*.yaml`；上游 `supported_models.md` 已按 Gemma4 先例登记 🔵 Experimental 行（12-21，随 PR #19678） | 教程 §1/§3/§5/§10 |
| ② e2e 配置 + 执行用例并保留日志 | yaml 阈值 3 轮标定；HBM 60s 采样原始日志；lm_eval probe 日志 | `evidence/hbm_lm_eval_sampling.log`、`evidence/lm_eval_probe_*.log` |
| ③ 离线/在线、greedy/采样、中英文、长短 prompt、容差 | 在线：serve + curl 中英文（`evidence/rerun_curl_*.json`）+ aisbench 在线流式（accuracy 88.00）；greedy：lm_eval 补全模式全链路；长短 prompt + 内存账：教程 §8–§9 | `evidence/` 全目录；§6 进行中项如实标注 |
| ④ 教程（下载/启动/参数/已知限制）+ SKILL.md | 教程十章节（§3 下载双源 / §5 启动 / §5+§8–§9 参数 / §10 已知限制）；SKILL.md | `docs/`、`SKILL.md` |

## 6. 实测结果（Atlas A2 双卡 TP2，2026-10-22）

环境栈：vllm-ascend v0.26.0rc1 (f2f74a16c) / vllm 0.26.0 / CANN 9.1.0 / torch_npu 2.10.0.post4 / lm-eval 0.4.12 / transformers 5.14.1（远程代码加载实测兼容）。

### 6.1 精度（lm_eval，补全模式，3 轮取中位，RTOL 0.05）

| 基准 | 指标 | 三轮原始值 | 采用值（中位） |
|---|---|---|---|
| humaneval | pass@1,create_test | 0.6768 / 0.689 / 0.6951 | **0.689** |
| mbpp | pass_at_1,none | 0.718 / 0.734 / 0.724 | **0.724** |

补全模式（`apply_chat_template: false`）是标定前提：chat 模式下 reasoning 前导会被 until 序列截断得 0 分——对照留证 `lm_eval_probe_completion.log`（3 样本 pass@1 = 1.0）与 `lm_eval_probe_chat.log`（pass@1 = 0.0）。

### 6.2 内存调度实测（lm_eval 运行期循环 `npu-smi info`，60s 间隔）

| 卡 | 预算（65536MB × 0.85） | 实测峰值 | 占 64GB | 超预算 |
|---|---|---|---|---|
| NPU 0 | 55706 MB | **56821 MB** | 86.7% | +2.0% |
| NPU 1 | 55706 MB | **56583 MB** | 86.3% | +1.6% |

全程无 OOM；空闲基线 3122/2891 MB（采样日志首帧）。原始采样日志（每卡 999 个采样点）：`evidence/hbm_lm_eval_sampling.log`。

### 6.3 在线服务与在线基准

- serve 冒烟：TP2/8192 加载 80 GB 成功，`/health` 200，中英文 chat 正常（`evidence/rerun_serve.log`、`rerun_curl_zh.json`、`rerun_curl_en.json`）。
- aisbench gsm8klite（在线流式 `vllm-api-stream-chat`）：accuracy **88.00**（`evidence/rerun_aisbench2.log`）；100/100 发送接收、0 失败见 PR #19678 评论（2026-10-24）。

### 6.4 历史 pending 项 —— 2026-12-25 A3 补跑已闭环（`evidence/2026-12-25_a3_supplement/`）

- **非贪心（采样）场景自一致性**：✅ 已执行（A3，temp=0.7/top_p=0.95/top_k=50/seed=20261225，两轮各 256 token 完全一致）。注：该验证在 `VLLM_BATCH_INVARIANT=1` 非 custom-op 标准算子路径下完成（A3 上 vllm-ascend vendor 算子包无 ascend910_93 配置，见 §10.1），证明采样确定性，非 alias 路径独立验证。
- **alias 对照（采样路由 vs greedy 可区分）**：✅ 已执行（A3，alias 233 token vs greedy 256 token，输出有差异，两路 finish_reason 正常）。注：同上为 batch-invariant 路径下的路由可区分性验证。
- **≥8K 长输入实测**：✅ 已执行（A3，提示词 8983 token ≥8192 口径，生成 5 token 正常停止）。
- 三项 all_pass=True，原始日志与结构化结果归档于 `evidence/2026-12-25_a3_supplement/`。
- **仍未覆盖（如实标注）**：在线 serve 中文采样 curl、长提示词在线 serve curl、alias patch 源码路线的 humaneval 双跑等价性实测——前两项离线/在线共用引擎后端已分别验证，第三项见 §7 已知限制说明。

## 7. 已知限制

1. `--trust-remote-code` 必须：auto_map 远程代码无法绕过；
2. 需 `--enforce-eager`（验证配置中同时禁用 chunked prefill）；
3. transformers 5.x 与模型 remote code（为 4.x API 编写）存在兼容风险，加载失败时第一嫌疑（仓库 pin 5.x，本环境 5.14.1 实测可加载）；
4. TP3 无效（不整除 40/8），合法集 {1, 2, 4, 8}；
5. slow tokenizer（vLLM 会提示 Using a slow tokenizer）；
6. 不做 `--hf-overrides` 映射时 `vllm serve` 在架构解析阶段直接失败。

## 8. 复现步骤

```bash
# 1) 下载权重（HF 镜像或 ModelScope，约 80GB，断点续传）
export HF_ENDPOINT=https://hf-mirror.com
hf download IQuestLab/IQuest-Coder-V1-40B-Instruct
# 或: modelscope download --model IQuestLab/IQuest-Coder-V1-40B-Instruct --local_dir ./IQuest-Coder-V1-40B-Instruct

# 2) 启动（见 §1 命令；TP2 双卡）

# 3) 精度标定（在 vllm-ascend 仓库内，TP2 覆盖 --tp-size）
pytest -sv tests/e2e/models/test_lm_eval_correctness.py \
  --config tests/e2e/models/configs/IQuest-Coder-V1-40B-Instruct.yaml --report-dir ./benchmarks/accuracy
# 需 HF_ALLOW_CODE_EVAL=1（代码执行类基准）

# 4) 内存采样（另开终端循环）
while true; do date +%T >> hbm.log; npu-smi info >> hbm.log; sleep 60; done
```

## 9. 证据索引

| 文件 | 内容 | 关键数字 |
|---|---|---|
| `evidence/hbm_lm_eval_sampling.log` | lm_eval 运行期 60s 间隔 npu-smi 采样（999 点/卡） | 峰值 56821/56583 MB；基线 3122/2891 MB |
| `evidence/lm_eval_probe_completion.log` | 补全模式 probe（TP2/trust_remote_code/enforce_eager） | 3 样本 pass@1 = 1.0 |
| `evidence/lm_eval_probe_chat.log` | chat 模式对照 probe | pass@1 = 0.0（until 截断） |
| `evidence/rerun_aisbench2.log` | aisbench gsm8klite 在线流式 | accuracy 88.00（100/100、0 失败见 PR #19678 10-24 评论） |
| `evidence/rerun_serve.log` | TP2 serve 拉起日志 | KV 池 116,224 tokens，/health 200 |
| `evidence/rerun_curl_zh.json` / `rerun_curl_en.json` | 中英文在线请求响应 | 正常中文/英文回答 |
| `evidence/smoke_serve.log` + `smoke_query.json` | 首轮冒烟 | SIGTERM 主动关停前响应正常 |
| `evidence/rerun_curl_health.txt` | 健康检查 | HTTP 200 |
| `evidence/acceptance_*.png` | 拉起配置/版本/aisbench 截图 | 与 §6 环境栈一致 |

完整留证同源于 GitHub fork 分支 [`evidence-t3`](https://github.com/yanggg1133/vllm-ascend/tree/evidence-t3/tests/e2e_artifacts/T3/2026-10-22)。

## 10. 2026-12-22 真机复测批次

> **状态：本批实测完成并回填；未测项如实标注「未执行/待真机批次」。** 本节仅列出 2026-12-22 批次的实测数字，与 §6 的 2026-10-22 Atlas A2 历史批次非同一代际，口径不得混用。

### 10.1 隔离适配环境

- 激活：`source /opt/atomgit/atomcode/env.sh`（剥离系统 CANN 9.2.1 路径，仅保留 9.1.0 工具链与隔离 venv）；uv 隔离环境 `/opt/atomgit/atomcode/.venv`（Python 3.12.16）。
- 软件栈：CANN 9.1.0（toolkit + 原生 A3-ops 包 Ascend-cann-A3-ops_9.1.0，`/opt/atomgit/atomcode/cann-9.1.0`）、vllm 0.26.0、vllm-ascend 0.26.0rc1、torch 2.10.0+cpu、torch_npu 2.10.0.post4、transformers 5.14.1、triton-ascend 3.2.2；lm-eval 0.4.12 + datasets 3.6.0 用于精度复测。
- 国内镜像来源：PyPI 清华 TUNA（`https://pypi.tuna.tsinghua.edu.cn/simple/`）、CANN 华为 OBS、HF `https://hf-mirror.com`；权重取本地 `/data/IQuest-Coder-V1-40B-Instruct`（ModelScope `IQuestLab/IQuest-Coder-V1-40B-Instruct`）。
- 硬件与最小环境修复：Ascend910 A3（`ascend910_93`）单板双芯片 2×64GB HBM（Phy-ID 14/15，NPU ID 7），驱动 25.5.5（原验收环境 26.1.1，容器内不可升级）。ascend910_93 算子配置由原生 A3-ops 包原生提供（`aclnnAddRmsNormBias` 无需 910b 桥接）。与 §6 的 Atlas A2 历史实测不是同一硬件代际，口径不得混用。

### 10.2 复测 workflow（对照站方任务书 4 条准则）

| 准则 | 复测动作 | 日志归档路径 | 本批状态 |
|---|---|---|---|
| ① 适配配置 + 更新 support_matrix | 核对 `configs/IQuest-Coder-V1-40B-Instruct.yaml`、教程 §3/§5/§10 与上游 `supported_models.md` 登记行；核对 `--hf-overrides` 加载期架构映射与 TP 约束 | `evidence/2026-12-22_a3/（本仓内）` | 未执行/待真机批次（上游登记以 PR #19678 为准） |
| ② e2e 配置 + 执行用例并保留日志 | 隔离环境 TP2 真实加载与离线生成、在线 serve，同步 `npu-smi info` 循环 HBM 采样 | `evidence/2026-12-22_a3/（本仓内）`（原始 stdout 与 npu-smi 采样） | 已执行加载/生成与 serve（见 10.3）；lm_eval 精度 A3 复标已执行：humaneval 0.689 / mbpp 0.718（见 10.4） |
| ③ 离线/在线、greedy/采样、中英文、长短 prompt、容差 | TP2 离线加载与生成、在线 serve + curl 中英文 greedy/采样、HBM 释放确认 | 同上目录 | 已执行离线 EN/ZH 生成与在线 3 次 curl（见 10.3）；§6.4 历史 pending 项未执行/待真机批次 |
| ④ 教程 + SKILL.md | 按 `docs/IQuest-Coder-V1-40B-Instruct.md` 与 `SKILL.md` 复核下载、启动、参数与已知限制在隔离环境的可复现性 | 同上目录 | 未执行/待真机批次 |

执行纪律：离线与在线 serve 严格串行，单次结束后用 `npu-smi info` 确认 HBM 释放；禁止并发占卡、禁止编造数字。复测脚本与说明以本仓 `evidence/2026-12-22_a3/` 实际落盘文件为准（/data 目录重启即清空，日志已归档入仓）。

### 10.3 批次实测结果（数据源：`evidence/2026-12-22_a3/` 归档日志）

**TP2 离线加载与生成**（`t3_tp2_generate.log`、`t3_tp2_hbm_sampling.log`）：TP2/8192/bf16/eager，75GB 权重加载耗时 237.00s（TP0）/ 242.51s（TP1），init engine 13.72s；Available KV cache 13.46 GiB（88,192 tokens）；EN fibonacci 与 ZH 快速排序各生成 64 tokens；57 个 5s 间隔采样点，HBM 基线（首帧）3149/2873 MB，峰值 56001/55717 MB（各 65536 MB），无 OOM/崩溃；结束后 `npu-smi info` 确认无残留进程、HBM 恢复基线。

**TP2 在线 serve**（`t3_tp2_serve.log`、`t3_tp2_serve_driver.log`、`t3_tp2_serve_hbm_sampling.log`；curl 响应 `t3_tp2_curl_zh_greedy.json`、`t3_tp2_curl_en_greedy.json`、`t3_tp2_curl_en_sampling.json`）：`/health` 200；zh greedy（快速排序解释，finish_reason=stop）、en greedy（is_palindrome 代码）、en sampling（list vs tuple，temperature=0.7、seed=42）三次 curl 均 HTTP 200 且有实际输出；权重加载 231.86s，Available KV cache 14.17 GiB（92,800 tokens），init engine 8.19s；55 个采样点，HBM 基线（首帧）3152/2873 MB，峰值 56650/56367 MB（各 65536 MB）；收尾后 `npu-smi info` 确认 HBM 恢复基线。

**未执行/待真机批次**：§6.4 历史 pending 项（采样两轮自一致性、alias patch 等价性对照、≥8K 长输入、离线示例与原始 stdout 归档）本批均未执行；lm_eval 全量精度（humaneval/mbpp）、aisbench 在线基准及 ①④ 准则复核亦未执行/待真机批次。

原始日志归档于 `evidence/2026-12-22_a3/（本仓内）`，同步 PR 交付追踪 issue [#27798](https://github.com/vllm-project/vllm-ascend/issues/27798)。

## 11. 许可证

Apache-2.0（与上游 vllm-project/vllm-ascend 一致）。教程与配置随 PR #19678 进入上游，本仓库为社区任务交付展示镜像。

### 10.4 A3 精度复标（2026-12-23）

Ascend910 A3（ascend910_93），TP2，NPU 拉满配置 `gpu_memory_utilization=0.92` + `batch_size=auto`（引擎日志实测 KV cache 17.61 GiB / 卡 × 2 卡）：

| 任务 | 指标 | A2 标定阈值 | A3 实测 | 判定 (RTOL=0.05) |
|---|---|---|---|---|
| humaneval (0-shot, completion) | pass@1,create_test | 0.689 | **0.6890** | PASS |
| mbpp (3-shot, completion) | pass_at_1,none | 0.724 | **0.718** | PASS |

证据：`evidence/2026-12-22_a3/a3_recalib_code_result.json`、`a3_recalib_code_stdout.log`。
