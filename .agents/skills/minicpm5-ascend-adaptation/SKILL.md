---
name: minicpm5-ascend-adaptation
description: "MiniCPM5-1B/2B 在 vLLM Ascend 上的适配经验：上游 Llama 路径复用、BF16 单卡、GSM8K 标准 5-shot 精度基线与常见坑。"
disable-model-invocation: true
---

# MiniCPM5-1B / 2B Ascend NPU Adaptation

## 1. 目标与结论

为 OpenBMB `MiniCPM5-1B` / `MiniCPM5-2B` 补齐 vLLM Ascend 的 E2E 精度配置、
教程和支持矩阵。结论：

- 两个模型都是标准 `LlamaForCausalLM`（`model_type=llama`），走 Ascend 通用
  Llama 路径即可，**不需要** `vllm_ascend/models/` 适配层，也不需要
  `--trust-remote-code`。
- 验证边界：**BF16 + Atlas A2 + 单卡（TP1）**；32 GB 卡可跑，64 GB 更宽松。
- 310P、W8A8/W4A8、FP16、LoRA、MTP/投机解码不在本次范围。

## 2. 模型与运行路径

| 项 | MiniCPM5-1B | MiniCPM5-2B |
| --- | --- | --- |
| architecture | `LlamaForCausalLM` | `LlamaForCausalLM` |
| hidden / layers | 1536 / 24 | 2048 / 42 |
| 上下文 | 32K | 128K |
| BF16 权重 | ~2.1 GiB | ~4.8 GiB |
| E2E 长度 | 4096 | 4096 |

上游 vLLM 已注册 `LlamaForCausalLM`，权重加载、TP 切分、采样都走通用路径，
因此不要在 vllm-ascend 重复实现模型代码。

## 3. 关键问题与处理

### 3.1 不要误加 trust_remote_code

`config.json` 是 `model_type=llama`，checkpoint 不带自定义建模代码。加
`--trust-remote-code` 没有收益，反而可能让 CI 在缺文件时行为不一致。E2E YAML
里 `serve.trust_remote_code: false`。

### 3.2 GSM8K 用标准 5-shot，不要套 chat template

实测同一 2B checkpoint：

| 评测方式 | strict-match | flexible-extract |
| --- | --- | --- |
| chat template + fewshot_as_multiturn | 0.3692 | 0.6179 |
| 标准 5-shot（`Question:/Answer:`，无 chat template） | 0.7271 | 0.7210 |

chat template 下模型常不输出 `####` 答案格式，strict-match 被严重低估。GSM8K
应使用标准 5-shot，因此 YAML 设 `apply_chat_template: false`、
`fewshot_as_multiturn: false`。

### 3.3 精度基线依赖环境

阈值用 `test_lm_eval_correctness.py` 的 `RTOL=0.05` 与实测值比较。参考环境：
Atlas A2（910B2 64 GB）、CANN 9.2.1、torch_npu 2.10.0.post7、lm-eval 0.4.13、
`--model vllm`、`batch_size=8`。换 lm-eval 版本或 prompt 格式会改变数值，需重测。

### 3.4 显存与图模式

BF16 权重小（2~5 GiB），32 GB 单卡足够。E2E 用 `gpu_memory_utilization: 0.8`
保留余量；图模式走通用 ACLGraph，小内存容器可用 `--enforce-eager` 规避捕获峰值。

## 4. 有效提示词（可复用）

```text
在 vllm-ascend 仓库确认 LlamaForCausalLM 已由 upstream vLLM 注册。
只读注册表和已有 E2E 配置，判断是否需要 Ascend 自定义模型；
输出必需启动参数、精度评测方式和最小改动文件列表，不要改文件。
```

```text
为 MiniCPM5-2B 设计 GSM8K E2E：标准 5-shot（不加 chat template），
用 lm_eval --model vllm 跑全量 test split，记录 strict-match 与 flexible-extract，
并与 configs/MiniCPM5-2B.yaml 的阈值在 RTOL=0.05 下比较。
```

## 5. 最佳实践

1. **先查注册表再写代码。** Llama 路径已在上游，真正的适配点是参数、dtype、
   测试和文档。
2. **精度口径写清楚。** GSM8K 用标准 5-shot，并在 YAML 注释里记录参考环境。
3. **支持矩阵不夸大。** 未在 CI 跑过的长上下文、TP、量化项留空或标 🟡/❌。
4. **不要为纯 Llama 模型新增模型文件。** 除非有可复现的 Ascend kernel 缺陷。

## 6. 复现命令

```bash
# 精度
python -m pytest -sv tests/e2e/models \
  --config tests/e2e/models/configs/MiniCPM5-2B.yaml --tp-size 1

# 直接 lm-eval（与 CI 等价）
python -m lm_eval --model vllm \
  --model_args pretrained=openbmb/MiniCPM5-2B,dtype=bfloat16,max_model_len=4096,gpu_memory_utilization=0.8 \
  --tasks gsm8k --num_fewshot 5 --batch_size 8
```

## 7. 交付文件

| 文件 | 作用 |
| --- | --- |
| `tests/e2e/models/configs/MiniCPM5-1B.yaml` / `MiniCPM5-2B.yaml` | GSM8K 5-shot 精度配置 |
| `tests/e2e/models/configs/accuracy.txt` | 纳入精度测试清单 |
| `.github/workflows/configs/nightly_config.yaml` | 纳入 A2 PR 精度组 |
| `docs/source/tutorials/models/MiniCPM5.md` | 下载、启动、验证、精度、限制 |
| `docs/source/user_guide/support_matrix/supported_models.md` | 支持矩阵条目 |

## 8. 已知边界

- 本记录不替代真实 NPU 验收；PR 中需标注实际跑过的项（BF16/TP1/A2）。
- 长上下文（32K/128K）与量化未验证。
- 支持状态保持 🔵 Experimental，直到 CI 日志齐全。
