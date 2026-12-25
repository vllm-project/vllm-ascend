# T3 补充数据归档（2026-12-25 A3 补跑）

## 补跑项（对应追踪 issue 中标注的 pending 三项）

| 项 | 结果 | 关键数据 |
| --- | --- | --- |
| 采样两轮自一致 | PASS | temp=0.7/top_p=0.95/top_k=50/seed=20261225，两轮各 256 token 完全一致（identical=true） |
| alias 对照 | PASS | alias 路由 233 token 正常完成，greedy 256 token，输出有差异（outputs_differ=true） |
| ≥8K 长输入 | PASS | 提示词 8983 token（≥8192 口径），生成 5 token 正常停止 |

- 总耗时 166.5s，三项 all_pass=True。
- 口径：vllm 0.26.0 + vllm-ascend 0.26.0rc1 + torch_npu 2.10.0.post7，TP2 双卡，bf16，enforce_eager，VLLM_BATCH_INVARIANT=1（A3 上 vendor 算子包无 ascend910_93 配置，走 batch-invariant 非 custom-op 路径，与 2026-12-23 A3 批次跑通口径一致）。

## 环境记录（如实）

- 隔离 venv：/workspace/envs/vllm026（uv，Python 3.11.14）
- CANN：cann-9.1.0 toolkit + Ascend-cann-A3-ops_9.1.0（2026-12-25 安装）
- 硬件：Ascend910 A3（ascend910_93，soc 253）2×64GB，TP2
- 权重：/workspace/models/IQuest-Coder-V1-40B-Instruct（ModelScope 20 线程下载，75G，两分片完整）
- 已知限制（如实披露）：本机为 0.30 系统环境改造出的 0.26 隔离 venv；
  AddRmsNormBias 等 custom op 在 A3 上无 vendor 配置（pip 包仅带 ascend910b），
  补跑经 VLLM_BATCH_INVARIANT=1 走非 custom-op 标准算子路径。
  本批数据仅用于补充 pending 项覆盖，不替代 12-23 A3 批次与 10-22 A2 批次已归档的正式验收证据。
- **加载路径口径差异（如实披露）**：正式验收批次（10-22 A2 标定 / 12-22 A3 复标）使用
  `hf_overrides '{"architectures":["LlamaForCausalLM"]}'` 显式映射；本补跑未带该参数，
  由 trust_remote_code 直接解析为 `IQuestCoderForCausalLM`（stdout.log 第 17 行可证）。
  两条路径权重布局逐键一致（q_proj/k_proj/v_proj…/lm_head，见主仓 SKILL.md 经验 2），
  补跑结果仅用于行为冒烟（采样自一致/路由可区分/长输入），不用于精度判定，口径差异不影响结论有效性。

## 文件清单

- stdout.log：2026-12-25 补跑全量原始日志（三项用例 + 引擎初始化 + 采样过程）
- result.json：结构化结果（含参数、token 数、finish_reason、样本）
- run_supplement.py：补跑脚本（口径可复现）
